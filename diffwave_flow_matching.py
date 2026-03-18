"""
基于流匹配模型的氙探测器时序波形快速采样
DiffWave改进的1D ResNet骨干网络 —— 双子模型版本

架构说明（对应开题报告）：
  - 两个独立子模型：FlowMatchingS1 / FlowMatchingS2
    共享网络结构，但权重完全独立，分别学习人工剥离的S1和S2波形
  - 条件输入（三个物理量）：
      E_dep     : 理论沉积能量（PE单位，无归一化，原始量纲）
      t_drift   : 电子漂移时间（μs，决定S2相对S1的起始位置）
      alpha     : 噪声比例（0~1，控制嵌入噪声强度）
  - 波形参数：
      采样率 250 MS/s → 4ns/点
      波形长度 50,000 采样点（对应约200μs窗口）
  - 感受野设计：
      扩张率循环：1,2,4,8,16,32,64,128,256,512,1024（11级）
      残差层数：22层（循环两次）
      总感受野 ≈ 16,380 采样点 ≈ 65μs
      配合 t_drift 显式条件，覆盖最长900μs漂移时间

参考文献：
  Kong et al., DiffWave, ICLR 2021.
  Lipman et al., Flow Matching for Generative Modeling, ICLR 2023.
  Hu et al., LoRA, ICLR 2022.
  PandaX Collaboration, PRL 134, 011805 (2025).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# 常量：PandaX-4T 探测器参数
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 250e6        # 250 MS/s
NS_PER_SAMPLE = 4.0          # 4 ns/采样点
MAX_DRIFT_US  = 900.0        # 最大漂移时间（μs）
WAVEFORM_LEN  = 50_000       # 默认波形长度（采样点）


# ─────────────────────────────────────────────────────────────────────────────
# 1. 条件嵌入模块
# ─────────────────────────────────────────────────────────────────────────────

class FlowStepEmbedding(nn.Module):
    """
    流匹配时间步 t ∈ [0,1] 的正弦位置编码。
    将一个连续实数映射为高维向量，让网络能精细区分不同时间步。
    """
    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] → [B, dim]
        half = self.dim // 2
        freqs = math.log(10000) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=t.device) * -freqs)
        x = t[:, None] * freqs[None, :]
        return torch.cat([x.sin(), x.cos()], dim=-1)


class PhysicsCondEmbedding(nn.Module):
    """
    物理条件编码器。

    输入三个物理量（均为原始量纲，无需归一化）：
      E_dep   : 沉积能量（PE），不同粒子种类数值范围差异大
      t_drift : 漂移时间（μs），范围约 0~900μs
      alpha   : 噪声比例，范围 0~1

    设计要点：
      - E_dep 和 t_drift 量纲差异悬殊（可达三个数量级），
        直接拼接输入线性层会导致梯度被大数值主导。
        解决方案：对 E_dep 和 t_drift 各自先经过对数压缩
        再输入网络，将量纲差异从线性压缩到对数尺度。
      - alpha 本身已在 [0,1]，不需要额外处理。
    """
    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.energy_embed = nn.Sequential(
            nn.Linear(1, embed_dim // 2),
            nn.SiLU(),
        )
        self.drift_embed = nn.Sequential(
            nn.Linear(1, embed_dim // 2),
            nn.SiLU(),
        )
        self.alpha_embed = nn.Sequential(
            nn.Linear(1, embed_dim // 4),
            nn.SiLU(),
        )
        fused_dim = embed_dim // 2 + embed_dim // 2 + embed_dim // 4
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(
        self,
        e_dep:   torch.Tensor,   # [B, 1]  沉积能量（PE，原始量纲）
        t_drift: torch.Tensor,   # [B, 1]  漂移时间（μs，原始量纲）
        alpha:   torch.Tensor,   # [B, 1]  噪声比例
    ) -> torch.Tensor:
        # log1p(x) = log(1+x)，在 x=0 时安全（不会产生 -inf）
        e_emb = self.energy_embed(torch.log1p(e_dep))
        t_emb = self.drift_embed(torch.log1p(t_drift))
        a_emb = self.alpha_embed(alpha)
        return self.fusion(torch.cat([e_emb, t_emb, a_emb], dim=-1))


class ConditionMLP(nn.Module):
    """融合流时间步嵌入与物理条件嵌入，输出全局条件向量。"""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2. LoRA 卷积适配层（Sim-to-Real 微调）
# ─────────────────────────────────────────────────────────────────────────────

class LoRAConv1d(nn.Module):
    """
    带LoRA旁路的1D卷积层。
    预训练阶段：正常训练所有参数。
    微调阶段：冻结主干卷积，仅训练低秩旁路 A、B，
    专门捕捉真实PandaX数据中的电子学噪声、PMT后脉冲等特征。
    """
    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int,
        stride:       int = 1,
        padding:      int = 0,
        dilation:     int = 1,
        rank:         int = 4,
        lora_scale:   float = 1.0,
    ):
        super().__init__()
        self.lora_scale   = lora_scale
        self.lora_enabled = False

        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            dilation=dilation, bias=False,
        )
        self.lora_A = nn.Conv1d(in_channels,  rank,         kernel_size=1, bias=False)
        self.lora_B = nn.Conv1d(rank,         out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def enable_lora(self):
        for p in self.conv.parameters():
            p.requires_grad = False
        for p in list(self.lora_A.parameters()) + list(self.lora_B.parameters()):
            p.requires_grad = True
        self.lora_enabled = True

    def disable_lora(self):
        for p in self.parameters():
            p.requires_grad = True
        self.lora_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.lora_enabled:
            out = out + self.lora_B(self.lora_A(x)) * self.lora_scale
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. FiLM 条件注入层
# ─────────────────────────────────────────────────────────────────────────────

class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation。
    out = γ(cond) ⊙ x + β(cond)
    比简单加法更具表达力，能体现噪声比例对波形幅值的乘性影响。
    """
    def __init__(self, cond_dim: int, feature_channels: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * feature_channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.proj(cond)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return gamma.unsqueeze(2) * x + beta.unsqueeze(2)


# ─────────────────────────────────────────────────────────────────────────────
# 4. 1D ResNet 残差块
# ─────────────────────────────────────────────────────────────────────────────

class Cond1DResNetBlock(nn.Module):
    """
    带双向扩张卷积与FiLM条件注入的1D ResNet模块。

    感受野（单层，kernel=3）：
        dilation=1    → RF=3    采样点 ≈ 12ns
        dilation=1024 → RF=2049 采样点 ≈ 8μs
    22层叠加总感受野 ≈ 65μs，配合t_drift显式条件覆盖全漂移范围。
    """
    def __init__(
        self,
        residual_channels: int,
        dilation:          int,
        cond_dim:          int,
        kernel_size:       int = 3,
        lora_rank:         int = 4,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dilated_conv = LoRAConv1d(
            residual_channels,
            2 * residual_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            rank=lora_rank,
        )
        self.film        = FiLMLayer(cond_dim, residual_channels)
        self.output_proj = nn.Conv1d(residual_channels, residual_channels, 1)
        self.skip_proj   = nn.Conv1d(residual_channels, residual_channels, 1)

    def forward(
        self,
        x:        torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dilated_conv(x)
        gate, filt = h.chunk(2, dim=1)
        h = torch.sigmoid(gate) * torch.tanh(filt)
        h = self.film(h, cond_emb)
        residual = self.output_proj(h)
        skip     = self.skip_proj(h)
        return (x + residual) / math.sqrt(2.0), skip

    def enable_lora(self):
        self.dilated_conv.enable_lora()

    def disable_lora(self):
        self.dilated_conv.disable_lora()


# ─────────────────────────────────────────────────────────────────────────────
# 5. 单信号流匹配网络（S1 和 S2 共用此结构，权重独立）
# ─────────────────────────────────────────────────────────────────────────────

class FlowMatchingWaveNet(nn.Module):
    """
    单信号（S1 或 S2）流匹配速度场网络。

    输入：
        x       : [B, 1, L]  当前波形（流路径中间态）
        t       : [B]        流时间步 ∈ [0,1]
        e_dep   : [B, 1]     沉积能量（PE，原始量纲）
        t_drift : [B, 1]     漂移时间（μs，原始量纲）
        alpha   : [B, 1]     噪声比例

    输出：
        velocity: [B, 1, L]  速度向量 v_θ

    扩张率（11级循环，共22层）：
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024  × 2轮
    """
    DILATION_CYCLE = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

    def __init__(
        self,
        in_channels:       int   = 1,
        residual_channels: int   = 64,
        residual_layers:   int   = 22,
        kernel_size:       int   = 3,
        time_embed_dim:    int   = 256,
        phys_embed_dim:    int   = 256,
        lora_rank:         int   = 4,
    ):
        super().__init__()
        self.residual_layers = residual_layers

        # 输入投影
        self.input_proj = nn.Conv1d(in_channels, residual_channels, 1)

        # 条件嵌入
        self.time_embed = FlowStepEmbedding(time_embed_dim)
        self.phys_embed = PhysicsCondEmbedding(embed_dim=phys_embed_dim)
        cond_fused_dim  = time_embed_dim + phys_embed_dim
        self.cond_mlp   = ConditionMLP(cond_fused_dim, cond_fused_dim)

        # 双向扩张卷积残差块（22层）
        self.res_blocks = nn.ModuleList([
            Cond1DResNetBlock(
                residual_channels = residual_channels,
                dilation          = self.DILATION_CYCLE[i % len(self.DILATION_CYCLE)],
                cond_dim          = cond_fused_dim,
                kernel_size       = kernel_size,
                lora_rank         = lora_rank,
            )
            for i in range(residual_layers)
        ])

        # 输出投影
        self.skip_norm   = nn.GroupNorm(8, residual_channels)
        self.output_proj = nn.Sequential(
            nn.Conv1d(residual_channels, residual_channels, 1),
            nn.ReLU(),
            nn.Conv1d(residual_channels, in_channels, 1),
        )

    def forward(
        self,
        x:       torch.Tensor,   # [B, 1, L]
        t:       torch.Tensor,   # [B]
        e_dep:   torch.Tensor,   # [B, 1]
        t_drift: torch.Tensor,   # [B, 1]
        alpha:   torch.Tensor,   # [B, 1]
    ) -> torch.Tensor:

        t_emb    = self.time_embed(t)
        phys_emb = self.phys_embed(e_dep, t_drift, alpha)
        cond_emb = self.cond_mlp(torch.cat([t_emb, phys_emb], dim=-1))

        x = self.input_proj(x)

        skip_sum = torch.zeros_like(x)
        for block in self.res_blocks:
            x, skip = block(x, cond_emb)
            skip_sum = skip_sum + skip

        out = self.skip_norm(skip_sum / math.sqrt(self.residual_layers))
        return self.output_proj(out)

    def enable_lora_finetuning(self):
        for p in self.parameters():
            p.requires_grad = False
        for block in self.res_blocks:
            block.enable_lora()
        for p in self.cond_mlp.parameters():
            p.requires_grad = True
        for p in self.phys_embed.parameters():
            p.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"[LoRA模式] 可训练参数：{trainable:,} / {total:,} "
              f"({100*trainable/total:.1f}%)")

    def disable_lora_finetuning(self):
        for p in self.parameters():
            p.requires_grad = True
        for block in self.res_blocks:
            block.disable_lora()
        print("[预训练模式] 全参数可训练。")


# ─────────────────────────────────────────────────────────────────────────────
# 6. 双子模型系统（S1 + S2 独立训练，联合推理）
# ─────────────────────────────────────────────────────────────────────────────

class PandaXWaveformSystem(nn.Module):
    """
    S1/S2 双子模型系统。

    训练阶段：
        s1_model 和 s2_model 分别在人工剥离的 S1/S2 波形上独立训练，
        噪声已嵌入训练数据中一起学习。

    推理阶段：
        1. s1_model 生成 S1 片段
        2. s2_model 生成 S2 片段
        3. 按 t_drift 将两段波形放置到完整事件窗口的正确位置
        4. 叠加得到完整波形

    拼接逻辑：
        [0       : L_s1]         ← S1（含噪声）
        [L_s1    : offset_s2]    ← 零基线（漂移区间，可后续统一加噪）
        [offset_s2 : L_total]    ← S2（含噪声）
        offset_s2 = L_s1 + round(t_drift_us * 250)  （250采样点/μs）
    """
    US_TO_SAMPLES = SAMPLE_RATE / 1e6   # 1μs = 250个采样点

    def __init__(self, model_kwargs: dict = None):
        super().__init__()
        kwargs = model_kwargs or {}
        self.s1_model = FlowMatchingWaveNet(**kwargs)
        self.s2_model = FlowMatchingWaveNet(**kwargs)

    def assemble_waveform(
        self,
        s1_wf:      torch.Tensor,   # [B, 1, L_s1]
        s2_wf:      torch.Tensor,   # [B, 1, L_s2]
        t_drift_us: torch.Tensor,   # [B, 1] 漂移时间（μs）
        total_len:  int = WAVEFORM_LEN,
    ) -> torch.Tensor:
        B      = s1_wf.shape[0]
        L_s1   = s1_wf.shape[2]
        L_s2   = s2_wf.shape[2]
        device = s1_wf.device

        full = torch.zeros(B, 1, total_len, device=device)
        for i in range(B):
            drift_samples = int(t_drift_us[i, 0].item() * self.US_TO_SAMPLES)
            offset_s2 = L_s1 + drift_samples

            end_s1 = min(L_s1, total_len)
            full[i, :, :end_s1] = s1_wf[i, :, :end_s1]

            end_s2  = min(offset_s2 + L_s2, total_len)
            len_s2  = end_s2 - offset_s2
            if len_s2 > 0 and offset_s2 < total_len:
                full[i, :, offset_s2:end_s2] = s2_wf[i, :, :len_s2]

        return full


# ─────────────────────────────────────────────────────────────────────────────
# 7. 流匹配损失函数（OT-CFM）
# ─────────────────────────────────────────────────────────────────────────────

class ConditionalFlowMatchingLoss(nn.Module):
    """
    条件流匹配损失（OT-CFM）。
    目标速度（直线路径）：v* = x_data - x_noise
    损失 = MSE(v_pred, v*) + λ_mask · BCE(mask_pred, mask_gt)
    """
    def __init__(self, lambda_mask: float = 0.1):
        super().__init__()
        self.lambda_mask = lambda_mask

    def forward(
        self,
        model:   FlowMatchingWaveNet,
        x_data:  torch.Tensor,          # [B, 1, L]
        x_noise: torch.Tensor,          # [B, 1, L]
        e_dep:   torch.Tensor,          # [B, 1]
        t_drift: torch.Tensor,          # [B, 1]
        alpha:   torch.Tensor,          # [B, 1]
        mask_gt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        B       = x_data.shape[0]
        t       = torch.rand(B, device=x_data.device)
        t_broad = t[:, None, None]
        x_t     = (1.0 - t_broad) * x_noise + t_broad * x_data
        v_target = x_data - x_noise
        v_pred   = model(x_t, t, e_dep, t_drift, alpha)
        loss     = F.mse_loss(v_pred, v_target)

        if mask_gt is not None and self.lambda_mask > 0:
            mask_pred = torch.sigmoid(v_pred.abs().mean(dim=1, keepdim=True))
            loss = loss + self.lambda_mask * F.binary_cross_entropy(
                mask_pred, mask_gt.float()
            )
        return loss


# ─────────────────────────────────────────────────────────────────────────────
# 8. ODE 采样器
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_euler(
    model:     FlowMatchingWaveNet,
    x_noise:   torch.Tensor,
    e_dep:     torch.Tensor,
    t_drift:   torch.Tensor,
    alpha:     torch.Tensor,
    num_steps: int = 50,
) -> torch.Tensor:
    """
    欧拉ODE积分：x_{t+dt} = x_t + dt * v_θ(x_t, t, cond)
    Reflow后 num_steps 可降至 1~4 步实现快速采样。
    """
    x  = x_noise.clone()
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((x.shape[0],), i * dt, device=x.device)
        v = model(x, t, e_dep, t_drift, alpha)
        x = x + dt * v
    return x


# ─────────────────────────────────────────────────────────────────────────────
# 9. 快速功能验证
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"运行设备：{device}\n")

    B    = 2
    L_s1 = 5_000
    L_s2 = 10_000

    # 物理条件（原始量纲）
    e_dep   = torch.rand(B, 1, device=device) * 500 + 10   # 10~510 PE
    t_drift = torch.rand(B, 1, device=device) * 800 + 50   # 50~850 μs
    alpha   = torch.rand(B, 1, device=device)

    model_kwargs = dict(
        in_channels=1, residual_channels=64,
        residual_layers=22, kernel_size=3, lora_rank=4,
    )
    system   = PandaXWaveformSystem(model_kwargs).to(device)
    s1_model = system.s1_model
    s2_model = system.s2_model

    # S1/S2 前向传播
    t    = torch.rand(B, device=device)
    v_s1 = s1_model(torch.randn(B, 1, L_s1, device=device), t, e_dep, t_drift, alpha)
    v_s2 = s2_model(torch.randn(B, 1, L_s2, device=device), t, e_dep, t_drift, alpha)
    assert v_s1.shape == (B, 1, L_s1) and v_s2.shape == (B, 1, L_s2)
    print(f"[✓] S1前向传播 shape: {v_s1.shape}")
    print(f"[✓] S2前向传播 shape: {v_s2.shape}")

    # 损失
    criterion = ConditionalFlowMatchingLoss(lambda_mask=0.1)
    noise_s1  = torch.randn(B, 1, L_s1, device=device)
    data_s1   = torch.randn(B, 1, L_s1, device=device)
    loss      = criterion(s1_model, data_s1, noise_s1, e_dep, t_drift, alpha)
    print(f"[✓] S1损失计算   loss = {loss.item():.4f}")

    # 采样 + 拼接
    gen_s1  = sample_euler(s1_model, noise_s1, e_dep, t_drift, alpha, num_steps=5)
    gen_s2  = sample_euler(s2_model, torch.randn(B, 1, L_s2, device=device),
                           e_dep, t_drift, alpha, num_steps=5)
    full_wf = system.assemble_waveform(gen_s1, gen_s2, t_drift, total_len=WAVEFORM_LEN)
    assert full_wf.shape == (B, 1, WAVEFORM_LEN)
    print(f"[✓] 波形拼接     shape: {full_wf.shape}")

    # LoRA
    s1_model.enable_lora_finetuning()
    criterion(s1_model, data_s1, noise_s1, e_dep, t_drift, alpha)
    s1_model.disable_lora_finetuning()
    print(f"[✓] LoRA微调正常")

    # 参数量
    n1 = sum(p.numel() for p in s1_model.parameters())
    n2 = sum(p.numel() for p in s2_model.parameters())
    print(f"\n[✓] S1模型参数：{n1:,} ({n1/1e6:.2f}M)")
    print(f"[✓] S2模型参数：{n2:,} ({n2/1e6:.2f}M)")
    print(f"[✓] 系统总参数：{n1+n2:,} ({(n1+n2)/1e6:.2f}M)")
    print("\n所有测试通过 ✓")


if __name__ == "__main__":
    _smoke_test()
