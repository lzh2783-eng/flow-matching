

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# 1. 条件嵌入模块
# ─────────────────────────────────────────────────────────────────────────────

class FlowStepEmbedding(nn.Module):
    """
    流匹配时间步 t ∈ [0, 1] 的正弦位置编码。
    与扩散模型的离散整数步不同，流匹配的时间步是连续实数。
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        assert dim % 2 == 0, "嵌入维度必须为偶数"

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B]  →  output: [B, dim]
        half_dim = self.dim // 2
        freqs = math.log(10000) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=t.device) * -freqs)
        x = t[:, None] * freqs[None, :]
        return torch.cat([x.sin(), x.cos()], dim=-1)


class PhysicsCondEmbedding(nn.Module):
    """
    物理条件编码器：接收能量 E 与噪声比例 α，
    输出与时间步嵌入同维度的特征向量，用于后续拼接。

    对应报告2.2.2节"混合噪声条件嵌入机制"：
    噪声比例 α 作为显式生成条件注入，控制信噪比。
    """
    def __init__(self, phys_dim: int = 2, embed_dim: int = 256):
        super().__init__()
        # 简单MLP将物理量映射到高维嵌入空间
        self.net = nn.Sequential(
            nn.Linear(phys_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, energy: torch.Tensor, noise_ratio: torch.Tensor) -> torch.Tensor:
        # energy, noise_ratio: [B, 1]
        phys = torch.cat([energy, noise_ratio], dim=-1)  # [B, 2]
        return self.net(phys)                             # [B, embed_dim]


class ConditionMLP(nn.Module):
    """融合时间步嵌入与物理条件，输出全局条件向量。"""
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
# 2. LoRA 卷积适配层（第3.2节：低秩适应微调）
# ─────────────────────────────────────────────────────────────────────────────

class LoRAConv1d(nn.Module):
    """
    带LoRA旁路的1D卷积层。

    在Sim-to-Real迁移阶段，冻结主干权重 W，
    仅训练低秩旁路 A、B（参数量极少），
    使模型适配真实PandaX电子学噪声、PMT后脉冲等特征。

    前向传播：y = W(x) + (B @ A)(x) * scale
    其中 rank << min(in, out)，大幅减少可训练参数。
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        rank: int = 4,
        lora_scale: float = 1.0,
    ):
        super().__init__()
        self.lora_scale = lora_scale

        # 主干卷积（训练完成后冻结）
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=False
        )

        # LoRA旁路：A压缩至rank维，B再升回out_channels
        # 使用1×1卷积简化实现（等价于按位置的线性变换）
        self.lora_A = nn.Conv1d(in_channels, rank, kernel_size=1, bias=False)
        self.lora_B = nn.Conv1d(rank, out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)  # 初始化为零，保证训练初期输出不变

        self.lora_enabled = False  # 默认关闭，微调时调用 enable_lora()

    def enable_lora(self):
        """进入微调阶段：冻结主干，激活LoRA旁路。"""
        for p in self.conv.parameters():
            p.requires_grad = False
        for p in list(self.lora_A.parameters()) + list(self.lora_B.parameters()):
            p.requires_grad = True
        self.lora_enabled = True

    def disable_lora(self):
        """恢复全参数训练（预训练阶段）。"""
        for p in self.parameters():
            p.requires_grad = True
        self.lora_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.lora_enabled:
            # LoRA旁路只作用于同等长度的特征，不需要与主干卷积对齐padding
            out = out + self.lora_B(self.lora_A(x)) * self.lora_scale
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. FiLM 条件注入层（第3.2节）
# ─────────────────────────────────────────────────────────────────────────────

class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM)。

    相比简单加法注入，FiLM通过仿射变换（缩放+偏移）调制特征，
    表达能力更强，尤其适合噪声比例 α 对波形特征的乘性影响。

    out = γ(cond) ⊙ x + β(cond)
    """
    def __init__(self, cond_dim: int, feature_channels: int):
        super().__init__()
        # 一次性预测 γ 和 β
        self.proj = nn.Linear(cond_dim, 2 * feature_channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]，cond: [B, cond_dim]
        gamma_beta = self.proj(cond)                       # [B, 2C]
        gamma, beta = gamma_beta.chunk(2, dim=-1)          # [B, C] each
        gamma = gamma.unsqueeze(2)                         # [B, C, 1]
        beta  = beta.unsqueeze(2)                          # [B, C, 1]
        return gamma * x + beta


# ─────────────────────────────────────────────────────────────────────────────
# 4. 1D ResNet 残差块（核心模块）
# ─────────────────────────────────────────────────────────────────────────────

class Cond1DResNetBlock(nn.Module):
    """
    带双向扩张卷积与FiLM条件注入的1D ResNet模块。

    设计要点（对应报告3.1节）：
    1. 双向扩张卷积（非因果）：padding = (K-1)*d//2，保持序列长度不变，
       同时让每个位置能感受到左右各 (K-1)*d//2 个采样点，
       确保S1与S2的双向时间关联均可被捕捉。
    2. 指数级扩张率（1,2,4,8,16,32 循环）：以极少参数量建立远程依赖。
    3. 门控激活（Gated Activation）：sigmoid⊗tanh，继承DiffWave原始设计。
    4. FiLM条件调制：先门控激活，再FiLM注入，条件作用于激活后特征。
    5. LoRA卷积：支持Sim-to-Real微调，无需重训主干。
    """
    def __init__(
        self,
        residual_channels: int,
        dilation: int,
        cond_dim: int,
        kernel_size: int = 3,
        lora_rank: int = 4,
    ):
        super().__init__()

        # 双向扩张卷积：non-causal，padding使输入输出等长
        padding = (kernel_size - 1) * dilation // 2
        self.dilated_conv = LoRAConv1d(
            residual_channels,
            2 * residual_channels,   # ×2 用于门控（gate+filter各一份）
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
            rank=lora_rank,
        )

        # FiLM条件调制：融合时间步 + 物理条件
        self.film = FiLMLayer(cond_dim, residual_channels)

        # 残差输出投影
        self.output_proj = nn.Conv1d(residual_channels, residual_channels, 1)
        # 跳跃连接投影
        self.skip_proj   = nn.Conv1d(residual_channels, residual_channels, 1)

    def forward(
        self,
        x: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x        : [B, C, L] 当前特征序列
            cond_emb : [B, cond_dim] 全局条件向量（时间步 + 物理量）
        Returns:
            residual_out : [B, C, L] 残差输出（送往下一层）
            skip_out     : [B, C, L] 跳跃连接输出（汇总到最终输出）
        """
        # 1. 双向扩张卷积（输出2C用于门控）
        h = self.dilated_conv(x)                       # [B, 2C, L]

        # 2. 门控激活（DiffWave经典设计）
        gate, filt = h.chunk(2, dim=1)                 # [B, C, L] each
        h = torch.sigmoid(gate) * torch.tanh(filt)    # [B, C, L]

        # 3. FiLM条件注入（仿射调制，比加法更具表达力）
        h = self.film(h, cond_emb)                     # [B, C, L]

        # 4. 残差 & 跳跃连接
        residual = self.output_proj(h)
        skip     = self.skip_proj(h)

        # 缩放残差（保持训练稳定性）
        return (x + residual) / math.sqrt(2.0), skip

    def enable_lora(self):
        self.dilated_conv.enable_lora()

    def disable_lora(self):
        self.dilated_conv.disable_lora()


# ─────────────────────────────────────────────────────────────────────────────
# 5. 主模型：FlowMatchingDiffWave
# ─────────────────────────────────────────────────────────────────────────────

class FlowMatchingDiffWave(nn.Module):
    """
    基于DiffWave改进的1D ResNet流匹配速度场网络。

    输入：
        x           : 当前波形 [B, 1, L]（流路径中间态）
        t           : 流时间步 [B]，取值 ∈ [0, 1]
        energy      : 沉积能量条件 [B, 1]（归一化）
        noise_ratio : 噪声比例 α [B, 1]（控制信噪比）

    输出：
        velocity    : 速度向量 [B, 1, L]，描述波形在当前时刻的演化方向
                      （对应流匹配目标：预测 dX_t/dt = v_θ(X_t, t, cond)）

    架构（对应报告3.1节）：
        输入投影 → 叠加N层Cond1DResNetBlock（扩张率指数循环）
        → 跳跃连接求和 → 输出投影 → 速度场
    """

    def __init__(
        self,
        in_channels: int = 1,
        residual_layers: int = 12,
        residual_channels: int = 64,
        dilation_cycle: int = 6,     # 扩张率循环长度：1,2,4,8,16,32
        kernel_size: int = 3,
        time_embed_dim: int = 256,
        phys_embed_dim: int = 256,
        lora_rank: int = 4,
    ):
        super().__init__()
        self.residual_channels = residual_channels
        self.residual_layers   = residual_layers

        # ── 1. 输入投影 ──────────────────────────────────────────────────────
        self.input_proj = nn.Conv1d(in_channels, residual_channels, 1)

        # ── 2. 条件嵌入网络 ──────────────────────────────────────────────────
        self.time_embed   = FlowStepEmbedding(time_embed_dim)
        self.phys_embed   = PhysicsCondEmbedding(
            phys_dim=2, embed_dim=phys_embed_dim
        )
        # 融合时间步 + 物理条件 → 全局条件向量
        cond_fused_dim = time_embed_dim + phys_embed_dim
        self.cond_mlp = ConditionMLP(cond_fused_dim, cond_fused_dim)

        # ── 3. 双向扩张卷积残差层堆叠 ─────────────────────────────────────
        # 扩张率按 2^(i % dilation_cycle) 指数循环增长
        # 例如 dilation_cycle=6 时：1,2,4,8,16,32,1,2,4,...
        self.res_blocks = nn.ModuleList([
            Cond1DResNetBlock(
                residual_channels=residual_channels,
                dilation=2 ** (i % dilation_cycle),
                cond_dim=cond_fused_dim,
                kernel_size=kernel_size,
                lora_rank=lora_rank,
            )
            for i in range(residual_layers)
        ])

        # ── 4. 输出投影 ──────────────────────────────────────────────────────
        self.skip_norm   = nn.GroupNorm(8, residual_channels)  # 稳定跳跃连接汇总
        self.output_proj = nn.Sequential(
            nn.Conv1d(residual_channels, residual_channels, 1),
            nn.ReLU(),
            nn.Conv1d(residual_channels, in_channels, 1),
        )

    # ── 前向传播 ─────────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        energy: torch.Tensor,
        noise_ratio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x           : [B, 1, L]  当前插值波形（噪声→数据的流路径中间态）
            t           : [B]        流时间步，0=纯噪声，1=真实波形
            energy      : [B, 1]     归一化沉积能量（物理条件）
            noise_ratio : [B, 1]     人工注入噪声比例 α（可控噪声条件）
        Returns:
            velocity    : [B, 1, L]  预测的速度向量 v_θ
        """
        # Step 1：编码全局条件
        t_emb    = self.time_embed(t)                          # [B, 256]
        phys_emb = self.phys_embed(energy, noise_ratio)       # [B, 256]
        cond_emb = self.cond_mlp(
            torch.cat([t_emb, phys_emb], dim=-1)
        )                                                       # [B, 512]

        # Step 2：波形特征提取
        x = self.input_proj(x)                                 # [B, C, L]

        # Step 3：逐层传播，收集跳跃连接
        skip_sum = torch.zeros_like(x)
        for block in self.res_blocks:
            x, skip = block(x, cond_emb)
            skip_sum = skip_sum + skip

        # Step 4：汇总跳跃连接（缩放防止梯度爆炸）
        out = self.skip_norm(skip_sum / math.sqrt(len(self.res_blocks)))

        # Step 5：输出速度向量
        return self.output_proj(out)                           # [B, 1, L]

    # ── LoRA 管理接口（对应第3.2节 Sim-to-Real 迁移学习）────────────────────

    def enable_lora_finetuning(self):
        """
        切换到LoRA微调模式：
          - 冻结所有主干卷积权重（保留物理先验知识）
          - 仅训练LoRA低秩旁路 + FiLM + 条件嵌入网络
        对应报告：使用少量真实PandaX数据，LoRA层专门捕捉
        电子学噪声、PMT后脉冲、基线漂移等难以模拟的特征。
        """
        # 先冻结所有参数
        for p in self.parameters():
            p.requires_grad = False
        # 激活各残差块的LoRA旁路
        for block in self.res_blocks:
            block.enable_lora()
        # 解冻FiLM和条件嵌入（让模型适配真实数据的条件分布）
        for p in self.cond_mlp.parameters():
            p.requires_grad = True
        for p in self.phys_embed.parameters():
            p.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"[LoRA模式] 可训练参数：{trainable:,} / {total:,} "
              f"({100 * trainable / total:.1f}%)")

    def disable_lora_finetuning(self):
        """恢复全参数训练（物理预训练阶段）。"""
        for p in self.parameters():
            p.requires_grad = True
        for block in self.res_blocks:
            block.disable_lora()
        print("[预训练模式] 全参数可训练。")


# ─────────────────────────────────────────────────────────────────────────────
# 6. 流匹配损失函数（Conditional Flow Matching，CFM）
# ─────────────────────────────────────────────────────────────────────────────

class ConditionalFlowMatchingLoss(nn.Module):
    """
    条件流匹配（CFM）损失函数。

    基于最优传输路径（OT-CFM）：
      x_t = (1 - t) * x_noise + t * x_data
      v*  = x_data - x_noise   （目标速度，常数向量场）

    物理意义：模型学习从噪声"直线飞到"真实波形的速度。
    这正是报告2.2.1节所述"直线路径归纳偏置"，
    也是流匹配在小样本下优于扩散模型的核心原因。

    损失 = || v_θ(x_t, t, cond) - (x_data - x_noise) ||²
         + λ_mask * BCE(mask_pred, mask_gt)   ← 基线抑制（报告3.2节）
    """
    def __init__(self, lambda_mask: float = 0.1):
        super().__init__()
        self.lambda_mask = lambda_mask

    def forward(
        self,
        model: FlowMatchingDiffWave,
        x_data: torch.Tensor,          # [B, 1, L] 真实波形
        x_noise: torch.Tensor,         # [B, 1, L] 先验噪声
        energy: torch.Tensor,          # [B, 1]
        noise_ratio: torch.Tensor,     # [B, 1]
        mask_gt: Optional[torch.Tensor] = None,  # [B, 1, L] 基线掩膜（可选）
    ) -> torch.Tensor:

        B = x_data.shape[0]
        # 均匀采样流时间步 t ∈ (0, 1)
        t = torch.rand(B, device=x_data.device)

        # OT-CFM 线性插值：构造流路径中间态
        t_broad = t[:, None, None]                             # [B, 1, 1]
        x_t     = (1.0 - t_broad) * x_noise + t_broad * x_data

        # 目标速度（OT路径为直线，速度为常数）
        v_target = x_data - x_noise                            # [B, 1, L]

        # 模型预测速度
        v_pred = model(x_t, t, energy, noise_ratio)            # [B, 1, L]

        # 主损失：速度场均方误差
        loss = F.mse_loss(v_pred, v_target)

        # 可选：基线抑制辅助损失（BCE，对应报告公式中的 λ_mask·L_BCE）
        if mask_gt is not None and self.lambda_mask > 0:
            # 用速度场幅值估计信号掩膜（启发式）
            mask_pred = torch.sigmoid(v_pred.abs().mean(dim=1, keepdim=True))
            loss = loss + self.lambda_mask * F.binary_cross_entropy(
                mask_pred, mask_gt.float()
            )

        return loss


# ─────────────────────────────────────────────────────────────────────────────
# 7. ODE 采样器（推理阶段，支持 Reflow 加速）
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_euler(
    model: FlowMatchingDiffWave,
    x_noise: torch.Tensor,
    energy: torch.Tensor,
    noise_ratio: torch.Tensor,
    num_steps: int = 50,
) -> torch.Tensor:
    """
    简单欧拉ODE积分器，从噪声出发生成波形。

    采样过程：
        x_{t+Δt} = x_t + Δt * v_θ(x_t, t, cond)

    经过Reflow后（报告2.2.1节），速度场趋近常数，
    num_steps 可大幅减少（甚至1步直通），实现快速采样。
    """
    x = x_noise.clone()
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((x.shape[0],), i * dt, device=x.device)
        v = model(x, t, energy, noise_ratio)
        x = x + dt * v
    return x


# ─────────────────────────────────────────────────────────────────────────────
# 8. 快速功能验证
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test():
    """验证模型前向传播与损失计算的形状一致性。"""
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 典型PandaX波形参数：批次8，单通道，长度1024采样点
    B, L = 8, 1024
    model = FlowMatchingDiffWave(
        in_channels=1,
        residual_layers=12,
        residual_channels=64,
        dilation_cycle=6,
        kernel_size=3,
        lora_rank=4,
    ).to(device)

    x      = torch.randn(B, 1, L, device=device)
    t      = torch.rand(B, device=device)
    energy = torch.rand(B, 1, device=device)
    alpha  = torch.rand(B, 1, device=device)

    # ─── 前向传播 ───────────────────────────────────────────────────────────
    velocity = model(x, t, energy, alpha)
    assert velocity.shape == (B, 1, L), f"速度场形状错误：{velocity.shape}"
    print(f"[✓] 前向传播正常  | 速度场 shape: {velocity.shape}")

    # ─── 损失计算 ───────────────────────────────────────────────────────────
    criterion = ConditionalFlowMatchingLoss(lambda_mask=0.1)
    x_data  = torch.randn(B, 1, L, device=device)
    x_noise = torch.randn(B, 1, L, device=device)
    loss = criterion(model, x_data, x_noise, energy, alpha)
    print(f"[✓] 损失计算正常  | loss = {loss.item():.4f}")

    # ─── ODE 采样 ───────────────────────────────────────────────────────────
    generated = sample_euler(model, x_noise, energy, alpha, num_steps=10)
    assert generated.shape == (B, 1, L)
    print(f"[✓] ODE采样正常   | 生成波形 shape: {generated.shape}")

    # ─── LoRA 微调模式 ──────────────────────────────────────────────────────
    model.enable_lora_finetuning()
    loss_lora = criterion(model, x_data, x_noise, energy, alpha)
    print(f"[✓] LoRA微调模式  | loss = {loss_lora.item():.4f}")

    # ─── 参数量统计 ─────────────────────────────────────────────────────────
    model.disable_lora_finetuning()
    total = sum(p.numel() for p in model.parameters())
    print(f"[✓] 总参数量：{total:,}  ({total/1e6:.2f}M)")


if __name__ == "__main__":
    _smoke_test()