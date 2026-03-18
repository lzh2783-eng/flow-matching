"""
PandaX 波形生成模型 —— 双子模型训练脚本
对应开题报告第3.2节：两阶段训练策略

训练模式（--signal 指定 s1 或 s2，--mode 指定阶段）：
  阶段一：S1预训练
    python train.py --signal s1 --mode pretrain
                    --data_path ./data/s1_sim.npz --epochs 100

  阶段一：S2预训练
    python train.py --signal s2 --mode pretrain
                    --data_path ./data/s2_sim.npz --epochs 100

  阶段二：S1 LoRA微调（需要已有预训练权重）
    python train.py --signal s1 --mode finetune
                    --data_path ./data/s1_real.npz
                    --checkpoint ./checkpoints/s1_pretrain_best.pth
                    --epochs 30 --lr 5e-5

  调试（自动生成模拟数据，无需准备任何文件）：
    python train.py --signal s1 --mode pretrain --gen_fake_data
                    --data_path ./data/s1_sim.npz --epochs 20

数据文件格式（.npz，S1 和 S2 分开存储）：
  waveforms : shape=(N, L)   波形，原始ADC量纲
  e_dep     : shape=(N,)     沉积能量（PE，原始量纲，勿归一化）
  t_drift   : shape=(N,)     漂移时间（μs，原始量纲，勿归一化）
  alpha     : shape=(N,)     噪声比例，范围 [0, 1]
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.rcParams["font.family"] = "Microsoft YaHei"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from pathlib import Path

from diffwave_flow_matching import (
    FlowMatchingWaveNet,
    PandaXWaveformSystem,
    ConditionalFlowMatchingLoss,
    sample_euler,
    WAVEFORM_LEN,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. 数据集
# ─────────────────────────────────────────────────────────────────────────────

class SignalDataset(Dataset):
    """
    单信号（S1 或 S2）波形数据集。

    读取 .npz 文件，包含以下字段：
      waveforms : (N, L)  原始ADC波形
      e_dep     : (N,)    沉积能量（PE，原始量纲）
      t_drift   : (N,)    漂移时间（μs，原始量纲）
      alpha     : (N,)    噪声比例 [0, 1]

    注意：
      - 波形不做归一化，保留原始量纲，让模型自己学习幅值范围
      - e_dep 和 t_drift 不归一化，PhysicsCondEmbedding 内部已做 log1p 压缩
    """
    def __init__(self, data_path: str, waveform_len: int = WAVEFORM_LEN):
        data_path = Path(data_path)
        assert data_path.suffix == ".npz", "数据文件必须是 .npz 格式"
        assert data_path.exists(), f"找不到数据文件：{data_path}"

        data = np.load(data_path)
        self.waveforms = data["waveforms"].astype(np.float32)   # (N, L)
        self.e_dep     = data["e_dep"].astype(np.float32)       # (N,)
        self.t_drift   = data["t_drift"].astype(np.float32)     # (N,)
        self.alpha     = data["alpha"].astype(np.float32)       # (N,)

        # 截断或填充到目标长度
        N, L = self.waveforms.shape
        if L >= waveform_len:
            self.waveforms = self.waveforms[:, :waveform_len]
        else:
            pad = np.zeros((N, waveform_len - L), dtype=np.float32)
            self.waveforms = np.concatenate([self.waveforms, pad], axis=1)

        print(f"数据集加载：{N} 条波形，长度={waveform_len}")
        print(f"  e_dep  范围：[{self.e_dep.min():.1f}, {self.e_dep.max():.1f}] PE")
        print(f"  t_drift范围：[{self.t_drift.min():.1f}, {self.t_drift.max():.1f}] μs")
        print(f"  alpha  范围：[{self.alpha.min():.3f}, {self.alpha.max():.3f}]")

    def __len__(self):
        return len(self.waveforms)

    def __getitem__(self, idx):
        return {
            "waveform": torch.from_numpy(self.waveforms[idx]).unsqueeze(0),  # [1, L]
            "e_dep"   : torch.tensor([[self.e_dep[idx]]],   dtype=torch.float32),  # [1, 1]
            "t_drift" : torch.tensor([[self.t_drift[idx]]], dtype=torch.float32),  # [1, 1]
            "alpha"   : torch.tensor([[self.alpha[idx]]],   dtype=torch.float32),  # [1, 1]
        }


# ─────────────────────────────────────────────────────────────────────────────
# 2. 模拟数据生成（调试用）
# ─────────────────────────────────────────────────────────────────────────────

def generate_fake_data(
    save_path:    str,
    signal_type:  str  = "s1",
    n_samples:    int  = 500,
    waveform_len: int  = WAVEFORM_LEN,
):
    """
    生成用于验证模型可行性的模拟波形数据。

    物理参数（参考 PandaX-4T 论文与液氙TPC典型值）：
    ┌─────────┬──────────────────┬─────────────────────────────┐
    │         │ 幅值             │ 峰宽                        │
    ├─────────┼──────────────────┼─────────────────────────────┤
    │ S1      │ 10~20 PE         │ 50~200 ns → 12~50 采样点    │
    │ S2      │ 1000~2000 PE     │ 1~5 μs   → 250~1250 采样点  │
    └─────────┴──────────────────┴─────────────────────────────┘

    采样率：250 MS/s → 1采样点 = 4 ns

    高斯峰公式：wf(t) = amplitude × exp(-(t - peak_pos)² / (2σ²))
      σ（peak_std）即半高宽对应的标准差，单位为采样点数

    条件参数（原始量纲，不归一化）：
      e_dep   : 10~20 PE（S1）/ 1000~2000 PE（S2）
      t_drift : 50~850 μs（电子漂移时间，决定S1/S2时间间隔）
      alpha   : 0.01~0.30（噪声比例，控制电子学噪声强度）
    """
    NS_PER_SAMPLE = 4.0   # 4 ns/采样点

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(waveform_len, dtype=np.float32)   # 采样点索引

    waveforms, e_deps, t_drifts, alphas = [], [], [], []

    for _ in range(n_samples):
        t_drift = np.random.uniform(50, 850)    # μs，与信号类型无关
        alpha   = np.random.uniform(0.01, 0.30)

        if signal_type == "s1":
            # ── S1：矮短高斯峰 ────────────────────────────────────────────
            # 幅值：10~20 PE
            e_dep     = np.random.uniform(10, 20)
            amplitude = e_dep   # 1 PE ≈ 1 ADC count（简化）

            # 峰宽：50~200 ns → 换算成采样点
            peak_std_ns  = np.random.uniform(50, 200)       # ns
            peak_std     = peak_std_ns / NS_PER_SAMPLE      # 采样点，12.5~50

            # 峰位：位于波形前段（前10%区域内随机），留足峰形展示空间
            peak_pos = np.random.uniform(
                3 * peak_std,
                max(4 * peak_std, 0.10 * waveform_len)
            )

        else:
            # ── S2：高长高斯峰 ────────────────────────────────────────────
            # 幅值：1000~2000 PE
            e_dep     = np.random.uniform(1000, 2000)
            amplitude = e_dep

            # 峰宽：1~5 μs → 换算成采样点
            peak_std_us  = np.random.uniform(1.0, 5.0)               # μs
            peak_std     = peak_std_us * 1e3 / NS_PER_SAMPLE         # 采样点，250~1250

            # 峰位：位于波形中前段（10%~60%），确保峰形完整
            peak_pos = np.random.uniform(
                3 * peak_std,
                min(waveform_len - 3 * peak_std, 0.60 * waveform_len)
            )

        # 高斯峰
        wf = amplitude * np.exp(-((t - peak_pos) ** 2) / (2 * peak_std ** 2))

        # 叠加电子学噪声：噪声标准差 = alpha × 幅值的固定比例
        # S1 噪声约 0.5~1 PE 量级，S2 约 50~100 PE 量级，与 alpha 成比例
        noise_std = alpha * amplitude * 0.05
        wf = wf + np.random.randn(waveform_len).astype(np.float32) * noise_std

        waveforms.append(wf.astype(np.float32))
        e_deps.append(e_dep)
        t_drifts.append(t_drift)
        alphas.append(alpha)

    np.savez(
        save_path,
        waveforms = np.stack(waveforms),
        e_dep     = np.array(e_deps,   dtype=np.float32),
        t_drift   = np.array(t_drifts, dtype=np.float32),
        alpha     = np.array(alphas,   dtype=np.float32),
    )

    # 打印生成数据的统计摘要
    wf_arr = np.stack(waveforms)
    print(f"[{signal_type.upper()}] 模拟数据生成完成：{n_samples} 条 → {save_path}")
    print(f"  波形幅值范围：[{wf_arr.max(axis=1).min():.1f}, "
          f"{wf_arr.max(axis=1).max():.1f}] ADC counts")
    print(f"  e_dep  范围：[{min(e_deps):.1f}, {max(e_deps):.1f}] PE")
    print(f"  t_drift范围：[{min(t_drifts):.1f}, {max(t_drifts):.1f}] μs")
    print(f"  alpha  范围：[{min(alphas):.3f}, {max(alphas):.3f}]")

    # 可视化：随机抽取6条波形，保存为 fake_<signal>.png
    t_us   = np.arange(waveform_len) * 4e-3   # 采样点 → μs
    n_show = min(6, n_samples)
    indices = np.random.choice(n_samples, n_show, replace=False)
    color   = "#2196F3" if signal_type == "s1" else "#F44336"

    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    fig.suptitle(
        f"模拟 {signal_type.upper()} 波形样本（共{n_samples}条，随机展示{n_show}条）",
        fontsize=12,
    )
    for ax, idx in zip(axes.flat, indices):
        wf = waveforms[idx]
        # 只显示峰附近区域，方便与模型输出对比
        peak_idx = int(np.argmax(np.abs(wf)))
        half_win = min(waveform_len // 4, 2000)
        lo = max(0, peak_idx - half_win)
        hi = min(waveform_len, peak_idx + half_win)
        ax.plot(t_us[lo:hi], wf[lo:hi], color=color, linewidth=0.8)
        ax.axhline(0, color="gray", linewidth=0.4, linestyle="--")
        ax.set_title(
            f"E={e_deps[idx]:.1f}PE  t={t_drifts[idx]:.0f}μs  α={alphas[idx]:.2f}",
            fontsize=8,
        )
        ax.set_xlabel("时间 (μs)", fontsize=8)
        ax.set_ylabel("ADC (a.u.)", fontsize=8)
        ax.tick_params(labelsize=7)

    plt.tight_layout()
    img_path = Path(save_path).parent / f"fake_{signal_type}.png"
    plt.savefig(img_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  波形预览图已保存：{img_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. 训练器
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, args):
        self.args   = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n训练设备：{self.device}")
        print(f"信号类型：{args.signal.upper()}")

        # ── 模型（只实例化对应子模型）────────────────────────────────────────
        model_kwargs = dict(
            in_channels       = 1,
            residual_channels = args.residual_channels,
            residual_layers   = args.residual_layers,
            kernel_size       = 3,
            lora_rank         = args.lora_rank,
        )
        # 用完整系统初始化，取出对应子模型
        system = PandaXWaveformSystem(model_kwargs)
        self.model = (
            system.s1_model if args.signal == "s1" else system.s2_model
        ).to(self.device)

        # ── 损失函数 ──────────────────────────────────────────────────────────
        self.criterion = ConditionalFlowMatchingLoss(lambda_mask=args.lambda_mask)

        # ── 加载 checkpoint ───────────────────────────────────────────────────
        self.start_epoch = 0
        if args.checkpoint:
            ckpt = torch.load(args.checkpoint, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state"])
            self.start_epoch = ckpt.get("epoch", 0) + 1
            print(f"已加载checkpoint：{args.checkpoint}，"
                  f"从第 {self.start_epoch} 轮继续")

        # ── 训练模式切换 ──────────────────────────────────────────────────────
        if args.mode == "finetune":
            print(f"\n=== [{args.signal.upper()}] 阶段二：LoRA微调模式 ===")
            self.model.enable_lora_finetuning()
        else:
            print(f"\n=== [{args.signal.upper()}] 阶段一：物理预训练模式 ===")
            self.model.disable_lora_finetuning()

        # ── 优化器 ────────────────────────────────────────────────────────────
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable, lr=args.lr, weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )

        # ── 数据 ──────────────────────────────────────────────────────────────
        dataset = SignalDataset(args.data_path, waveform_len=args.waveform_len)
        n_val   = max(1, int(len(dataset) * 0.1))
        n_train = len(dataset) - n_val
        train_set, val_set = torch.utils.data.random_split(
            dataset, [n_train, n_val]
        )
        self.train_loader = DataLoader(
            train_set, batch_size=args.batch_size,
            shuffle=True, num_workers=0, pin_memory=True,
        )
        self.val_loader = DataLoader(
            val_set, batch_size=args.batch_size,
            shuffle=False, num_workers=0,
        )
        print(f"训练集：{n_train} 条 | 验证集：{n_val} 条")

        # ── 记录 ──────────────────────────────────────────────────────────────
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        self.train_losses  = []
        self.val_losses    = []
        self.best_val_loss = float("inf")

    # ── 单轮训练 ──────────────────────────────────────────────────────────────

    def train_one_epoch(self) -> float:
        self.model.train()
        total = 0.0
        for batch in self.train_loader:
            x_data  = batch["waveform"].to(self.device)          # [B, 1, L]
            e_dep   = batch["e_dep"].squeeze(1).to(self.device)  # [B, 1]
            t_drift = batch["t_drift"].squeeze(1).to(self.device)
            alpha   = batch["alpha"].squeeze(1).to(self.device)

            x_noise = torch.randn_like(x_data)

            self.optimizer.zero_grad()
            loss = self.criterion(
                self.model, x_data, x_noise, e_dep, t_drift, alpha
            )
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], 1.0
            )
            self.optimizer.step()
            total += loss.item()
        return total / len(self.train_loader)

    # ── 验证 ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total = 0.0
        for batch in self.val_loader:
            x_data  = batch["waveform"].to(self.device)
            e_dep   = batch["e_dep"].squeeze(1).to(self.device)
            t_drift = batch["t_drift"].squeeze(1).to(self.device)
            alpha   = batch["alpha"].squeeze(1).to(self.device)
            x_noise = torch.randn_like(x_data)
            loss = self.criterion(
                self.model, x_data, x_noise, e_dep, t_drift, alpha
            )
            total += loss.item()
        return total / len(self.val_loader)

    # ── 保存 checkpoint ───────────────────────────────────────────────────────

    def save_checkpoint(self, epoch: int, val_loss: float, tag: str = "") -> Path:
        fname = (f"{self.args.signal}_{self.args.mode}{tag}"
                 f"_epoch{epoch:03d}_loss{val_loss:.4f}.pth")
        path = Path(self.args.output_dir) / fname
        torch.save({
            "epoch"      : epoch,
            "signal"     : self.args.signal,
            "model_state": self.model.state_dict(),
            "optimizer"  : self.optimizer.state_dict(),
            "val_loss"   : val_loss,
            "args"       : vars(self.args),
        }, path)
        return path

    # ── 可视化 ────────────────────────────────────────────────────────────────

    def plot_loss_curve(self):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(self.train_losses, label="训练损失", color="#2196F3")
        ax.plot(self.val_losses,   label="验证损失", color="#F44336")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("CFM Loss")
        ax.set_title(f"训练曲线 [{self.args.signal.upper()}] {self.args.mode}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = (Path(self.args.output_dir) /
                f"loss_{self.args.signal}_{self.args.mode}.png")
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"损失曲线已保存：{path}")

    @torch.no_grad()
    def visualize_samples(self, epoch: int):
        """生成几条样本波形，直观观察训练进度。"""
        self.model.eval()
        signal = self.args.signal.upper()

        # 三组典型物理条件（原始量纲）
        conditions = [
            {"e_dep": 20,  "t_drift": 100, "alpha": 0.02, "label": "低能短漂移"},
            {"e_dep": 150, "t_drift": 450, "alpha": 0.15, "label": "中能中漂移"},
            {"e_dep": 450, "t_drift": 800, "alpha": 0.40, "label": "高能长漂移"},
        ]
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=False)
        fig.suptitle(f"[{signal}] Epoch {epoch:03d} 生成波形预览")
        t_us = np.arange(self.args.waveform_len) * 4e-3   # 采样点 → μs

        for ax, cond in zip(axes, conditions):
            x_noise = torch.randn(1, 1, self.args.waveform_len, device=self.device)
            e   = torch.tensor([[cond["e_dep"]]],   device=self.device)
            td  = torch.tensor([[cond["t_drift"]]], device=self.device)
            a   = torch.tensor([[cond["alpha"]]],   device=self.device)
            wf  = sample_euler(self.model, x_noise, e, td, a, num_steps=20)
            wf  = wf.squeeze().cpu().numpy()
            ax.plot(t_us, wf, linewidth=0.6)
            ax.set_title(
                f"{cond['label']}  E={cond['e_dep']}PE  "
                f"t_drift={cond['t_drift']}μs  α={cond['alpha']}"
            )
            ax.set_ylabel("ADC (a.u.)")
        axes[-1].set_xlabel("时间 (μs)")

        path = (Path(self.args.output_dir) /
                f"{self.args.signal}_samples_epoch{epoch:03d}.png")
        plt.savefig(path, dpi=100, bbox_inches="tight")
        plt.close()

    # ── 主训练循环 ────────────────────────────────────────────────────────────

    def run(self):
        total_epochs = self.start_epoch + self.args.epochs
        print(f"\n开始训练，共 {self.args.epochs} 个epoch "
              f"（{self.start_epoch+1} → {total_epochs}）\n")

        for epoch in range(self.start_epoch, total_epochs):
            train_loss = self.train_one_epoch()
            val_loss   = self.validate()
            self.scheduler.step()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            lr_now = self.optimizer.param_groups[0]["lr"]
            print(f"Epoch [{epoch+1:03d}/{total_epochs:03d}]  "
                  f"train={train_loss:.4f}  val={val_loss:.4f}  "
                  f"lr={lr_now:.2e}")

            # 保存最优模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_path = self.save_checkpoint(epoch, val_loss, tag="_best")
                print(f"  ✓ 最优模型已保存：{best_path}")

            # 定期可视化
            if (epoch + 1) % self.args.vis_every == 0:
                self.visualize_samples(epoch + 1)

        # 保存最终模型
        final_path = self.save_checkpoint(total_epochs - 1, val_loss, tag="_final")
        print(f"\n训练完成！最终模型：{final_path}")
        self.plot_loss_curve()


# ─────────────────────────────────────────────────────────────────────────────
# 4. 命令行参数
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="PandaX 波形双子模型训练脚本")

    # 信号类型与训练模式
    parser.add_argument("--signal", type=str, required=True,
                        choices=["s1", "s2"],
                        help="训练 S1 子模型还是 S2 子模型")
    parser.add_argument("--mode", type=str, default="pretrain",
                        choices=["pretrain", "finetune"],
                        help="pretrain=物理预训练，finetune=LoRA微调")

    # 数据
    parser.add_argument("--data_path", type=str, required=True,
                        help="训练数据 .npz 文件路径")
    parser.add_argument("--waveform_len", type=int, default=WAVEFORM_LEN,
                        help=f"波形长度（默认 {WAVEFORM_LEN} 采样点）")
    parser.add_argument("--gen_fake_data", action="store_true",
                        help="自动生成模拟数据（调试用，无需真实数据）")

    # 模型结构
    parser.add_argument("--residual_layers",   type=int, default=22,
                        help="残差块层数（默认22，对应11级扩张率×2轮）")
    parser.add_argument("--residual_channels", type=int, default=64,
                        help="残差通道数（显存不足时可改为32）")
    parser.add_argument("--lora_rank",         type=int, default=4,
                        help="LoRA低秩旁路的秩（微调数据越少应越小）")

    # 训练超参数
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--batch_size",  type=int,   default=8,
                        help="批次大小（50000采样点波形显存占用较大，默认8）")
    parser.add_argument("--lr",          type=float, default=2e-4,
                        help="学习率（微调建议改为 5e-5）")
    parser.add_argument("--lambda_mask", type=float, default=0.1,
                        help="基线抑制BCE损失权重")

    # checkpoint
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="加载已有checkpoint（微调时必须指定预训练权重）")

    # 输出
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--vis_every",  type=int, default=10,
                        help="每隔多少epoch保存一次波形预览图")

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 5. 入口
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    # 调试模式：自动生成模拟数据
    if args.gen_fake_data:
        generate_fake_data(
            save_path    = args.data_path,
            signal_type  = args.signal,
            n_samples    = 200,          # 调试用少量样本，节省时间
            waveform_len = args.waveform_len,
        )

    trainer = Trainer(args)
    trainer.run()
