"""
PandaX 波形双子模型 —— 可视化脚本

功能：
  1. 分别用 S1/S2 子模型生成波形片段
  2. 按 t_drift 拼接成完整事件波形
  3. 三栏展示：S1局部放大 | S2局部放大 | 完整事件波形

用法：
  # 未训练（接口验证）
  python visualize_waveform.py

  # 加载已训练权重
  python visualize_waveform.py
      --s1_ckpt ./checkpoints/s1_pretrain_best.pth
      --s2_ckpt ./checkpoints/s2_pretrain_best.pth
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import numpy as np
import torch
import matplotlib
matplotlib.rcParams["font.family"] = "Microsoft YaHei"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

from diffwave_flow_matching import (
    FlowMatchingWaveNet,
    PandaXWaveformSystem,
    sample_euler,
    WAVEFORM_LEN,
    NS_PER_SAMPLE,
)


# ─────────────────────────────────────────────────────────────────────────────
# 参数
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1_ckpt",     type=str, default=None,
                        help="S1子模型checkpoint路径（不传则用随机权重）")
    parser.add_argument("--s2_ckpt",     type=str, default=None,
                        help="S2子模型checkpoint路径")
    parser.add_argument("--s1_len",      type=int, default=5_000,
                        help="S1片段长度（采样点，默认5000≈20μs）")
    parser.add_argument("--s2_len",      type=int, default=10_000,
                        help="S2片段长度（采样点，默认10000≈40μs）")
    parser.add_argument("--num_steps",   type=int, default=50,
                        help="ODE积分步数")
    parser.add_argument("--output",      type=str, default="waveform_output.png",
                        help="输出图片路径")
    parser.add_argument("--residual_channels", type=int, default=64)
    parser.add_argument("--residual_layers",   type=int, default=22)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 模型加载
# ─────────────────────────────────────────────────────────────────────────────

def load_model(ckpt_path, device, model_kwargs):
    model = FlowMatchingWaveNet(**model_kwargs).to(device)
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"已加载权重：{ckpt_path}")
    else:
        print("未指定checkpoint，使用随机初始化权重（输出为随机基线）")
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 生成一组完整事件波形
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_event(
    s1_model,
    s2_model,
    system,
    e_dep,       # float，PE
    t_drift,     # float，μs
    alpha,       # float，0~1
    s1_len,
    s2_len,
    num_steps,
    device,
):
    """生成一条完整事件波形，返回 S1片段、S2片段、完整波形（均为numpy数组）。"""
    e   = torch.tensor([[e_dep]],   device=device)
    td  = torch.tensor([[t_drift]], device=device)
    a   = torch.tensor([[alpha]],   device=device)

    # 生成 S1
    noise_s1 = torch.randn(1, 1, s1_len, device=device)
    s1_wf    = sample_euler(s1_model, noise_s1, e, td, a, num_steps=num_steps)

    # 生成 S2
    noise_s2 = torch.randn(1, 1, s2_len, device=device)
    s2_wf    = sample_euler(s2_model, noise_s2, e, td, a, num_steps=num_steps)

    # 拼接成完整波形
    full_wf = system.assemble_waveform(s1_wf, s2_wf, td, total_len=WAVEFORM_LEN)

    return (
        s1_wf.squeeze().cpu().numpy(),
        s2_wf.squeeze().cpu().numpy(),
        full_wf.squeeze().cpu().numpy(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 主绘图函数
# ─────────────────────────────────────────────────────────────────────────────

def plot_events(args, device):
    model_kwargs = dict(
        in_channels       = 1,
        residual_channels = args.residual_channels,
        residual_layers   = args.residual_layers,
        kernel_size       = 3,
        lora_rank         = 4,
    )

    # 加载模型
    s1_model = load_model(args.s1_ckpt, device, model_kwargs)
    s2_model = load_model(args.s2_ckpt, device, model_kwargs)
    system   = PandaXWaveformSystem(model_kwargs).to(device)
    system.s1_model = s1_model
    system.s2_model = s2_model

    # 三组物理条件（原始量纲）
    conditions = [
        {"e_dep": 30,  "t_drift": 100, "alpha": 0.02,
         "label": "低能  E=30PE  t=100μs  α=0.02", "color": "#2196F3"},
        {"e_dep": 150, "t_drift": 450, "alpha": 0.15,
         "label": "中能  E=150PE  t=450μs  α=0.15", "color": "#4CAF50"},
        {"e_dep": 400, "t_drift": 800, "alpha": 0.40,
         "label": "高能  E=400PE  t=800μs  α=0.40", "color": "#F44336"},
    ]

    # 时间轴
    us_per_sample = NS_PER_SAMPLE / 1e3          # 4ns → 0.004μs
    t_s1   = np.arange(args.s1_len)  * us_per_sample
    t_s2   = np.arange(args.s2_len)  * us_per_sample
    t_full = np.arange(WAVEFORM_LEN) * us_per_sample

    # ── 图布局：3行 × 3列（S1局部 | S2局部 | 完整波形）────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        "PandaX 波形双子模型生成结果\n"
        "（未训练模型输出为随机基线，训练后将呈现S1/S2物理形状）",
        fontsize=13,
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    for row, cond in enumerate(conditions):
        s1_arr, s2_arr, full_arr = generate_event(
            s1_model, s2_model, system,
            e_dep    = cond["e_dep"],
            t_drift  = cond["t_drift"],
            alpha    = cond["alpha"],
            s1_len   = args.s1_len,
            s2_len   = args.s2_len,
            num_steps= args.num_steps,
            device   = device,
        )
        c = cond["color"]

        # ── 左：S1 局部放大 ───────────────────────────────────────────────
        ax_s1 = fig.add_subplot(gs[row, 0])
        ax_s1.plot(t_s1, s1_arr, color=c, linewidth=0.7)
        ax_s1.axhline(0, color="gray", linewidth=0.4, linestyle="--")
        ax_s1.set_title(f"S1 局部  {cond['label']}", fontsize=8)
        ax_s1.set_xlabel("时间 (μs)", fontsize=8)
        ax_s1.set_ylabel("ADC (a.u.)", fontsize=8)
        ax_s1.tick_params(labelsize=7)

        # ── 中：S2 局部放大 ───────────────────────────────────────────────
        ax_s2 = fig.add_subplot(gs[row, 1])
        ax_s2.plot(t_s2, s2_arr, color=c, linewidth=0.7)
        ax_s2.axhline(0, color="gray", linewidth=0.4, linestyle="--")
        ax_s2.set_title(f"S2 局部  {cond['label']}", fontsize=8)
        ax_s2.set_xlabel("时间 (μs)", fontsize=8)
        ax_s2.set_ylabel("ADC (a.u.)", fontsize=8)
        ax_s2.tick_params(labelsize=7)

        # ── 右：完整事件波形 ──────────────────────────────────────────────
        ax_full = fig.add_subplot(gs[row, 2])
        ax_full.plot(t_full, full_arr, color=c, linewidth=0.5, alpha=0.85)
        ax_full.axhline(0, color="gray", linewidth=0.4, linestyle="--")

        # 标注 S1 和 S2 所在区域
        s1_end_us = args.s1_len * us_per_sample
        s2_start_us = s1_end_us + cond["t_drift"]
        s2_end_us   = s2_start_us + args.s2_len * us_per_sample
        ymin, ymax = ax_full.get_ylim()
        ax_full.axvspan(0,           s1_end_us,  alpha=0.08, color="blue",  label="S1区域")
        ax_full.axvspan(s2_start_us, min(s2_end_us, t_full[-1]),
                        alpha=0.08, color="red",   label="S2区域")
        ax_full.legend(fontsize=6, loc="upper right")
        ax_full.set_title(f"完整事件  {cond['label']}", fontsize=8)
        ax_full.set_xlabel("时间 (μs)", fontsize=8)
        ax_full.set_ylabel("ADC (a.u.)", fontsize=8)
        ax_full.tick_params(labelsize=7)

    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"\n图像已保存：{args.output}")
    plt.show()

    # ── 数值统计 ──────────────────────────────────────────────────────────────
    print("\n── 生成波形统计（完整事件） ──")
    print(f"{'条件':<30} {'均值':>8} {'标准差':>8} {'最大值':>8} {'最小值':>8}")
    print("-" * 66)
    for cond in conditions:
        _, _, full_arr = generate_event(
            s1_model, s2_model, system,
            e_dep=cond["e_dep"], t_drift=cond["t_drift"], alpha=cond["alpha"],
            s1_len=args.s1_len, s2_len=args.s2_len,
            num_steps=args.num_steps, device=device,
        )
        print(f"{cond['label']:<30} "
              f"{full_arr.mean():>8.2f} "
              f"{full_arr.std():>8.2f} "
              f"{full_arr.max():>8.2f} "
              f"{full_arr.min():>8.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备：{device}")
    plot_events(args, device)
