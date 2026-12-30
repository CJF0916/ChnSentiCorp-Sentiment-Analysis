"""根据真实训练历史与样例卡片，绘制报告所需系统流程图、实验对比曲线与样例拼图。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

from config import OUTPUTS_DIR, RUNS_DIR

_CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(_CJK_FONT).exists():
    fm.fontManager.addfont(_CJK_FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=_CJK_FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def copy_existing():
    mapping = {
        OUTPUTS_DIR / "class_distribution.png": "class_distribution.png",
        OUTPUTS_DIR / "length_distribution.png": "length_distribution.png",
        OUTPUTS_DIR / "tensorboard_scalars.png": "tensorboard_scalars.png",
        OUTPUTS_DIR / "confusion_matrix.png": "confusion_matrix.png",
        OUTPUTS_DIR / "attention_error_1.png": "attention_error_1.png",
        OUTPUTS_DIR / "attention_error_2.png": "attention_error_2.png",
        OUTPUTS_DIR / "frontend_positive.png": "frontend_positive.png",
        OUTPUTS_DIR / "frontend_negative.png": "frontend_negative.png",
        OUTPUTS_DIR / "frontend_error.png": "frontend_error.png",
    }
    for src, dst in mapping.items():
        if src.exists():
            (FIG / dst).write_bytes(src.read_bytes())


def make_sample_grids():
    files = sorted((ROOT / "dataset" / "samples").glob("sample_*.png"))
    for part in range(2):
        chunk = files[part * 6:(part + 1) * 6]
        if not chunk:
            continue
        card_w, card_h = 900, 260
        grid = Image.new("RGB", (card_w * 2 + 30, card_h * 3 + 40), "#E8EDF5")
        for i, f in enumerate(chunk):
            im = Image.open(f).convert("RGB")
            x = 10 + (i % 2) * (card_w + 10)
            y = 10 + (i // 2) * (card_h + 10)
            grid.paste(im, (x, y))
        grid.save(FIG / f"samples_grid_{part + 1}.png")


def make_system_flowchart():
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=170)
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 5.4); ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#334155", fs=9.5, tc="#111827"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=fc, edgecolor=ec, linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.4))

    ax.text(0.25, 5.05, "离线训练链路", fontsize=11, fontweight="bold", color="#1D4ED8")
    ax.text(0.25, 2.55, "在线推理链路", fontsize=11, fontweight="bold", color="#0F766E")
    box(0.3, 4.15, 1.8, 0.62, "ChnSentiCorp\n真实评论数据", "#DBEAFE")
    box(2.5, 4.15, 1.7, 0.62, "哈希去重 / 划分\ntrain-val-test", "#DBEAFE")
    box(4.6, 4.15, 1.8, 0.62, "BERT Tokenizer\n+Pytorch Dataset", "#E0E7FF")
    box(6.8, 4.15, 1.7, 0.62, "BertClassifier\n训练/反向传播", "#E0E7FF")
    box(8.8, 4.15, 1.4, 0.62, "TensorBoard\nruns/", "#FEF3C7")
    arrow(2.1, 4.46, 2.5, 4.46); arrow(4.2, 4.46, 4.6, 4.46)
    arrow(6.4, 4.46, 6.8, 4.46); arrow(8.5, 4.46, 8.8, 4.46)
    box(6.8, 3.15, 1.7, 0.62, "best_model.pth\n按验证集选择", "#DCFCE7")
    arrow(7.65, 4.15, 7.65, 3.77)
    arrow(7.65, 3.15, 5.85, 2.04)

    box(0.3, 1.42, 1.9, 0.62, "浏览器前端\n文本输入与校验", "#CCFBF1")
    box(2.6, 1.42, 1.9, 0.62, "POST /predict\nFlask 接口", "#CCFBF1")
    box(4.9, 1.42, 1.9, 0.62, "加载 best_model.pth\n实时 forward", "#D1FAE5")
    box(7.15, 1.42, 2.9, 0.62, "类别 / 置信度 / 概率分布\n耗时 / Attention 关键词", "#D1FAE5")
    arrow(2.2, 1.73, 2.6, 1.73); arrow(4.5, 1.73, 4.9, 1.73)
    arrow(6.8, 1.73, 7.15, 1.73)
    ax.text(0.3, 0.55, "关键约束：训练、验证、测试零泄漏；前端结果全部由保存的 PyTorch 权重实时推理，不写死输出。",
            fontsize=9, color="#475569")
    fig.tight_layout()
    fig.savefig(FIG / "system_flowchart.png")
    plt.close(fig)


def make_training_curves():
    hist = {}
    for d in sorted(RUNS_DIR.glob("E*")):
        f = d / "training_history.json"
        if f.exists():
            hist[d.name] = json.loads(f.read_text(encoding="utf-8"))
    if not hist:
        return
    colors = ["#E67E22", "#2E86C1", "#16A085"]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.4), dpi=170)
    labels = {"train_loss": "训练 Loss", "val_loss": "验证 Loss", "train_acc": "训练准确率", "val_acc": "验证准确率"}
    for ax, (loss_key, acc_key), title in zip(
        axes, [("train_loss", "val_loss"), ("train_acc", "val_acc")],
        ["训练与验证 Loss 曲线（三组实验）", "训练与验证准确率曲线（三组实验）"],
    ):
        for (name, h), color in zip(hist.items(), colors):
            epochs = [r["epoch"] for r in h["history"]]
            ax.plot(epochs, [r[loss_key] for r in h["history"]], "-o", color=color, lw=1.8, ms=4, label=f"{name} - {labels[loss_key]}")
            ax.plot(epochs, [r[acc_key] for r in h["history"]], "--s", color=color, lw=1.4, ms=3, alpha=0.75, label=f"{name} - {labels[acc_key]}")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss" if "Loss" in title else "Accuracy")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)


if __name__ == "__main__":
    copy_existing()
    make_sample_grids()
    make_system_flowchart()
    make_training_curves()
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
