"""下载、清洗并划分 ChnSentiCorp 真实数据集，生成清单与样例证据。

数据来源：Hugging Face `lansinuote/ChnSentiCorp`（中文商品与酒店评论情感二分类）。
官方已提供 train/validation/test 三个独立划分，本脚本进一步做：
  1. 去除空文本与 HTML 残留；
  2. 按文本 SHA-256 哈希去重，并显式校验跨集合无重复（防数据泄漏）；
  3. 输出 dataset/dataset_manifest.csv 与 dataset/clean_data.csv；
  4. 生成 ≥10 张样例评论卡片图与类别分布图作为报告证据。
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFont

from config import CLEAN_DATA, DATA_DIR, LABEL_NAMES, OUTPUTS_DIR, SEED

_CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(_CJK_FONT).exists():
    fm.fontManager.addfont(_CJK_FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=_CJK_FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False


def clean_text(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def text_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def get_font(size: int):
    for p in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def wrap_cn(text: str, max_chars: int = 34):
    lines, cur = [], ""
    for ch in text:
        cur += ch
        if len(cur) >= max_chars:
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    return lines


def make_sample_cards(df: pd.DataFrame, out_dir: Path, n_per_class: int = 6):
    """每类抽取 6 条真实评论，渲染为带类别、哈希与来源标注的样例卡片。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = 0
    for label in sorted(LABEL_NAMES.keys()):
        sub = df[df["label"] == label].head(n_per_class)
        for _, row in sub.iterrows():
            idx += 1
            W, H = 900, 260
            img = Image.new("RGB", (W, H), "#F7F9FC")
            d = ImageDraw.Draw(img)
            f_title = get_font(22)
            f_body = get_font(17)
            f_small = get_font(14)
            color = "# C0392B".replace(" ", "") if label == 0 else "#1E8449"
            d.rectangle([0, 0, W, 52], fill=color)
            d.text((20, 12), f"样例 {idx:02d}   类别：{LABEL_NAMES[label]} (label={label})", fill="white", font=f_title)
            lines = wrap_cn(row["text"], 46)[:4]
            y = 68
            for ln in lines:
                d.text((20, y), ln, fill="#222222", font=f_body)
                y += 28
            d.text((20, 220), f"split={row['split']}  hash={row['text_hash']}  来源：lansinuote/ChnSentiCorp", fill="#666666", font=f_small)
            img.save(out_dir / f"sample_{idx:02d}_{LABEL_NAMES[label]}.png")
    return idx


def plot_distribution(df: pd.DataFrame, out_path: Path):
    order = ["train", "validation", "test"]
    labels = [LABEL_NAMES[0], LABEL_NAMES[1]]
    pos = np.arange(len(order))
    width = 0.34
    neg_counts = [int(((df["split"] == s) & (df["label"] == 0)).sum()) for s in order]
    pos_counts = [int(((df["split"] == s) & (df["label"] == 1)).sum()) for s in order]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    b1 = ax.bar(pos - width / 2, neg_counts, width, label=labels[0], color="#E74C3C")
    b2 = ax.bar(pos + width / 2, pos_counts, width, label=labels[1], color="#2E86C1")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 40, str(int(b.get_height())), ha="center", fontsize=10)
    ax.set_xticks(pos)
    ax.set_xticklabels(["训练集 train", "验证集 validation", "测试集 test"])
    ax.set_ylabel("样本数量 / 条")
    ax.set_title("ChnSentiCorp 各类别样本数量与划分分布")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    # 长度分布
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    for label, color in [(0, "#E74C3C"), (1, "#2E86C1")]:
        data = df[df["label"] == label]["char_len"].clip(upper=400)
        ax.hist(data, bins=40, alpha=0.55, label=labels[label], color=color)
    ax.set_xlabel("评论字符长度（截断显示至 400）")
    ax.set_ylabel("频次")
    ax.set_title("评论长度分布（决定 max_length=128）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path.parent / "length_distribution.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="重新从 Hugging Face 下载并生成清单")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if CLEAN_DATA.exists() and not args.force:
        print(f"[skip] 已存在 {CLEAN_DATA}，如需重建请加 --force")
        return

    ds = load_dataset("lansinuote/ChnSentiCorp")
    rows, dropped_empty, dropped_dup, cross_split_dup = [], 0, 0, 0
    seen = {}
    split_map = {"train": "train", "validation": "validation", "test": "test"}
    for split in split_map:
        for item in ds[split]:
            txt = clean_text(item["text"])
            if len(txt) < 4:
                dropped_empty += 1
                continue
            h = text_hash(txt)
            if h in seen:
                dropped_dup += 1
                if seen[h] != split:
                    cross_split_dup += 1
                continue
            seen[h] = split
            rows.append({
                "split": split,
                "label": int(item["label"]),
                "text_hash": h,
                "char_len": len(txt),
                "text": txt,
            })

    df = pd.DataFrame(rows)
    # 显式校验三集合无交集
    sets = {s: set(df[df["split"] == s]["text_hash"]) for s in split_map}
    leak = (sets["train"] & sets["validation"]) | (sets["train"] & sets["test"]) | (sets["validation"] & sets["test"])
    assert len(leak) == 0, f"检测到跨集合数据泄漏: {len(leak)}"

    manifest = df[["split", "label", "text_hash", "char_len"]].copy()
    manifest["label_name"] = manifest["label"].map(LABEL_NAMES)
    manifest.to_csv(DATA_DIR / "dataset_manifest.csv", index=False, encoding="utf-8-sig")
    df.to_csv(CLEAN_DATA, index=False, encoding="utf-8-sig")

    n_cards = make_sample_cards(df, DATA_DIR / "samples")
    plot_distribution(df, OUTPUTS_DIR / "class_distribution.png")

    stats = {
        "source": "Hugging Face: lansinuote/ChnSentiCorp",
        "license": "数据集页面标注为公开中文情感分析语料，仅限课程学习与学术评测使用",
        "raw_counts": {k: len(ds[k]) for k in split_map},
        "clean_counts": {s: int((df["split"] == s).sum()) for s in split_map},
        "label_counts": {LABEL_NAMES[k]: int((df["label"] == k).sum()) for k in LABEL_NAMES},
        "dropped_empty": dropped_empty,
        "dropped_duplicate": dropped_dup,
        "cross_split_duplicate_removed": cross_split_dup,
        "cross_split_leak": len(leak),
        "sample_cards": n_cards,
        "seed": SEED,
    }
    (DATA_DIR / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("类别×划分统计：")
    print(pd.crosstab(df["split"], df["label"].map(LABEL_NAMES)))


if __name__ == "__main__":
    main()
