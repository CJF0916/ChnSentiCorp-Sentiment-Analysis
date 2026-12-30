"""独立评估：加载 models/best_model.pth，输出测试指标、混淆矩阵、案例与 Attention 可解释性图。"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader

from config import BEST_MODEL, LABEL_NAMES, MAX_LENGTH, MODEL_CONFIG, OUTPUTS_DIR
from dataset import BertTextDataset, get_tokenizer, load_split
from model import build_model

_CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(_CJK_FONT).exists():
    fm.fontManager.addfont(_CJK_FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=_CJK_FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False


def load_best(device):
    ckpt = torch.load(BEST_MODEL, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = build_model(cfg["model"], cfg, vocab_size=ckpt.get("vocab_size"))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, tokenizer_for(cfg, ckpt), cfg, ckpt


def tokenizer_for(cfg, ckpt):
    from transformers import AutoTokenizer
    model_cfg = json.loads(MODEL_CONFIG.read_text(encoding="utf-8")) if MODEL_CONFIG.exists() else {}
    return AutoTokenizer.from_pretrained(model_cfg.get("bert_name", "google-bert/bert-base-chinese"))


def predict_one(model, tok, text, device, max_length):
    enc = tok(text, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    tt = enc["token_type_ids"].to(device)
    with torch.no_grad():
        logits, attns = model(input_ids=ids, attention_mask=mask, token_type_ids=tt, output_attentions=True)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
    tokens = tok.convert_ids_to_tokens(ids.squeeze(0).cpu().tolist())
    cls_attn = attns[-1].squeeze(0).mean(dim=0)[0].cpu().tolist()
    weights = {}
    for t, w in zip(tokens, cls_attn):
        if t in ("[PAD]", "[CLS]", "[SEP]") or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t):
            continue
        clean = t.replace("##", "")
        weights[clean] = max(weights.get(clean, 0.0), float(w))
    top_tokens = sorted(weights.items(), key=lambda x: -x[1])[:10]
    return int(np.argmax(probs)), probs, top_tokens


def attention_heatmap(text, tokens_weights, out_path: Path, label: str, pred: str):
    W, H = 920, 190
    img = Image.new("RGB", (W, H), "#FAFBFD")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(_CJK_FONT, 16)
        f_small = ImageFont.truetype(_CJK_FONT, 14)
    except Exception:
        font = f_small = ImageFont.load_default()
    d.text((16, 10), f"Attention 可解释性 | 真实={label} 预测={pred}", fill="#1f2937", font=f_small)
    max_w = max((w for _, w in tokens_weights), default=1.0) or 1.0
    x, y = 16, 44
    for tok, w in tokens_weights:
        ratio = w / max_w
        bg = (int(255 - 110 * ratio), int(255 - 145 * ratio), int(255 - 55 * ratio))
        tw = max(38, len(tok) * 17 + 14)
        if x + tw > W - 16:
            x, y = 16, y + 38
            if y > H - 36:
                break
        d.rounded_rectangle([x, y, x + tw, y + 30], radius=6, fill=bg, outline="#cbd5e1")
        d.text((x + 6, y + 5), f"{tok} {ratio:.2f}", fill="#111827", font=font)
        x += tw + 6
    img.save(out_path)


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, cfg, ckpt = load_best(device)
    test_df = load_split("test")
    loader = DataLoader(
        BertTextDataset(test_df, tok, MAX_LENGTH, 0.0),
        batch_size=32, shuffle=False, num_workers=0,
    )

    y_true, y_prob = [], []
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
            )
            loss = criterion(logits, batch["label"].to(device))
            total_loss += loss.item() * batch["label"].size(0)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            y_prob.extend(probs[:, 1].tolist())
            y_true.extend(batch["label"].tolist())
    y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    macro_p = precision_score(y_true, y_pred, average="macro")
    macro_r = recall_score(y_true, y_pred, average="macro")
    auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(y_true, y_pred, target_names=[LABEL_NAMES[0], LABEL_NAMES[1]], digits=4)

    # 混淆矩阵图
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=160)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]],
                yticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]], ax=ax)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("ChnSentiCorp 测试集混淆矩阵（best_model.pth）")
    fig.tight_layout()
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    fig.savefig(cm_path)
    plt.close(fig)

    # 正确/错误案例（真实测试集）
    correct_cases, error_cases = [], []
    for _, row in test_df.iterrows():
        if len(correct_cases) >= 5 and len(error_cases) >= 2:
            break
        pred, probs, top_tok = predict_one(model, tok, row["text"], device, MAX_LENGTH)
        item = {
            "text": row["text"], "true": LABEL_NAMES[int(row["label"])],
            "pred": LABEL_NAMES[pred], "confidence": round(float(max(probs)), 4),
            "top_tokens": top_tok,
        }
        if pred == int(row["label"]) and len(correct_cases) < 5:
            correct_cases.append(item)
        elif pred != int(row["label"]) and len(error_cases) < 2:
            error_cases.append(item)

    for i, item in enumerate(error_cases[:2], 1):
        attention_heatmap(item["text"], item["top_tokens"], OUTPUTS_DIR / f"attention_error_{i}.png",
                          item["true"], item["pred"])

    # CPU 单条推理耗时（20 条，去掉首次预热）
    latencies = []
    for text in test_df["text"].head(21).tolist():
        t0 = time.perf_counter()
        predict_one(model, tok, text, device, MAX_LENGTH)
        latencies.append((time.perf_counter() - t0) * 1000)
    lat_mean = float(np.mean(latencies[1:]))

    metrics = {
        "model": ckpt["cfg"]["model"], "experiment": ckpt["cfg"]["name"],
        "best_epoch": ckpt["best_epoch"], "test_size": len(y_true),
        "test_loss": round(total_loss / len(y_true), 4),
        "accuracy": round(acc, 4), "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4), "macro_f1": round(macro_f1, 4),
        "roc_auc": round(auc, 4), "confusion_matrix": cm.tolist(),
        "classification_report": report, "avg_latency_ms": round(lat_mean, 2),
        "device": str(device),
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    (OUTPUTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUTS_DIR / "cases.json").write_text(
        json.dumps({"correct": correct_cases, "errors": error_cases}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("\n正确案例 5 条 / 错误案例 2 条 已写入 outputs/cases.json")


if __name__ == "__main__":
    main()
