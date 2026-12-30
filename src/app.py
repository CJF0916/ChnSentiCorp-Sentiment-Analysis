"""Flask 后端：加载 models/best_model.pth，提供真实实时推理接口与前端页面。

启动：python src/app.py   访问：http://127.0.0.1:5000
"""
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from flask import Flask, jsonify, request, send_from_directory
from transformers import AutoTokenizer

from config import BEST_MODEL, LABEL_NAMES, MODEL_CONFIG
from model import build_model

FRONTEND_DIR = ROOT / "frontend"
MAX_CHARS = 1500
MIN_CHARS = 2

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024


def load_service():
    if not BEST_MODEL.exists():
        raise FileNotFoundError(f"未找到模型权重：{BEST_MODEL}，请先完成训练")
    ckpt = torch.load(BEST_MODEL, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model_cfg = json.loads(MODEL_CONFIG.read_text(encoding="utf-8")) if MODEL_CONFIG.exists() else {}
    model = build_model(cfg["model"], cfg, vocab_size=ckpt.get("vocab_size"))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.get("bert_name", "google-bert/bert-base-chinese"))
    return model, tokenizer, cfg, model_cfg


MODEL, TOKENIZER, TRAIN_CFG, MODEL_META = load_service()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL.to(DEVICE).eval()


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "macaron.html")


@app.route("/classic")
def classic_index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": True,
        "model_version": MODEL_META.get("version", "v1.0"),
        "device": str(DEVICE),
    })


@app.route("/model-info")
def model_info():
    return jsonify({
        "model_name": MODEL_META.get("model_name", "ChnSentiClassifier"),
        "model_type": TRAIN_CFG["model"],
        "model_version": MODEL_META.get("version", "v1.0"),
        "experiment": MODEL_META.get("experiment", ""),
        "best_epoch": MODEL_META.get("best_epoch", 0),
        "best_val_acc": MODEL_META.get("best_val_acc", 0),
        "max_length": TRAIN_CFG["max_length"],
        "labels": [LABEL_NAMES[i] for i in range(2)],
        "device": str(DEVICE),
        "total_params": sum(p.numel() for p in MODEL.parameters()),
    })


@app.route("/predict", methods=["POST"])
def predict():
    t0 = time.perf_counter()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "请求体必须为 JSON 格式", "code": "INVALID_JSON"}), 400
    text = payload.get("text", "")
    if not isinstance(text, str):
        return jsonify({"error": "text 字段必须为字符串", "code": "INVALID_TYPE"}), 400
    text = text.strip()
    if len(text) < MIN_CHARS:
        return jsonify({"error": f"请输入至少 {MIN_CHARS} 个字符的评论内容", "code": "EMPTY_TEXT"}), 400
    if len(text) > MAX_CHARS:
        return jsonify({"error": f"评论长度超过 {MAX_CHARS} 字符限制，请精简后重试", "code": "TOO_LONG"}), 400

    try:
        enc = TOKENIZER(
            text,
            max_length=TRAIN_CFG["max_length"],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)
        token_type_ids = enc["token_type_ids"].to(DEVICE)
        with torch.no_grad():
            logits, attentions = MODEL(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                output_attentions=True,
            )
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        pred = int(max(range(len(probs)), key=lambda i: probs[i]))
        conf = float(probs[pred])
        # 二分类任务共 2 类，按概率降序输出全部类别（等价于 Top-3 的完整概率展示）
        ranked = sorted(
            [{"class": LABEL_NAMES[i], "label": i, "score": round(float(p), 4)} for i, p in enumerate(probs)],
            key=lambda x: -x["score"],
        )

        # Attention 可解释性：取最后一层多头平均，按 token 聚合
        tokens = TOKENIZER.convert_ids_to_tokens(input_ids.squeeze(0).cpu().tolist())
        last_attn = attentions[-1].squeeze(0).mean(dim=0)  # [seq, seq]
        cls_attn = last_attn[0]
        weights, seen_tokens = [], {}
        for tok, w in zip(tokens, cls_attn.cpu().tolist()):
            if tok in ("[PAD]", "[CLS]", "[SEP]") or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", tok):
                continue
            clean = tok.replace("##", "")
            seen_tokens[clean] = max(seen_tokens.get(clean, 0.0), float(w))
        for tok, w in sorted(seen_tokens.items(), key=lambda x: -x[1])[:12]:
            weights.append({"token": tok, "weight": round(w, 4)})

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return jsonify({
            "prediction": LABEL_NAMES[pred],
            "label": pred,
            "confidence": round(conf, 4),
            "probabilities": {LABEL_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)},
            "top3": ranked,
            "top_k_note": "二分类任务共 2 个类别，已按概率降序展示全部类别",
            "latency_ms": latency_ms,
            "model_version": MODEL_META.get("version", "v1.0"),
            "attention_tokens": weights,
            "input_chars": len(text),
        })
    except Exception as exc:
        app.logger.exception("inference failed")
        return jsonify({"error": f"模型推理失败：{exc}", "code": "INFERENCE_ERROR"}), 500


if __name__ == "__main__":
    print(f"[model loaded] {MODEL_META.get('model_name')} on {DEVICE}, params={sum(p.numel() for p in MODEL.parameters()):,}", flush=True)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False, threaded=True)
