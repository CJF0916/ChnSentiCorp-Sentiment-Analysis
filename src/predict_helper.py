"""公用单条文本推理函数，供 CLI 与评估脚本调用。"""
import re
import torch
from config import LABEL_NAMES


def infer_text(model, tokenizer, text: str, device, max_length: int = 128):
    enc = tokenizer(text, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    tt = enc["token_type_ids"].to(device)
    with torch.no_grad():
        logits, attentions = model(input_ids=ids, attention_mask=mask, token_type_ids=tt, output_attentions=True)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
    pred = int(max(range(len(probs)), key=lambda i: probs[i]))
    ranked = sorted(
        [{"class": LABEL_NAMES[i], "label": i, "score": round(float(p), 4)} for i, p in enumerate(probs)],
        key=lambda x: -x["score"],
    )
    tokens = tokenizer.convert_ids_to_tokens(ids.squeeze(0).cpu().tolist())
    cls_attn = attentions[-1].squeeze(0).mean(dim=0)[0].cpu().tolist()
    weights = {}
    for tok, w in zip(tokens, cls_attn):
        if tok in ("[PAD]", "[CLS]", "[SEP]") or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", tok):
            continue
        clean = tok.replace("##", "")
        weights[clean] = max(weights.get(clean, 0.0), float(w))
    return {
        "prediction": LABEL_NAMES[pred],
        "label": pred,
        "confidence": round(float(probs[pred]), 4),
        "probabilities": {LABEL_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)},
        "top3": ranked,
        "attention_tokens": [{"token": k, "weight": round(v, 4)}
                             for k, v in sorted(weights.items(), key=lambda x: -x[1])[:12]],
    }
