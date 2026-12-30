"""独立推理脚本：加载 models/best_model.pth，对单条评论进行预测。

用法：
    python src/predict.py --text "服务态度很好，房间干净整洁"
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from config import BEST_MODEL, LABEL_NAMES
from evaluate import load_best
from predict_helper import infer_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True, help="待预测的中文评论")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    args = parser.parse_args()
    if not BEST_MODEL.exists():
        raise FileNotFoundError(f"模型文件不存在：{BEST_MODEL}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, cfg, ckpt = load_best(device)
    t0 = time.perf_counter()
    result = infer_text(model, tok, args.text, device, cfg["max_length"])
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["model_version"] = "v1.0"
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else
          f"预测类别：{result['prediction']} | 置信度：{result['confidence']*100:.2f}% | "
          f"概率：{result['probabilities']} | 耗时：{result['latency_ms']} ms")


if __name__ == "__main__":
    main()
