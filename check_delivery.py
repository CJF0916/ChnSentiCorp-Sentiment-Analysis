"""递交前自动自查：按《深度学习案例项目要求》逐项检查文件、日志与模型加载。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import torch
from dataset import get_tokenizer
from predict_helper import infer_text
from train import EXPS

checks = []
def chk(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")

for p in ["README.md", "requirements.txt", "source_repository.txt", "Dockerfile",
          "src/train.py", "src/evaluate.py", "src/predict.py", "src/model.py", "src/app.py",
          "frontend/macaron.html", "frontend/index.html", "frontend/style.css", "frontend/script.js",
          "dataset/dataset_manifest.csv", "models/best_model.pth", "models/model_config.json"]:
    f = ROOT / p
    chk(f"文件存在 {p}", f.exists() and f.stat().st_size > 0, f"{f.stat().st_size if f.exists() else 0} B")

for exp in EXPS.values():
    d = ROOT / "runs" / exp["name"]
    ev = list(d.glob("events.out.tfevents.*")) if d.exists() else []
    chk(f"TensorBoard 日志 {exp['name']}", len(ev) > 0 and ev[0].stat().st_size > 100,
        f"{ev[0].stat().st_size if ev else 0} B")

samples = list((ROOT / "dataset" / "samples").glob("sample_*.png"))
chk("样例图 ≥10 张", len(samples) >= 10, f"{len(samples)} 张")

report = list((ROOT / "report").glob("*.docx"))
chk("Word 报告 .docx", len(report) > 0, report[0].name if report else "缺失")

videos = list((ROOT / "video").glob("*.mp4"))
chk("演示视频 MP4", len(videos) > 0, videos[0].name if videos else "缺失")

link = (ROOT / "source_repository.txt").read_text(encoding="utf-8")
chk("源码链接已填写真实地址", "https://github.com/" in link and "【待填" not in link,
    "需由本人推送公开仓库后填写")

# 真实加载与推理
try:
    ckpt = torch.load(ROOT / "models" / "best_model.pth", map_location="cpu", weights_only=False)
    from model import build_model
    model = build_model(ckpt["cfg"]["model"], ckpt["cfg"], vocab_size=ckpt.get("vocab_size"))
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    tok = get_tokenizer()
    res = infer_text(model, tok, "房间干净整洁，前台服务热情，下次还会再来", torch.device("cpu"), 128)
    chk("best_model.pth 加载与真实推理", True, f"{res['prediction']} conf={res['confidence']}")
except Exception as e:
    chk("best_model.pth 加载与真实推理", False, repr(e))

failed = [c[0] for c in checks if not c[1]]
print("\n=== 自查汇总 ===")
print(f"通过 {len(checks)-len(failed)} / {len(checks)}")
if failed:
    print("未通过：")
    for f in failed:
        print("  -", f)
