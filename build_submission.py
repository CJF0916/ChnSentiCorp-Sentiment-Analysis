"""按《深度学习案例项目要求》第 3 节目录结构打包提交压缩包并生成 checksums.txt。"""
import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ZIP_NAME = "25大数据本_中文商品评论情感分析.zip"
ZIP_PATH = ROOT.parent / ZIP_NAME
INNER = "25大数据本_中文商品评论情感分析"

EXCLUDE_DIRS = {".venv", "__pycache__", "_tmp", "raw_video", "stage2", ".git"}
EXCLUDE_EXTS = {".pyc", ".webm"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # 关键文件校验值
    key_files = [
        "models/best_model.pth", "models/model_config.json",
        "dataset/dataset_manifest.csv", "dataset/clean_data.csv",
        "README.md", "requirements.txt", "source_repository.txt",
    ]
    lines = ["# 关键文件 SHA-256 校验值", ""]
    for rel in key_files:
        p = ROOT / rel
        if p.exists():
            lines.append(f"{sha256(p)}  {rel}")
    for d in sorted((ROOT / "runs").glob("E*")):
        for f in sorted(d.glob("events.out.tfevents.*")):
            lines.append(f"{sha256(f)}  runs/{d.name}/{f.name}")
    (ROOT / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if any(part in EXCLUDE_DIRS for part in rel.parts) or p.suffix in EXCLUDE_EXTS:
                continue
            # runs/ 下各实验的中间权重与 models/best_model.pth 重复，仅保留最终权重以控制包体积
            if rel.parts[0] == "runs" and p.name == "best_model.pth":
                continue
            if p.name.startswith("build_submission.py") or p.name.startswith("push_to_github.sh"):
                pass  # 保留脚本便于复现
            z.write(p, f"{INNER}/{rel.as_posix()}")
    print(f"[zip] {ZIP_PATH}  {ZIP_PATH.stat().st_size/1024/1024:.2f} MB")
    print(f"[checksums] {ROOT / 'checksums.txt'}")
    print("提示：提交前请替换报告封面、source_repository.txt 中的个人信息与 GitHub 公开仓库链接。")


if __name__ == "__main__":
    main()
