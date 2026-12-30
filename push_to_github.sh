#!/usr/bin/env bash
# 将本项目推送到你自己的 GitHub 公开仓库
# 用法：bash push_to_github.sh <GitHub用户名> <仓库名>
# 例：  bash push_to_github.sh CJF0916 ChnSentiCorp-Sentiment-Analysis
set -euo pipefail
USER="${1:?请传入 GitHub 用户名，例如 CJF0916}"
REPO="${2:?请传入仓库名，例如 ChnSentiCorp-Sentiment-Analysis}"
cd "$(dirname "$0")"

command -v git >/dev/null || { echo "未找到 git，请先安装 Git for Windows：https://git-scm.com/download/win"; exit 1; }

if [ ! -d .git ]; then
  git init
  git branch -M main
fi

git add -A

# 高于 GitHub 100 MB 上限的文件会在 push 时被拒绝，提前拦截
BIG=$(git diff --cached --name-only | while read -r f; do
  [ -f "$f" ] && [ "$(stat -c%s "$f" 2>/dev/null || stat -f%z "$f")" -gt 104857600 ] && echo "$f"
done || true)
if [ -n "$BIG" ]; then
  echo "以下文件超过 100 MB，已中止（请检查 .gitignore）："; echo "$BIG"; exit 1
fi

git -c user.name="${GIT_USER_NAME:-$(git config user.name || echo student)}" \
    -c user.email="${GIT_USER_EMAIL:-$(git config user.email || echo student@example.com)}" \
    commit -m "Initial commit: ChnSentiCorp 中文商品评论情感分析项目"
git remote remove origin 2>/dev/null || true
git remote add origin "https://github.com/${USER}/${REPO}.git"
git push -u origin main
echo "仓库地址：https://github.com/${USER}/${REPO}"
echo "请确认仓库为 Public，并把该地址填入 source_repository.txt 与报告封面。"
