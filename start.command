#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "=== 英语教材智能点读系统 (macOS 一键启动) ==="
if ! command -v uv >/dev/null 2>&1; then
  echo "未检测到 uv，正在自动安装 uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "1. 同步 Python 依赖..."
uv sync --python 3.12
echo "2. 启动点读服务 (http://127.0.0.1:8000)..."
(sleep 2 && open "http://127.0.0.1:8000") &
exec uv run python -m backend.cli serve --host 127.0.0.1 --port 8000
