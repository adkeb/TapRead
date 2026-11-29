@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === 英语教材智能点读系统 (Windows 一键启动) ===
where uv >nul 2>nul
if errorlevel 1 (
  echo 请先安装 uv: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  pause
  exit /b 1
)
echo 1. 同步 Python 依赖...
uv sync --python 3.12
echo 2. 启动点读服务 (http://127.0.0.1:8000)...
start "" "http://127.0.0.1:8000"
uv run python -m backend.cli serve --host 127.0.0.1 --port 8000
pause
