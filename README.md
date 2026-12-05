# TapRead — 英语教材智能点读系统
> **English Overview** ([Live Project Page](https://adkeb.github.io/TapRead/))  
> **TapRead** is a dual-track (offline precompiled + on-demand streaming) AI English textbook point-and-read system covering 55 K–12 textbooks (6,620 pages, 164,392 utterances, 2.25M+ word-level timestamps).  
> - **Pipeline**: `PP-DocLayoutV3` layout analysis with asymmetric IoB denoising → `PP-OCRv6` (`RapidOCR` ONNX) word/line boxes → `XY-Cut++` reading order & multi-rect cross-line aggregation → confidence-gated LLM correction with a normalized edit-distance veto gate (`backend/pipeline/llm_gate.py`) → `Kokoro-82M` 28-voice US/UK Opus audio sprites → zero-drift Vue 3 + TypeScript SVG reader (`Howler.js`).  
> - **Evaluation**: Includes metrics & 5-stage ablation scripts (`eval/metrics.py`, `eval/ablation.py`). Large offline dataset/model weights are hosted separately on Google Drive.

---

基于《面向英语教材的智能图文对齐点读与主题提纯系统》方案构建的**离线静态预编译 + 动态按需流式**双轨英语教材点读系统，覆盖小学 / 初中 / 高中全 55 册（6,620 页、164,392 条点读话语、225 万+ 词级时间戳）电子英语教材。

> **源码与数据分离说明**：本 GitHub 仓库仅托管轻量源码、评测脚本与项目说明页（`docs/index.html`，可直接开启 GitHub Pages）；全套 **6.3 GB** 预编译离线数据包（55 册图文与美/英双口音 Opus 语音精灵、`englishi.db`、`kokoro-v1.0.int8.onnx` 模型及预构建 `frontend/dist`）托管于 Google Drive，拉取后放入根目录即可开箱即用。

## 核心架构与四大算法模块

| 模块 | 实现文件 | 核心能力 |
| :--- | :--- | :--- |
| **版面分析与 IoB 空间屏蔽** | `backend/pipeline/layout.py` | 集成 `PP-DocLayoutV3`（支持切换 `DocLayout-YOLO`），通过非对称盒内包含率（`IoB >= 0.65`）剔除页眉水印、页脚、页码与边栏噪声 |
| **PP-OCRv6 词行双级框提取** | `backend/pipeline/ocr.py` | `RapidOCR` ONNX 部署 `PP-OCRv6`（离线 `medium` / 实时 `small`），开启 `return_word_box=True` 并自动合并拆分的英文缩略词（`don't`、`Mrs.`、`T-shirt`） |
| **XY-Cut++ 阅读顺序与跨行聚合** | `backend/pipeline/reading_order.py`<br>`backend/pipeline/aggregation.py` | 跨栏标题预掩码 + 密度比自适应横纵切分恢复双栏阅读顺序；几何+标点双约束聚合跨行话语、自动消融跨行连字符、保留多矩形共享拓扑（Multi-Rect Shared Topology） |
| **置信度门控与否决门（Veto Gate）** | `backend/pipeline/llm_gate.py` | 清洁高置信度句（`conf >= 0.92` 且无 OOV）直接跳过大模型；支持接本地 Ollama (`qwen3:4b`) 或云端 `Qwen3.7-Flash`，通过归一化编辑距离（`NED > 0.25`）与词数门控抑制过度纠错 |
| **教学语境归一化与多角色音色** | `backend/pipeline/normalizer.py`<br>`backend/pipeline/tts_sprite.py` | 按 CJK 占比静默纯中文题干，剥离生词表音标/词性标记并慢速朗读，解析对话说话人并全书一致绑定 `Kokoro-82M` 28 款英美音色，打包为 32 kbps 单声道 Opus 语音精灵与词级时间戳 |
| **前端零偏差 SVG 矢量点读端** | `frontend/src/components/PageViewer.vue`<br>`frontend/src/App.vue` | Vue 3 + TypeScript + 同坐标系 `<svg viewBox>` 多矩形透明热区 + `Howler.js` 毫秒级精灵起播、逐词高亮、双击单字慢速跟读、英美音切换、去噪遮罩可视化与实拍新页上传 |
| **论文评测与五级消融框架** | `eval/metrics.py`<br>`eval/ablation.py` | 实现 NLR/TRR、CER/WER、gF1@IoU>=0.7、Kendall's τ、块级 BLEU-4、ARD 与 6 架构 TCO 成本模型 |

## 快速启动

### 1. 从 Google Drive 拉取离线数据包

Clone 本仓库后，从 Google Drive 共享目录下载 `data/`、`models/`（以及可选的预构建 `frontend/dist/`）并合并到仓库根目录：

- **Google Drive 数据包目录**：<https://drive.google.com/drive/folders/1y6on20mVUdbNYNuDOW-6mSkjVNYgkklu>
- 放入根目录后的必需内容：
  - `data/englishi.db` 与 `data/books/`（全 55 册 / 6,620 页预编译资源）
  - `models/kokoro/kokoro-v1.0.int8.onnx` 与 `models/kokoro/voices-v1.0.bin`

### 2. 一键启动或命令行启动

- 若已从云盘放入 `frontend/dist/`（或先执行 `cd frontend && npm install && npm run build`），可直接双击 `start.command`（macOS）或 `start.bat`（Windows）自动同步依赖并打开 `http://127.0.0.1:8000`。
- 或通过命令行启动：

```bash
# 安装 Python 依赖并启动点读服务（http://127.0.0.1:8000）
uv sync --python 3.12
uv run python -m backend.cli serve --host 127.0.0.1 --port 8000

# （可选）重新扫描自定义教材 PDF 目录到 SQLite
TEXTBOOK_ROOT=/path/to/textbooks uv run python -m backend.cli index
```

### 3. 离线批量预编译教材页（自备 PDF 时）

```bash
# 按书名关键词或 book_id 批量预编译指定页码（生成 WebP + 美/英双口音 Opus 语音精灵 + Manifest JSON）
uv run python -m backend.cli compile --book "七年级上册" --pages 10-15
```

### 4. 前端开发模式（可选）

```bash
cd frontend
npm run dev     # http://localhost:5173 (自动代理 /api 与 /static 到 8000)
npm run build   # 构建生产包至 frontend/dist，由 FastAPI 直接托管
```

### 5. 运行单元测试与论文五级消融评测

```bash
uv run pytest -v
uv run python -m backend.cli eval
```

## 环境变量配置（可选）

- `TEXTBOOK_ROOT`：电子教材 PDF 根目录（默认 `./textbooks`，可指向任意本地或云盘同步目录）
- `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`：启用置信度门控后的大模型纠错（如本地 Ollama `http://localhost:11434/v1` + `qwen3:4b`，或阿里云百炼 `qwen3.7-flash`）；未配置时保持离线零成本纯规则运行。
