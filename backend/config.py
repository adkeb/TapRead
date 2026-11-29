from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TEXTBOOK_ROOT = PROJECT_ROOT / "textbooks"

TEXTBOOK_ROOT = Path(os.getenv("TEXTBOOK_ROOT", str(DEFAULT_TEXTBOOK_ROOT)))
DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))
BOOKS_DATA_DIR = DATA_DIR / "books"
DYNAMIC_DATA_DIR = DATA_DIR / "dynamic"
TTS_CACHE_DIR = DATA_DIR / "tts_cache"
DB_PATH = DATA_DIR / "englishi.db"
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))
KOKORO_MODEL_PATH = Path(
    os.getenv("KOKORO_MODEL_PATH", str(MODELS_DIR / "kokoro" / "kokoro-v1.0.int8.onnx"))
)
KOKORO_VOICES_PATH = Path(
    os.getenv("KOKORO_VOICES_PATH", str(MODELS_DIR / "kokoro" / "voices-v1.0.bin"))
)

# Rendering & CV parameters (Section 4.3 & 4.4)
RENDER_DPI = int(os.getenv("RENDER_DPI", "200"))
WEBP_QUALITY = int(os.getenv("WEBP_QUALITY", "85"))
OCR_LIMIT_SIDE_LEN = int(os.getenv("OCR_LIMIT_SIDE_LEN", "2048"))
OCR_UNCLIP_RATIO = float(os.getenv("OCR_UNCLIP_RATIO", "1.7"))

# Innovation 1: Layout spatial noise masking (IoB >= 0.65)
IOB_NOISE_THRESHOLD = float(os.getenv("IOB_NOISE_THRESHOLD", "0.65"))
NOISE_LAYOUT_LABELS = frozenset(
    {
        "header",
        "footer",
        "number",
        "page_number",
        "footnote",
        "aside_text",
        "abandon",
        "header_image",
        "footer_image",
        "seal",
        "reference",
    }
)

# Innovation 3: Confidence-gated LLM + Veto Gate
LLM_CONF_THRESHOLD = float(os.getenv("LLM_CONF_THRESHOLD", "0.92"))
LLM_NED_VETO_THRESHOLD = float(os.getenv("LLM_NED_VETO_THRESHOLD", "0.25"))
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b")

# Innovation 4 & Audio Sprite settings (Section 4.2)
SPRITE_GAP_MS = 150
DEFAULT_SPEECH_SPEED = 0.92
VOCAB_SPEECH_SPEED = 0.82
OPUS_BITRATE = 32000


def ensure_dirs() -> None:
    for d in (DATA_DIR, BOOKS_DATA_DIR, DYNAMIC_DATA_DIR, TTS_CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
