from __future__ import annotations

"""
FastAPI Dual-Track Point-and-Read Server:
- Static pre-compiled textbook manifests, WebP page images, and 32 kbps Opus Audio Sprites
- SQLite 56-textbook catalog + fast uncompiled page preview + on-demand page compiler
- Dynamic uploaded photo parser (`PP-DocLayoutV3` + `PP-OCRv6_small`) + SHA-256 cached Kokoro TTS
- Serves built Vue 3 SPA from `frontend/dist` when present
"""

from io import BytesIO
import mimetypes
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.catalog import TextbookCatalog
from backend.config import (
    BOOKS_DATA_DIR,
    DATA_DIR,
    DEFAULT_SPEECH_SPEED,
    KOKORO_MODEL_PATH,
    PROJECT_ROOT,
    TEXTBOOK_ROOT,
    ensure_dirs,
)
from backend.pipeline.batch_runner import read_compile_progress
from backend.pipeline.compiler import compile_static_pdf_page, parse_dynamic_image_bytes
from backend.pipeline.pdf_render import render_pdf_page
from backend.pipeline.tts_sprite import get_tts_engine
from backend.schemas import BookSummary, PageManifest
from eval.metrics import compute_tco_comparison

# Ensure browsers and Howler.js recognize .opus as Ogg Opus
mimetypes.add_type("audio/ogg", ".opus")
mimetypes.add_type("image/webp", ".webp")

ensure_dirs()
catalog = TextbookCatalog()

app = FastAPI(
    title="英语教材智能点读系统 API",
    version="0.1.0",
    description="Dual-track offline static Audio Sprite + dynamic streaming English textbook point-and-read backend",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(DATA_DIR)), name="static")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "textbook_root_exists": TEXTBOOK_ROOT.exists(),
        "kokoro_ready": KOKORO_MODEL_PATH.exists(),
        "data_dir": str(DATA_DIR),
    }


@app.get("/api/compile/status")
def compile_status() -> dict:
    return read_compile_progress()


@app.get("/api/books", response_model=list[BookSummary])
def list_books(
    stage: Optional[str] = Query(default=None),
    edition: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
) -> list[BookSummary]:
    return catalog.list_books(stage=stage, edition=edition, q=q)


@app.post("/api/books/reindex", response_model=list[BookSummary])
def reindex_books() -> list[BookSummary]:
    return catalog.reindex()


@app.get("/api/books/{book_id}", response_model=BookSummary)
def get_book(book_id: str) -> BookSummary:
    res = catalog.get_book(book_id)
    if not res:
        raise HTTPException(status_code=404, detail="Textbook not found")
    return res[0]


@app.get("/api/books/{book_id}/pages/{page_num}", response_model=PageManifest)
def get_book_page(
    book_id: str,
    page_num: int,
    compile: bool = Query(default=False, description="Compile on demand if not yet pre-compiled"),
) -> PageManifest:
    res = catalog.get_book(book_id)
    if not res:
        raise HTTPException(status_code=404, detail="Textbook not found")
    summary, pdf_path = res
    if page_num < 1 or page_num > summary.page_count:
        raise HTTPException(status_code=400, detail=f"page_num must be in 1..{summary.page_count}")

    manifest_path = BOOKS_DATA_DIR / book_id / f"p{page_num:03d}.json"
    if manifest_path.exists():
        return PageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    if not compile:
        raise HTTPException(status_code=404, detail="Page not yet compiled")

    manifest = compile_static_pdf_page(pdf_path, book_id, page_num)
    catalog.mark_page_compiled(book_id, page_num, len(manifest.utterances))
    return manifest


@app.post("/api/books/{book_id}/pages/{page_num}/compile", response_model=PageManifest)
def compile_book_page(
    book_id: str,
    page_num: int,
    force: bool = Query(default=False),
) -> PageManifest:
    res = catalog.get_book(book_id)
    if not res:
        raise HTTPException(status_code=404, detail="Textbook not found")
    summary, pdf_path = res
    if page_num < 1 or page_num > summary.page_count:
        raise HTTPException(status_code=400, detail=f"page_num must be in 1..{summary.page_count}")

    manifest = compile_static_pdf_page(pdf_path, book_id, page_num, force=force)
    catalog.mark_page_compiled(book_id, page_num, len(manifest.utterances))
    return manifest


@app.get("/api/books/{book_id}/pages/{page_num}/preview")
def preview_uncompiled_page(book_id: str, page_num: int) -> Response:
    """Fast lightweight WebP preview of any page in the 56-book library before compiling."""
    res = catalog.get_book(book_id)
    if not res:
        raise HTTPException(status_code=404, detail="Textbook not found")
    summary, pdf_path = res
    if page_num < 1 or page_num > summary.page_count:
        raise HTTPException(status_code=400, detail=f"page_num must be in 1..{summary.page_count}")

    img = render_pdf_page(pdf_path, page_num, dpi=110)
    buf = BytesIO()
    img.save(buf, format="WEBP", quality=78)
    return Response(
        content=buf.getvalue(),
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.post("/api/dynamic/parse", response_model=PageManifest)
async def dynamic_parse_image(file: UploadFile = File(...)) -> PageManifest:
    """Dynamic track: parse an uploaded textbook photo/scan and return interactive hotspots."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit")
    try:
        return parse_dynamic_image_bytes(data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse image: {exc}") from exc


@app.get("/api/tts/speak")
def speak_text(
    text: str = Query(..., min_length=1, max_length=600),
    voice: str = Query(default="af_heart"),
    accent: str = Query(default="us", pattern="^(us|uk)$"),
    speed: float = Query(default=DEFAULT_SPEECH_SPEED, ge=0.5, le=1.6),
) -> FileResponse:
    """On-demand Kokoro-82M TTS with SHA-256 disk caching (for dynamic pages & double-click words)."""
    opus_path = get_tts_engine().synthesize_cached_opus(
        text=text,
        voice=voice,
        accent=accent,
        speed=speed,
    )
    return FileResponse(
        path=str(opus_path),
        media_type="audio/ogg",
        headers={"Cache-Control": "public, max-age=31536000"},
    )


@app.get("/api/eval/tco")
def get_tco_benchmark() -> list[dict]:
    return compute_tco_comparison()


# Serve built Vue 3 frontend if present
_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
