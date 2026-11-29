from __future__ import annotations

from pathlib import Path
from PIL import Image
import pymupdf

from backend.config import RENDER_DPI, WEBP_QUALITY


def render_pdf_page(
    pdf_path: str | Path,
    page_num: int,
    dpi: int = RENDER_DPI,
) -> Image.Image:
    """Render a 1-based PDF page number to an RGB PIL Image."""
    with pymupdf.open(str(pdf_path)) as doc:
        if page_num < 1 or page_num > len(doc):
            raise ValueError(f"Page {page_num} out of range 1..{len(doc)} for {pdf_path}")
        page = doc[page_num - 1]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def get_pdf_page_count(pdf_path: str | Path) -> int:
    with pymupdf.open(str(pdf_path)) as doc:
        return len(doc)


def save_webp(image: Image.Image, out_path: str | Path, quality: int = WEBP_QUALITY) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(str(path), format="WEBP", quality=quality, method=4)
    return path
