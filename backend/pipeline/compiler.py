from __future__ import annotations

"""
End-to-End Dual-Track Textbook Compiler:
1. Static Pre-Compilation Track: PDF page -> WebP + PP-DocLayoutV3 IoB masking +
   PP-OCRv6 word boxes + XY-Cut++ reading order + Cross-line Multi-Rect aggregation +
   Confidence/Veto-gated LLM post-correction + Pedagogical text normalization +
   Kokoro-82M US/UK Audio Sprites -> Page Manifest JSON.
2. Dynamic Live-Upload Track: Uploaded textbook image/photo -> fast PP-OCRv6_small +
   full layout/XY-Cut++/aggregation/normalization pipeline (~0.8-1.5s), leaving TTS
   to stream & cache on first click via SHA-256 text hash.
"""

import hashlib
import json
from pathlib import Path
import time
from typing import Optional, Sequence

from PIL import Image, ImageOps

from backend.config import BOOKS_DATA_DIR, DYNAMIC_DATA_DIR, RENDER_DPI, ensure_dirs
from backend.pipeline.aggregation import OCRLine, aggregate_lines_to_utterances
from backend.pipeline.layout import LayoutRegion, filter_ocr_lines_by_layout, get_layout_analyzer
from backend.pipeline.llm_gate import ConfidenceGatedCorrector
from backend.pipeline.normalizer import SpeakerVoiceRouter, normalize_for_pedagogy
from backend.pipeline.ocr import get_ocr_engine
from backend.pipeline.pdf_render import render_pdf_page, save_webp
from backend.pipeline.reading_order import sort_by_xy_cut_plus_plus
from backend.pipeline.tts_sprite import get_tts_engine
from backend.schemas import FilteredNoiseItem, PageManifest, Utterance, WordItem


def _order_lines_with_layout(
    lines: list[OCRLine],
    regions: list[LayoutRegion],
) -> list[OCRLine]:
    """
    Two-level XY-Cut++ reading order:
    First sort layout regions globally via XY-Cut++, then sort OCR lines inside each
    region (and unassigned lines) via XY-Cut++ so multi-column & dialogue bubbles stay coherent.
    """
    if len(lines) <= 1:
        return lines

    by_region: dict[Optional[int], list[OCRLine]] = {}
    for ln in lines:
        by_region.setdefault(ln.region_id, []).append(ln)

    region_lookup = {r.region_id: r for r in regions}
    blocks: list[tuple[list[int], str, list[OCRLine]]] = []

    for rid, group in by_region.items():
        if rid is not None and rid in region_lookup:
            reg = region_lookup[rid]
            sorted_group = sort_by_xy_cut_plus_plus(group, get_box=lambda x: x.box)
            blocks.append((reg.box, reg.label, sorted_group))
        else:
            # Keep unassigned lines individually so XY-Cut++ positions each accurately
            for ln in group:
                blocks.append((ln.box, ln.region_label, [ln]))

    ordered_blocks = sort_by_xy_cut_plus_plus(
        blocks,
        get_box=lambda b: b[0],
        get_label=lambda b: b[1],
    )
    out: list[OCRLine] = []
    for _, _, grp in ordered_blocks:
        out.extend(grp)
    return out


def analyze_page_image(
    image: Image.Image,
    page_id: str,
    image_url: str,
    *,
    book_id: Optional[str] = None,
    page_num: Optional[int] = None,
    fast_ocr: bool = False,
    use_cls: bool = True,
    voice_router: Optional[SpeakerVoiceRouter] = None,
    corrector: Optional[ConfidenceGatedCorrector] = None,
) -> PageManifest:
    """Run CV layout masking + OCR + XY-Cut++ + aggregation + gated LLM + pedagogical norm."""
    t_total = time.perf_counter()
    img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = img.size

    # 1. Layout analysis (PP-DocLayoutV3)
    t0 = time.perf_counter()
    regions = get_layout_analyzer().detect(img)
    t_layout = time.perf_counter() - t0

    # 2. Word & line OCR (PP-OCRv6)
    t1 = time.perf_counter()
    raw_lines = get_ocr_engine(fast_mode=fast_ocr, use_cls=use_cls).extract_lines(img)
    t_ocr = time.perf_counter() - t1

    # 3. Spatial IoB noise masking (Innovation 1a)
    kept_lines, filtered_noise = filter_ocr_lines_by_layout(raw_lines, regions, (w, h))

    # 4. XY-Cut++ reading order recovery (Innovation 1b)
    ordered_lines = _order_lines_with_layout(kept_lines, regions)

    # 5. Cross-line semantic utterance aggregation with Multi-Rect Shared Topology (Innovation 2)
    agg_utterances = aggregate_lines_to_utterances(ordered_lines)

    # 6. Confidence-gated LLM + Veto Gate (Innovation 3) & Pedagogical Normalization (Innovation 4)
    gate = corrector or ConfidenceGatedCorrector()
    router = voice_router or SpeakerVoiceRouter()

    utterances: list[Utterance] = []
    llm_triggered = 0
    llm_rewritten = 0
    llm_vetoed = 0

    for agg in agg_utterances:
        gate_res = gate.correct(agg.text, agg.confidence)
        if gate_res.triggered:
            llm_triggered += 1
        if gate_res.rewritten:
            llm_rewritten += 1
        if gate_res.vetoed:
            llm_vetoed += 1

        norm = normalize_for_pedagogy(gate_res.final, voice_router=router)
        if norm.skip:
            # Record filtered Chinese instructions/non-speakables for thesis visualization
            xs = [r[0] for r in agg.rects] + [r[2] for r in agg.rects]
            ys = [r[1] for r in agg.rects] + [r[3] for r in agg.rects]
            filtered_noise.append(
                FilteredNoiseItem(
                    box=[min(xs), min(ys), max(xs), max(ys)],
                    label=norm.reason,
                    reason="pedagogical_filter",
                    text=norm.display_text,
                )
            )
            continue

        order_idx = len(utterances)
        utterances.append(
            Utterance(
                id=f"u_{order_idx + 1:02d}",
                order=order_idx,
                rects=agg.rects,
                display_text=norm.display_text,
                tts_text=norm.tts_text,
                speaker=norm.speaker,
                voice=norm.voice_us,
                voice_uk=norm.voice_uk,
                is_vocab=norm.is_vocab,
                confidence=agg.confidence,
                corrected=gate_res.rewritten,
                words=[WordItem(w=wd.w, box=wd.box) for wd in agg.words],
            )
        )

    return PageManifest(
        page_id=page_id,
        book_id=book_id,
        page_num=page_num,
        image_url=image_url,
        image_size=[w, h],
        utterances=utterances,
        filtered_noise=filtered_noise,
        pipeline_stats={
            "layout_regions": len(regions),
            "ocr_raw_lines": len(raw_lines),
            "ocr_kept_lines": len(kept_lines),
            "utterances": len(utterances),
            "filtered_noise_items": len(filtered_noise),
            "llm_triggered": llm_triggered,
            "llm_rewritten": llm_rewritten,
            "llm_vetoed": llm_vetoed,
            "layout_ms": round(t_layout * 1000, 1),
            "ocr_ms": round(t_ocr * 1000, 1),
            "analysis_total_ms": round((time.perf_counter() - t_total) * 1000, 1),
            "fast_ocr": fast_ocr,
        },
    )


def compile_static_pdf_page(
    pdf_path: str | Path,
    book_id: str,
    page_num: int,
    *,
    accents: Sequence[str] = ("us", "uk"),
    dpi: int = RENDER_DPI,
    force: bool = False,
    fast_ocr: bool = True,
    voice_router: Optional[SpeakerVoiceRouter] = None,
    pdf_doc=None,
) -> PageManifest:
    """
    Compile one textbook PDF page into a static point-and-read bundle:
    data/books/<book_id>/p<NNN>.webp, p<NNN>_us.opus, p<NNN>_uk.opus, p<NNN>.json
    """
    ensure_dirs()
    page_stem = f"p{page_num:03d}"
    book_dir = BOOKS_DATA_DIR / book_id
    book_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = book_dir / f"{page_stem}.json"

    if manifest_path.exists() and not force:
        return PageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    if pdf_doc is not None:
        page = pdf_doc[page_num - 1]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    else:
        img = render_pdf_page(pdf_path, page_num, dpi=dpi)
    webp_path = save_webp(img, book_dir / f"{page_stem}.webp")

    manifest = analyze_page_image(
        img,
        page_id=f"{book_id}_{page_stem}",
        image_url=f"/static/books/{book_id}/{webp_path.name}",
        book_id=book_id,
        page_num=page_num,
        fast_ocr=fast_ocr,
        use_cls=False,
        voice_router=voice_router,
    )

    # Synthesize Audio Sprites (US + UK) & align word-level timestamps
    t_tts = time.perf_counter()
    sprite_paths = get_tts_engine().build_page_audio_sprites(
        manifest.utterances,
        out_dir=book_dir,
        page_stem=page_stem,
        accents=accents,
    )
    tts_ms = round((time.perf_counter() - t_tts) * 1000, 1)

    for accent, spath in sprite_paths.items():
        url = f"/static/books/{book_id}/{spath.name}"
        manifest.audio_sprite_urls[accent] = url
        if accent == "us":
            manifest.audio_sprite_url = url
    if not manifest.audio_sprite_url and manifest.audio_sprite_urls:
        manifest.audio_sprite_url = next(iter(manifest.audio_sprite_urls.values()))

    manifest.pipeline_stats["tts_sprite_ms"] = tts_ms
    manifest.pipeline_stats["compile_total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    manifest.pipeline_stats["webp_kb"] = round(webp_path.stat().st_size / 1024, 1)
    manifest.pipeline_stats["opus_kb"] = {
        acc: round(p.stat().st_size / 1024, 1) for acc, p in sprite_paths.items()
    }

    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def parse_dynamic_image_bytes(image_bytes: bytes) -> PageManifest:
    """
    Dynamic streaming track (Section 1.2): parse an uploaded photo/scan on-the-fly
    using fast PP-OCRv6_small without pre-generating all audio; clicks stream & cache on demand.
    """
    ensure_dirs()
    digest = hashlib.sha256(image_bytes).hexdigest()[:16]
    page_id = f"dyn_{digest}"
    manifest_path = DYNAMIC_DATA_DIR / f"{page_id}.json"
    if manifest_path.exists():
        return PageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    from io import BytesIO

    img = Image.open(BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    # Cap giant phone photos at 2200px long edge for snappy real-time inference
    max_edge = max(img.size)
    if max_edge > 2200:
        scale = 2200 / max_edge
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)

    webp_path = save_webp(img, DYNAMIC_DATA_DIR / f"{page_id}.webp")
    manifest = analyze_page_image(
        img,
        page_id=page_id,
        image_url=f"/static/dynamic/{webp_path.name}",
        fast_ocr=True,
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
