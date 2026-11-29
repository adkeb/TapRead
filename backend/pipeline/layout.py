from __future__ import annotations

"""
Innovation 1 (Part A): Document Layout Analysis & Asymmetric IoB Spatial Noise Masking.

Supports PP-DocLayoutV3 (default, Apache 2.0, robust on curved/photographed pages) and
DocLayout-YOLO (DocStructBench, native `abandon` noise class). Computes asymmetric
Intersection-over-Box (IoB) to drop OCR lines embedded inside headers, footers, page
numbers, footnotes, and sidebars without losing valid body text.
"""

from dataclasses import dataclass
import os
import threading
from typing import Optional, Sequence

from PIL import Image
from rapid_layout import ModelType as LayoutModelType, RapidLayout, RapidLayoutInput

from backend.config import IOB_NOISE_THRESHOLD, NOISE_LAYOUT_LABELS
from backend.pipeline.aggregation import OCRLine
from backend.schemas import FilteredNoiseItem


@dataclass
class LayoutRegion:
    region_id: int
    box: list[int]  # [x1, y1, x2, y2]
    label: str
    score: float

    @property
    def is_noise(self) -> bool:
        return self.label.lower().strip() in NOISE_LAYOUT_LABELS


def box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def intersection_over_box(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Asymmetric IoB = Area(inner ∩ outer) / Area(inner)."""
    area_inner = box_area(inner)
    if area_inner <= 0.0:
        return 0.0
    ix1 = max(float(inner[0]), float(outer[0]))
    iy1 = max(float(inner[1]), float(outer[1]))
    ix2 = min(float(inner[2]), float(outer[2]))
    iy2 = min(float(inner[3]), float(outer[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / area_inner


class LayoutAnalyzer:
    """Thread-safe singleton-friendly wrapper around RapidLayout (PP-DocLayoutV3 / DocLayout-YOLO)."""

    def __init__(
        self,
        model_name: str = "pp_doc_layoutv3",
        conf_thresh: float = 0.35,
    ) -> None:
        self.model_name = model_name
        self.conf_thresh = conf_thresh
        self._engine: Optional[RapidLayout] = None
        self._lock = threading.Lock()

    def _get_engine(self) -> RapidLayout:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    mt = (
                        LayoutModelType.DOCLAYOUT_DOCSTRUCTBENCH
                        if "yolo" in self.model_name.lower() or "docstruct" in self.model_name.lower()
                        else LayoutModelType.PP_DOC_LAYOUTV3
                    )
                    use_cuda = os.getenv("USE_CUDA_CV", os.getenv("USE_CUDA", "0")) == "1"
                    ort_threads = int(os.getenv("ORT_THREADS", "0"))
                    engine_cfg: dict = {}
                    if use_cuda:
                        engine_cfg["use_cuda"] = True
                        cv_limit_mb = int(os.getenv("CUDA_CV_MEM_LIMIT_MB", "512"))
                        engine_cfg["cuda_ep_cfg"] = {
                            "device_id": 0,
                            "gpu_mem_limit": cv_limit_mb * 1024 * 1024,
                            "arena_extend_strategy": "kSameAsRequested",
                            "cudnn_conv_algo_search": "HEURISTIC",
                            "cudnn_conv_use_max_workspace": "0",
                        }
                    if ort_threads > 0:
                        engine_cfg["intra_op_num_threads"] = ort_threads
                        engine_cfg["inter_op_num_threads"] = 1
                    self._engine = RapidLayout(
                        RapidLayoutInput(
                            model_type=mt,
                            conf_thresh=self.conf_thresh,
                            engine_cfg=engine_cfg,
                        )
                    )
        return self._engine

    def detect(self, image: Image.Image) -> list[LayoutRegion]:
        engine = self._get_engine()
        with self._lock:
            res = engine(image)
        if not res or res.boxes is None or res.class_names is None:
            return []

        regions: list[LayoutRegion] = []
        for idx, (box, label, score) in enumerate(zip(res.boxes, res.class_names, res.scores)):
            x1, y1, x2, y2 = [int(round(float(v))) for v in box]
            regions.append(
                LayoutRegion(
                    region_id=idx,
                    box=[x1, y1, x2, y2],
                    label=str(label),
                    score=float(score),
                )
            )
        return regions


def filter_ocr_lines_by_layout(
    lines: Sequence[OCRLine],
    regions: Sequence[LayoutRegion],
    image_size: tuple[int, int],
    iob_threshold: float = IOB_NOISE_THRESHOLD,
) -> tuple[list[OCRLine], list[FilteredNoiseItem]]:
    """
    Remove OCR lines overlapping noise layout regions (IoB >= threshold) or top/bottom
    margin page-number bands, and assign each kept OCR line to its best content region.
    """
    noise_regions = [r for r in regions if r.is_noise]
    content_regions = [r for r in regions if not r.is_noise and r.label.lower() != "image"]
    img_w, img_h = image_size

    kept: list[OCRLine] = []
    region_noise_map: dict[int, FilteredNoiseItem] = {
        r.region_id: FilteredNoiseItem(box=r.box, label=r.label, reason="layout_noise_region")
        for r in noise_regions
    }
    extra_filtered: list[FilteredNoiseItem] = []

    for line in lines:
        dropped_by: Optional[LayoutRegion] = None
        for nr in noise_regions:
            if intersection_over_box(line.box, nr.box) >= iob_threshold:
                dropped_by = nr
                break

        # Guard for standalone top/bottom edge page numbers missed by generic weights
        if dropped_by is None:
            lx1, ly1, lx2, ly2 = line.box
            cy = 0.5 * (ly1 + ly2)
            stripped = line.text.strip()
            if (cy < img_h * 0.045 or cy > img_h * 0.945) and (
                stripped.isdigit() or len(stripped) <= 3 and any(c.isdigit() for c in stripped)
            ):
                extra_filtered.append(
                    FilteredNoiseItem(
                        box=line.box,
                        label="number",
                        reason="edge_page_number",
                        text=stripped,
                    )
                )
                continue

        if dropped_by is not None:
            item = region_noise_map[dropped_by.region_id]
            stripped = line.text.strip()
            if stripped:
                item.text = f"{item.text} {stripped}".strip() if item.text else stripped
            continue

        # Attach to best-matching content layout region for reading-order & bubble grouping
        best_region: Optional[LayoutRegion] = None
        best_iob = 0.0
        for cr in content_regions:
            iob = intersection_over_box(line.box, cr.box)
            if iob > best_iob:
                best_iob = iob
                best_region = cr

        if best_region is not None and best_iob >= 0.45:
            line.region_id = best_region.region_id
            line.region_label = best_region.label
        kept.append(line)

    filtered = [*region_noise_map.values(), *extra_filtered]
    return kept, filtered


_DEFAULT_LAYOUT: Optional[LayoutAnalyzer] = None


def get_layout_analyzer() -> LayoutAnalyzer:
    global _DEFAULT_LAYOUT
    if _DEFAULT_LAYOUT is None:
        _DEFAULT_LAYOUT = LayoutAnalyzer()
    return _DEFAULT_LAYOUT
