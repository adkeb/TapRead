from __future__ import annotations

"""
PP-OCRv6 Word & Line Grounding Engine (via RapidOCR ONNX).

- Uses PP-OCRv6_medium for high-accuracy offline static compilation and PP-OCRv6_small
  for low-latency live uploaded photo parsing.
- Applies Section 4.4 pitfall mitigations:
  1. `limit_side_len=2048` and `unclip_ratio=1.7` to prevent large titles or tight lines
     from clipping first/last characters.
  2. Post-processes `return_word_box=True` outputs to merge split English contractions
     (`don` + `'` + `t` -> `don't`), titles (`Mrs` + `.` -> `Mrs.`), and hyphenated words
     (`T` + `-` + `shirt` -> `T-shirt`) so double-click word lookup always captures full words.
  3. Safely guards against empty/blank pages.
"""

import os
import re
import threading
from typing import Optional, Sequence

import numpy as np
from PIL import Image
from rapidocr import LangRec, ModelType as OCRModelType, OCRVersion, RapidOCR

from backend.config import OCR_LIMIT_SIDE_LEN, OCR_UNCLIP_RATIO
from backend.pipeline.aggregation import OCRLine, OCRWord


def poly_to_rect(poly: Sequence[Sequence[float]]) -> list[int]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]


def _union_rect(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def merge_split_english_word_boxes(words: Sequence[OCRWord]) -> list[OCRWord]:
    """
    Fix PaddleOCR/RapidOCR `return_word_box=True` splitting contractions & hyphenated tokens
    (Section 4.4: e.g. ['don', "'", 't'] -> ["don't"], ['T', '-', 'shirt'] -> ['T-shirt']).
    """
    if len(words) <= 1:
        return list(words)

    merged: list[OCRWord] = []
    i = 0
    while i < len(words):
        curr = OCRWord(w=words[i].w, box=list(words[i].box))
        while i + 1 < len(words):
            nxt = words[i + 1]
            curr_h = max(1, curr.box[3] - curr.box[1])
            gap = nxt.box[0] - curr.box[2]
            same_row = abs(curr.box[1] - nxt.box[1]) <= curr_h * 0.6
            close_enough = gap <= curr_h * 0.35

            if not (same_row and close_enough):
                break

            cw = curr.w
            nw = nxt.w

            # Case 1: apostrophe or hyphen connector attached right after alphanumeric token
            if nw in {"'", "’", "-"} and re.search(r"[A-Za-z0-9]$", cw):
                curr = OCRWord(w=cw + nw, box=_union_rect(curr.box, nxt.box))
                i += 1
                # Also attach the immediately following suffix (e.g. 't', 's', 're', 'shirt')
                if i + 1 < len(words):
                    after = words[i + 1]
                    gap2 = after.box[0] - curr.box[2]
                    if (
                        gap2 <= curr_h * 0.35
                        and re.match(r"^[A-Za-z]+$", after.w)
                    ):
                        curr = OCRWord(w=curr.w + after.w, box=_union_rect(curr.box, after.box))
                        i += 1
                continue

            # Case 2: next token starts with apostrophe or hyphen (e.g. "'t", "'s", "'re", "-shirt")
            if re.match(r"^['’-][A-Za-z]+$", nw) and re.search(r"[A-Za-z]$", cw):
                curr = OCRWord(w=cw + nw, box=_union_rect(curr.box, nxt.box))
                i += 1
                continue

            # Case 3: trailing abbreviation period on Mr./Mrs./Ms./Dr.
            if nw == "." and cw in {"Mr", "Mrs", "Ms", "Dr", "St", "No", "Prof"}:
                curr = OCRWord(w=cw + ".", box=_union_rect(curr.box, nxt.box))
                i += 1
                continue

            break

        merged.append(curr)
        i += 1

    return merged


def _fallback_word_boxes(line_text: str, line_box: list[int]) -> list[OCRWord]:
    """Proportional word box fallback if an OCR line yields no word_results."""
    tokens = line_text.split()
    if not tokens:
        return []
    x1, y1, x2, y2 = line_box
    total_w = max(1, x2 - x1)
    total_chars = sum(len(t) for t in tokens) + max(0, len(tokens) - 1)
    if total_chars <= 0:
        return []
    cursor = float(x1)
    out: list[OCRWord] = []
    for tok in tokens:
        span = total_w * (len(tok) / total_chars)
        out.append(OCRWord(w=tok, box=[int(round(cursor)), y1, int(round(cursor + span)), y2]))
        cursor += span + (total_w / total_chars)
    return out


class TextbookOCR:
    """Thread-safe wrapper around RapidOCR PP-OCRv6 with word-level box grounding."""

    def __init__(self, fast_mode: bool = False, use_cls: bool = True) -> None:
        self.fast_mode = fast_mode
        self.use_cls = use_cls
        self._engine: Optional[RapidOCR] = None
        self._lock = threading.Lock()

    def _get_engine(self) -> RapidOCR:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    mtype = OCRModelType.SMALL if self.fast_mode else OCRModelType.MEDIUM
                    params = {
                        "Global.return_word_box": True,
                        "Global.use_cls": self.use_cls,
                        "Global.text_score": 0.45,
                        "Det.ocr_version": OCRVersion.PPOCRV6,
                        "Det.model_type": mtype,
                        "Det.limit_type": "max",
                        "Det.limit_side_len": OCR_LIMIT_SIDE_LEN,
                        "Det.unclip_ratio": OCR_UNCLIP_RATIO,
                        "Rec.ocr_version": OCRVersion.PPOCRV6,
                        "Rec.model_type": mtype,
                        "Rec.lang_type": LangRec.CH,
                    }
                    if os.getenv("USE_CUDA_CV", os.getenv("USE_CUDA", "0")) == "1":
                        cv_limit_mb = int(os.getenv("CUDA_CV_MEM_LIMIT_MB", "512"))
                        params["EngineConfig.onnxruntime.use_cuda"] = True
                        params["EngineConfig.onnxruntime.cuda_ep_cfg.gpu_mem_limit"] = (
                            cv_limit_mb * 1024 * 1024
                        )
                        params["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] = "HEURISTIC"
                    ort_threads = int(os.getenv("ORT_THREADS", "0"))
                    if ort_threads > 0:
                        params["EngineConfig.onnxruntime.intra_op_num_threads"] = ort_threads
                        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
                    self._engine = RapidOCR(params=params)
        return self._engine

    def extract_lines(self, image: Image.Image) -> list[OCRLine]:
        arr = np.asarray(image.convert("RGB"))
        # Guard against uniform blank pages (Section 4.4 / PaddleOCR issue #16315)
        if arr.size == 0 or float(arr.std()) < 1.5:
            return []

        engine = self._get_engine()
        with self._lock:
            res = engine(image, return_word_box=True)

        if not res or not res.txts or res.boxes is None:
            return []

        lines: list[OCRLine] = []
        word_groups = res.word_results if res.word_results else [None] * len(res.txts)

        for idx, (txt, poly, score) in enumerate(zip(res.txts, res.boxes, res.scores)):
            clean_txt = str(txt).strip()
            if not clean_txt:
                continue
            rect = poly_to_rect(poly)
            raw_words: list[OCRWord] = []
            wg = word_groups[idx] if idx < len(word_groups) else None
            if wg:
                for item in wg:
                    if len(item) >= 3 and str(item[0]).strip():
                        raw_words.append(OCRWord(w=str(item[0]).strip(), box=poly_to_rect(item[2])))
            if raw_words:
                words = merge_split_english_word_boxes(raw_words)
            else:
                words = _fallback_word_boxes(clean_txt, rect)

            lines.append(
                OCRLine(
                    text=clean_txt,
                    box=rect,
                    score=float(score),
                    words=words,
                )
            )
        return lines


_OCR_INSTANCES: dict[tuple[bool, bool], TextbookOCR] = {}


def get_ocr_engine(fast_mode: bool = False, use_cls: bool = True) -> TextbookOCR:
    key = (fast_mode, use_cls)
    if key not in _OCR_INSTANCES:
        _OCR_INSTANCES[key] = TextbookOCR(fast_mode=fast_mode, use_cls=use_cls)
    return _OCR_INSTANCES[key]
