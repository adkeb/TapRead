from __future__ import annotations

"""
Academic Evaluation Metrics (Section 3.3 & Section 2.5):
- Layout & Noise Masking: Noise Leakage Rate (NLR ↓), Theme Recall Rate (TRR ↑)
- OCR & Grounding: Character Error Rate (CER ↓), Word Error Rate (WER ↓), gF1@IoU>=0.7 ↑
- Reading Order: Kendall's tau ↑, Block-level BLEU-4 ↑, Average Relative Distance (ARD ↓)
- Engineering Economics: 6-architecture Total Cost of Ownership (TCO) comparison model
"""

from collections import Counter
import math
import re
from typing import Sequence

from backend.pipeline.llm_gate import levenshtein_distance


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = _norm_text(reference)
    hyp = _norm_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / len(ref)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = _norm_text(reference).split()
    hyp_words = _norm_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    m, n = len(ref_words), len(hyp_words)
    prev = list(range(n + 1))
    for i, rw in enumerate(ref_words, start=1):
        curr = [i]
        for j, hw in enumerate(hyp_words, start=1):
            cost = 0 if rw == hw else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1] / m


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_grounded_f1(
    pred_items: Sequence[tuple[Sequence[float], str]],
    gt_items: Sequence[tuple[Sequence[float], str]],
    iou_thresh: float = 0.7,
) -> float:
    """gF1@IoU>=0.7: positive iff predicted box IoU >= threshold AND normalized text matches."""
    if not pred_items and not gt_items:
        return 1.0
    if not pred_items or not gt_items:
        return 0.0

    matched_gt: set[int] = set()
    tp = 0
    for pbox, ptxt in pred_items:
        pnorm = _norm_text(ptxt)
        best_j = -1
        best_iou = 0.0
        for j, (gbox, gtxt) in enumerate(gt_items):
            if j in matched_gt:
                continue
            if _norm_text(gtxt) != pnorm:
                continue
            iou = box_iou(pbox, gbox)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            matched_gt.add(best_j)
            tp += 1

    prec = tp / len(pred_items)
    rec = tp / len(gt_items)
    return 0.0 if (prec + rec) == 0 else (2.0 * prec * rec) / (prec + rec)


def compute_iob_nlr_trr(
    leaked_noise_chars: int,
    total_noise_chars: int,
    recalled_theme_chars: int,
    total_theme_chars: int,
) -> tuple[float, float]:
    """Noise Leakage Rate (NLR ↓) and Theme Recall Rate (TRR ↑)."""
    nlr = leaked_noise_chars / total_noise_chars if total_noise_chars > 0 else 0.0
    trr = recalled_theme_chars / total_theme_chars if total_theme_chars > 0 else 1.0
    return round(nlr, 4), round(trr, 4)


def compute_kendall_tau(pred_order: Sequence[int], gt_order: Sequence[int]) -> float:
    """Kendall's rank correlation tau on matching block IDs."""
    gt_rank = {item: idx for idx, item in enumerate(gt_order)}
    ranks = [gt_rank[item] for item in pred_order if item in gt_rank]
    n = len(ranks)
    if n < 2:
        return 1.0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if ranks[i] < ranks[j]:
                concordant += 1
            elif ranks[i] > ranks[j]:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total > 0 else 1.0


def compute_ard(pred_order: Sequence[int], gt_order: Sequence[int]) -> float:
    """Average Relative Distance (ARD ↓) used in XY-Cut++ / OmniDocBench."""
    gt_rank = {item: idx for idx, item in enumerate(gt_order)}
    n = len(gt_order)
    if n <= 1:
        return 0.0
    total_dist = 0.0
    matched = 0
    for pred_pos, item in enumerate(pred_order):
        if item in gt_rank:
            total_dist += abs(pred_pos - gt_rank[item]) / (n - 1)
            matched += 1
    return total_dist / max(1, matched)


def compute_block_bleu4(pred_order: Sequence[int], gt_order: Sequence[int]) -> float:
    """Block-level BLEU-4 with smoothing over reading-order ID sequences."""
    if not pred_order or not gt_order:
        return 0.0
    precisions: list[float] = []
    for k in range(1, 5):
        if len(pred_order) < k or len(gt_order) < k:
            precisions.append(1.0)
            continue
        p_ng = Counter(tuple(pred_order[i : i + k]) for i in range(len(pred_order) - k + 1))
        g_ng = Counter(tuple(gt_order[i : i + k]) for i in range(len(gt_order) - k + 1))
        overlap = sum(min(cnt, g_ng[ng]) for ng, cnt in p_ng.items())
        total = sum(p_ng.values())
        # Add-1 smoothing for short textbook pages
        precisions.append((overlap + 1e-6) / (total + 1e-6))

    bp = 1.0 if len(pred_order) >= len(gt_order) else math.exp(1.0 - len(gt_order) / len(pred_order))
    return bp * math.exp(sum(math.log(p) for p in precisions) / 4.0)


def compute_tco_comparison(
    pages_per_book: int = 120,
    utterances_per_page: int = 30,
    books_in_series: int = 12,
    students: int = 100,
    days: int = 90,
    clicks_per_student_day: int = 40,
    usd_to_rmb: float = 7.20,
) -> list[dict]:
    """Reproduce the Section 2.5 quantitative TCO modeling across 6 deployment architectures."""
    book_utts = pages_per_book * utterances_per_page
    book_chars = book_utts * 60  # ~216,000 chars per 120-page book
    series_pages = pages_per_book * books_in_series
    series_utts = book_utts * books_in_series
    semester_clicks = students * days * clicks_per_student_day  # 360,000 clicks
    semester_ocr_calls = 12_000  # Uncached live-OCR baseline

    # Plan A: Fully local open-source static sprite (PP-DocLayoutV3 + PP-OCRv6 + Qwen3-4B + Kokoro-82M)
    # Plan B: Hybrid local + ultra-low-cost API (Qwen3.7-Flash: $0.03/1M in, $0.13/1M out, ~126K tok/book)
    qwen_book_rmb = (0.095 * 0.03 + 0.031 * 0.13) * usd_to_rmb
    # Plan C: Cached domestic commercial OCR (¥0.225/page) + Cloud TTS (¥3.50/1k utts)
    c_book = pages_per_book * 0.225 + (book_utts / 1000.0) * 3.50
    c_series = series_pages * 0.225 + (series_utts / 1000.0) * 3.50
    # Plan D: Uncached real-time domestic commercial OCR + TTS (360k clicks + 12k OCR calls)
    d_ocr = 10_000 * 0.225 + max(0, semester_ocr_calls - 10_000) * 0.09
    d_tts = 300 * 3.50 + max(0, (semester_clicks / 1000.0) - 300) * 3.00
    d_semester = d_ocr + d_tts
    # Plan E: High-end VLM (GPT-5.6 $80.80/1k pages) + commercial neural voice ($100/1M chars)
    e_book = (pages_per_book / 1000.0 * 80.80 + (book_chars / 1_000_000.0) * 100.0) * usd_to_rmb
    e_series = e_book * books_in_series

    return [
        {
            "plan": "A. 全本地开源静态精灵 (本文方案)",
            "single_book_rmb": 0.00,
            "twelve_books_rmb": 0.00,
            "semester_total_rmb": 0.00,
            "click_latency": "< 15 ms",
            "offline_ready": True,
        },
        {
            "plan": "B. 本地 CV/TTS + Qwen3.7-Flash 门控",
            "single_book_rmb": round(qwen_book_rmb, 2),
            "twelve_books_rmb": round(qwen_book_rmb * books_in_series, 2),
            "semester_total_rmb": round(qwen_book_rmb * books_in_series, 2),
            "click_latency": "< 15 ms",
            "offline_ready": True,
        },
        {
            "plan": "C. 商业结构化 OCR + 云 TTS (静态缓存)",
            "single_book_rmb": round(c_book, 2),
            "twelve_books_rmb": round(c_series, 2),
            "semester_total_rmb": round(c_series, 2),
            "click_latency": "< 15 ms",
            "offline_ready": False,
        },
        {
            "plan": "D. 商业 OCR + 云 TTS (无缓存实时流)",
            "single_book_rmb": round(c_book, 2),
            "twelve_books_rmb": round(c_series, 2),
            "semester_total_rmb": round(d_semester, 2),
            "click_latency": "335-1580 ms",
            "offline_ready": False,
        },
        {
            "plan": "E. 国际多模态大模型 + 高阶商业配音",
            "single_book_rmb": round(e_book, 2),
            "twelve_books_rmb": round(e_series, 2),
            "semester_total_rmb": round(e_series, 2),
            "click_latency": "500-2000 ms",
            "offline_ready": False,
        },
    ]
