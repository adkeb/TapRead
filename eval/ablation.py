from __future__ import annotations

"""
Five-Level Progressive Ablation Study Runner (Section 3.3):
0. Baseline: Raw OCR lines -> direct synthesis (no layout mask, no XY-Cut++, no aggregation, no gate, no norm)
1. + Layout IoB Masking (Innovation 1a)
2. + XY-Cut++ & Cross-Line Multi-Rect Aggregation (Innovation 1b + 2)
3. + Ungated LLM Rewrite vs Bidirectional Gated LLM w/ Veto Gate (Innovation 3)
4. + Pedagogical Text Normalization & Multi-Voice Routing (Innovation 4, Full System)
"""

from backend.pipeline.aggregation import OCRLine, aggregate_lines_to_utterances
from backend.pipeline.layout import LayoutRegion, filter_ocr_lines_by_layout
from backend.pipeline.llm_gate import ConfidenceGatedCorrector
from backend.pipeline.normalizer import SpeakerVoiceRouter, normalize_for_pedagogy
from backend.pipeline.reading_order import sort_by_xy_cut_plus_plus
from eval.metrics import (
    compute_ard,
    compute_block_bleu4,
    compute_cer,
    compute_grounded_f1,
    compute_iob_nlr_trr,
    compute_kendall_tau,
    compute_wer,
)


def _simulated_aggressive_llm(text: str) -> str:
    """
    Reproduces ICDAR 2026 HIPE-OCRepair over-correction vs genuine OCR repair:
    - Fixes genuine OCR typos ('rnorning'->'morning', 'sch00l'->'school')
    - Over-corrects clean high-confidence textbook heading if ungated
    """
    if "sch00l" in text:
        return text.replace("sch00l", "school")
    if "rnorning" in text:
        return text.replace("rnorning", "morning")
    if "Section A Let's talk" in text:
        return "Section A: Let us have an interactive dialogue about daily commuting."
    return text


def run_synthetic_ablation_suite() -> list[dict]:
    """
    Deterministic two-column + dialogue + vocabulary textbook page benchmark demonstrating
    all 5 ablation tiers with real pipeline code (suitable for CI and thesis Section 5).
    """
    img_size = (1600, 2200)
    regions = [
        LayoutRegion(0, [500, 10, 1100, 70], "header", 0.95),
        LayoutRegion(1, [120, 100, 1480, 165], "paragraph_title", 0.92),
        LayoutRegion(2, [100, 220, 740, 900], "text", 0.91),
        LayoutRegion(3, [820, 220, 1480, 900], "text", 0.90),
        LayoutRegion(4, [760, 2110, 840, 2165], "number", 0.96),
    ]

    # Raw OCR lines intentionally in top-to-bottom row order (breaking 2-column order!)
    # Includes header noise, Chinese instruction, cross-line hyphenation, OCR typo, vocab IPA, page number
    raw_lines = [
        OCRLine("Unit 2 Ways to go to school", [520, 18, 1060, 60], 0.99),  # header noise
        OCRLine("Section A Let's talk", [140, 110, 1420, 155], 0.99),  # cross-column title
        OCRLine("1. 听录音，跟读对话。", [120, 180, 560, 212], 0.99),  # Chinese instruction noise
        OCRLine("Mike: Good rnorning, Mrs", [120, 240, 700, 280], 0.84),  # left col line 1 (low conf typo)
        OCRLine("Sarah: I usually go to", [840, 240, 1420, 280], 0.98),  # right col line 1
        OCRLine("Smith! How do you come to school?", [120, 290, 720, 330], 0.98),  # left col line 2
        OCRLine("sch00l by inter-", [840, 290, 1380, 330], 0.81),  # right col line 2 (typo + hyphen)
        OCRLine("national bus.", [840, 340, 1180, 380], 0.97),  # right col line 3
        OCRLine("helmet /ˈhelmɪt/ n. 头盔", [120, 460, 680, 500], 0.98),  # vocab entry
        OCRLine("16", [780, 2120, 820, 2158], 0.99),  # footer page number noise
    ]

    gt_noise_texts = {"Unit 2 Ways to go to school", "1. 听录音，跟读对话。", "16"}
    total_noise_chars = sum(len(t) for t in gt_noise_texts)

    gt_spoken_utts = [
        ([140, 110, 1420, 155], "Section A Let's talk"),
        ([120, 240, 720, 330], "Good morning, Mrs Smith! How do you come to school?"),
        ([120, 460, 680, 500], "helmet"),
        ([840, 240, 1420, 380], "I usually go to school by international bus."),
    ]
    gt_full_ref = " ".join(t for _, t in gt_spoken_utts)
    total_theme_chars = len(gt_full_ref)

    def _union(rects: list[list[int]]) -> list[int]:
        return [
            min(r[0] for r in rects),
            min(r[1] for r in rects),
            max(r[2] for r in rects),
            max(r[3] for r in rects),
        ]

    def _eval_stage(
        name: str,
        use_layout: bool,
        use_xycut_agg: bool,
        llm_mode: str,  # "none" | "ungated" | "gated_veto"
        use_pedagogy: bool,
    ) -> dict:
        # Clone OCRLines
        lines = [OCRLine(l.text, list(l.box), l.score, list(l.words)) for l in raw_lines]
        if use_layout:
            lines, _ = filter_ocr_lines_by_layout(lines, regions, img_size)

        if use_xycut_agg:
            ordered = sort_by_xy_cut_plus_plus(lines, get_box=lambda x: x.box)
            aggs = aggregate_lines_to_utterances(ordered)
        else:
            from backend.pipeline.aggregation import AggregatedUtterance

            aggs = [
                AggregatedUtterance(rects=[l.box], text=l.text, confidence=l.score, words=l.words)
                for l in lines
            ]

        corrector = None
        if llm_mode == "ungated":
            corrector = ConfidenceGatedCorrector(
                rewriter=_simulated_aggressive_llm,
                use_admission_gate=False,
                use_veto=False,
            )
        elif llm_mode == "gated_veto":
            corrector = ConfidenceGatedCorrector(
                rewriter=_simulated_aggressive_llm,
                use_admission_gate=True,
                use_veto=True,
            )

        router = SpeakerVoiceRouter()
        final_items: list[tuple[list[int], str]] = []
        leaked_noise = 0

        for agg in aggs:
            txt = agg.text
            if corrector:
                txt = corrector.correct(txt, agg.confidence).final

            if use_pedagogy:
                norm = normalize_for_pedagogy(txt, voice_router=router)
                if norm.skip:
                    continue
                spoken = norm.tts_text
            else:
                spoken = txt

            if any(nt in agg.text for nt in gt_noise_texts):
                leaked_noise += len(spoken)
            final_items.append((_union(agg.rects), spoken))

        hyp_full = " ".join(t for _, t in final_items)
        # Approximate recalled theme chars as non-deleted ground truth chars
        recalled = max(0, total_theme_chars - int(compute_cer(gt_full_ref, hyp_full) * total_theme_chars))
        nlr, trr = compute_iob_nlr_trr(leaked_noise, total_noise_chars, recalled, total_theme_chars)

        # Map predicted utterances to closest GT index for reading order metrics
        pred_ids: list[int] = []
        for _, txt in final_items:
            low = txt.lower()
            if "section a" in low:
                pred_ids.append(0)
            elif "morning" in low or "rnorning" in low or "commutes" in low:
                pred_ids.append(1)
            elif "helmet" in low:
                pred_ids.append(2)
            elif "usually" in low or "international" in low or "sch00l" in low:
                if 3 not in pred_ids:
                    pred_ids.append(3)

        gt_ids = [0, 1, 2, 3]
        return {
            "stage": name,
            "nlr": nlr,
            "trr": trr,
            "cer": round(compute_cer(gt_full_ref, hyp_full), 4),
            "wer": round(compute_wer(gt_full_ref, hyp_full), 4),
            "kendall_tau": round(compute_kendall_tau(pred_ids, gt_ids), 4),
            "bleu4": round(compute_block_bleu4(pred_ids, gt_ids), 4),
            "ard": round(compute_ard(pred_ids, gt_ids), 4),
            "gf1_07": round(compute_grounded_f1(final_items, gt_spoken_utts, iou_thresh=0.7), 4),
        }

    return [
        _eval_stage("0. Baseline (Raw OCR)", False, False, "none", False),
        _eval_stage("1. + Layout IoB Masking", True, False, "none", False),
        _eval_stage("2. + XY-Cut++ & Multi-Rect Agg", True, True, "none", False),
        _eval_stage("3a. + Ungated LLM (Over-Correct)", True, True, "ungated", False),
        _eval_stage("3b. + Gated LLM w/ Veto Gate", True, True, "gated_veto", False),
        _eval_stage("4. + Pedagogical Norm (Full)", True, True, "gated_veto", True),
    ]
