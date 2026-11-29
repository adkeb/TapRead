from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app import app
from backend.pipeline.aggregation import OCRLine, OCRWord, aggregate_lines_to_utterances
from backend.pipeline.layout import LayoutRegion, filter_ocr_lines_by_layout, intersection_over_box
from backend.pipeline.llm_gate import ConfidenceGatedCorrector, normalized_edit_distance
from backend.pipeline.normalizer import SpeakerVoiceRouter, expand_year, normalize_for_pedagogy
from backend.pipeline.ocr import merge_split_english_word_boxes
from backend.pipeline.reading_order import xy_cut_plus_plus_indices
from eval.ablation import run_synthetic_ablation_suite
from eval.metrics import compute_ard, compute_cer, compute_grounded_f1, compute_kendall_tau, compute_wer


def test_iob_layout_noise_masking():
    regions = [
        LayoutRegion(0, [400, 5, 1100, 75], "header_image", 0.92),
        LayoutRegion(1, [100, 200, 1400, 800], "text", 0.90),
        LayoutRegion(2, [740, 2100, 850, 2160], "number", 0.95),
    ]
    lines = [
        OCRLine("人民教育出版社", [520, 10, 930, 68], 0.99),
        OCRLine("Good morning, class!", [150, 240, 650, 285], 0.98),
        OCRLine("16", [775, 2115, 815, 2152], 0.99),
    ]
    assert intersection_over_box(lines[0].box, regions[0].box) >= 0.99
    kept, filtered = filter_ocr_lines_by_layout(lines, regions, (1600, 2200))
    assert [l.text for l in kept] == ["Good morning, class!"]
    assert kept[0].region_id == 1
    assert len(filtered) >= 2


def test_xy_cut_plus_plus_two_column_with_spanning_header():
    # Box 0: wide spanning title above two columns
    # Boxes 1, 3: left column; Boxes 2, 4: right column (interleaved vertically!)
    boxes = [
        [100, 80, 1400, 140],   # 0: cross-column title
        [100, 200, 650, 250],   # 1: left row 1
        [800, 200, 1400, 250],  # 2: right row 1
        [100, 280, 650, 330],   # 3: left row 2
        [800, 280, 1400, 330],  # 4: right row 2
    ]
    order = xy_cut_plus_plus_indices(boxes)
    assert order == [0, 1, 3, 2, 4]


def test_cross_line_aggregation_dehyphenation_and_multi_rect():
    lines = [
        OCRLine(
            "Mike: Good morning, Mrs.",
            [110, 180, 480, 212],
            0.98,
            [OCRWord("Mike:", [110, 180, 170, 212]), OCRWord("Mrs.", [420, 180, 480, 212])],
            region_id=1,
        ),
        OCRLine(
            "Smith! I love inter-",
            [110, 220, 460, 252],
            0.96,
            [OCRWord("Smith!", [110, 220, 190, 252]), OCRWord("inter-", [390, 220, 460, 252])],
            region_id=1,
        ),
        OCRLine(
            "national games.",
            [110, 260, 360, 292],
            0.97,
            [OCRWord("national", [110, 260, 230, 292]), OCRWord("games.", [240, 260, 360, 292])],
            region_id=1,
        ),
        OCRLine(
            "Sarah: Me too!",
            [110, 300, 350, 332],
            0.99,
            [OCRWord("Sarah:", [110, 300, 190, 332]), OCRWord("Me", [200, 300, 240, 332])],
            region_id=1,
        ),
    ]
    utts = aggregate_lines_to_utterances(lines)
    assert len(utts) == 2
    assert utts[0].text == "Mike: Good morning, Mrs. Smith! I love international games."
    assert len(utts[0].rects) == 3  # Multi-Rect Shared Topology preserved!
    assert utts[1].text == "Sarah: Me too!"
    assert len(utts[1].rects) == 1


def test_word_box_contraction_and_hyphen_merge():
    split_words = [
        OCRWord("I", [10, 10, 22, 40]),
        OCRWord("don", [34, 10, 80, 40]),
        OCRWord("'", [81, 10, 86, 40]),
        OCRWord("t", [87, 10, 96, 40]),
        OCRWord("wear", [112, 10, 175, 40]),
        OCRWord("T", [190, 10, 206, 40]),
        OCRWord("-", [207, 10, 215, 40]),
        OCRWord("shirt", [216, 10, 270, 40]),
        OCRWord("Mrs", [290, 10, 332, 40]),
        OCRWord(".", [333, 10, 339, 40]),
    ]
    merged = merge_split_english_word_boxes(split_words)
    assert [w.w for w in merged] == ["I", "don't", "wear", "T-shirt", "Mrs."]
    assert merged[1].box == [34, 10, 96, 40]
    assert merged[3].box == [190, 10, 270, 40]


def test_confidence_gate_and_veto_gate():
    calls: list[str] = []

    def aggressive_rewriter(txt: str) -> str:
        calls.append(txt)
        if "sch00l" in txt:
            return txt.replace("sch00l", "school")
        return "This completely paraphrased output hallucinates many extra words."

    gate = ConfidenceGatedCorrector(rewriter=aggressive_rewriter)

    # 1. Clean high-conf text -> admission gate skips LLM completely
    r1 = gate.correct("Good morning, class!", confidence=0.99)
    assert not r1.triggered
    assert r1.final == "Good morning, class!"
    assert calls == []

    # 2. Low-conf OCR typo -> accepted
    r2 = gate.correct("I go to sch00l by bus.", confidence=0.82)
    assert r2.triggered and r2.rewritten and not r2.vetoed
    assert r2.final == "I go to school by bus."

    # 3. Low-conf sentence where LLM hallucinates -> veto gate reverts
    r3 = gate.correct("How are you today?", confidence=0.80)
    assert r3.triggered and r3.vetoed and not r3.rewritten
    assert r3.final == "How are you today?"
    assert normalized_edit_distance("cat", "hat") == 1 / 3


def test_pedagogical_normalization_and_speaker_routing():
    router = SpeakerVoiceRouter()

    # Pure Chinese instruction & bare fill-in-the-blank speaker stub -> silenced
    cjk = normalize_for_pedagogy("1. 听录音，选出正确的图片。", router)
    assert cjk.skip and cjk.reason == "cjk_instruction"
    stub = normalize_for_pedagogy("Peter:", router)
    assert stub.skip and stub.reason == "bare_speaker_prompt"

    # Vocabulary entry with IPA + POS + Chinese gloss -> clean headword + slow vocab flag
    vocab = normalize_for_pedagogy("helmet /ˈhelmɪt/ n. 头盔", router)
    assert not vocab.skip
    assert vocab.is_vocab is True
    assert vocab.tts_text == "helmet"

    # Dialogue with speaker + slash + blank + year -> speaker stripped & consistent voice
    d1 = normalize_for_pedagogy("Mike: In 1998, he / she went to ____.", router)
    assert not d1.skip
    assert d1.speaker == "Mike"
    assert d1.voice_us.startswith("am_")
    assert d1.voice_uk.startswith("bm_")
    assert "Mike" not in d1.tts_text
    assert "nineteen ninety eight" in d1.tts_text
    assert "he or she" in d1.tts_text
    assert "blank" in d1.tts_text

    # Same speaker gets exact same voice later in the book
    d2 = normalize_for_pedagogy("Mike: See you tomorrow!", router)
    assert (d2.voice_us, d2.voice_uk) == (d1.voice_us, d1.voice_uk)

    # Female teacher gets female voice
    d3 = normalize_for_pedagogy("Mrs Smith: Good morning!", router)
    assert d3.voice_us.startswith("af_")
    assert d3.voice_uk.startswith("bf_")
    assert expand_year("2008") == "two thousand eight"


def test_metrics_and_five_level_ablation():
    assert compute_cer("hello", "hello") == 0.0
    assert compute_wer("good morning", "good evening") == 0.5
    assert compute_kendall_tau([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert compute_ard([0, 1, 2, 3], [0, 1, 2, 3]) == 0.0
    assert compute_grounded_f1([([0, 0, 10, 10], "Hi")], [([0, 0, 10, 10], "hi")]) == 1.0

    rows = run_synthetic_ablation_suite()
    assert len(rows) == 6
    baseline = rows[0]
    ungated = rows[3]
    gated = rows[4]
    full = rows[5]
    # Full pipeline eliminates noise leakage and restores reading order & accurate spoken text
    assert full["nlr"] == 0.0
    assert full["nlr"] < baseline["nlr"]
    assert full["kendall_tau"] == 1.0
    assert full["ard"] == 0.0
    assert gated["cer"] < ungated["cer"]  # Veto gate prevents LLM over-correction!
    assert full["gf1_07"] == 1.0


def test_fastapi_endpoints():
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_tco = client.get("/api/eval/tco")
    assert r_tco.status_code == 200
    assert len(r_tco.json()) == 5

    r_missing = client.get("/api/books/nonexistent_book/pages/1")
    assert r_missing.status_code == 404
