from __future__ import annotations

"""
Innovation 2: Cross-Line Semantic Utterance Aggregation & Multi-Rect Shared Topology.

Merges physical OCR lines belonging to the same English sentence or dialogue turn
using geometric + punctuation + speaker constraints, restores cross-line hyphenated
words, and preserves individual tight line rectangles (`rects`) plus nested word boxes
so frontend SVG <g> hotspots never bleed into adjacent dialogue bubbles.
"""

from dataclasses import dataclass, field
import re
from typing import Optional, Sequence

from spellchecker import SpellChecker

_SPELL = SpellChecker(language="en")

# Abbreviations ending with '.' that do NOT terminate a sentence
_NON_TERMINAL_ABBREV_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Miss|Dr|Prof|St|Sr|Jr|No|Vol|vs|etc|e\.g|i\.e|a\.m|p\.m|Fig|Unit|p)\.|"
    r"\b[A-Z]\.)$"
)
_TERMINAL_PUNCT_RE = re.compile(r"""[.?!。？！]["”’')\]]*$""")
_SPEAKER_START_RE = re.compile(
    r"^(?:(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+)?[A-Z][A-Za-z0-9'\-]*(?:\s+[A-Z][A-Za-z0-9'\-]*){0,2}\s*[:：]\s*"
)
_LIST_ITEM_START_RE = re.compile(r"^(?:\d+[a-zA-Z]?[.)、]|\(\d+\)|[A-F][.)]\s|[•●▪\-]\s)")
_VOCAB_LINE_RE = re.compile(r"/[^/\s]{2,}/|\[[^\]\s]{2,}\]|\b(?:n|v|vt|vi|adj|adv|prep|conj|pron|num|art|interj)\.")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


@dataclass
class OCRWord:
    w: str
    box: list[int]  # [x1, y1, x2, y2]


@dataclass
class OCRLine:
    text: str
    box: list[int]  # [x1, y1, x2, y2]
    score: float
    words: list[OCRWord] = field(default_factory=list)
    region_id: Optional[int] = None
    region_label: str = "text"


@dataclass
class AggregatedUtterance:
    rects: list[list[int]]
    text: str
    confidence: float
    words: list[OCRWord]
    region_label: str = "text"


def _cjk_ratio(text: str) -> float:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return 0.0
    return len(_CJK_RE.findall(compact)) / len(compact)


def _ends_sentence(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if _NON_TERMINAL_ABBREV_RE.search(stripped):
        return False
    return bool(_TERMINAL_PUNCT_RE.search(stripped))


def _starts_new_turn(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if _SPEAKER_START_RE.match(stripped):
        return True
    if _LIST_ITEM_START_RE.match(stripped):
        return True
    return False


def _can_merge_lines(prev: OCRLine, curr: OCRLine) -> bool:
    # 1. Stay inside the same detected layout region (e.g., separate dialogue bubbles or columns)
    if prev.region_id is not None and curr.region_id is not None and prev.region_id != curr.region_id:
        return False

    # Never merge pure Chinese instructions or vocabulary entries with neighboring lines
    if _cjk_ratio(prev.text) > 0.45 or _cjk_ratio(curr.text) > 0.45:
        return False
    if _VOCAB_LINE_RE.search(prev.text) or _VOCAB_LINE_RE.search(curr.text):
        return False

    px1, py1, px2, py2 = prev.box
    cx1, cy1, cx2, cy2 = curr.box
    ph = max(1, py2 - py1)
    ch = max(1, cy2 - cy1)
    pw = max(1, px2 - px1)
    cw = max(1, cx2 - cx1)

    # 2. Consistent font scale (avoid merging large titles into body text)
    scale_ratio = ch / ph
    if scale_ratio < 0.6 or scale_ratio > 1.65:
        return False

    # 3. Compact vertical spacing (Innovation 2 criterion 1)
    v_gap = cy1 - py2
    ref_h = 0.5 * (ph + ch)
    if v_gap > ref_h * 0.95 or cy1 < py1 - ref_h * 0.35:
        return False

    # 4. Same-column horizontal projection overlap >= 30% of shorter line (criterion 2)
    h_overlap = min(px2, cx2) - max(px1, cx1)
    if h_overlap / min(pw, cw) < 0.30:
        return False

    # 5. Punctuation & speaker boundary constraints (criterion 3)
    if _ends_sentence(prev.text):
        return False
    if _starts_new_turn(curr.text):
        return False

    return True


def _join_line_texts_and_words(
    prev_text: str,
    curr_text: str,
    acc_words: list[OCRWord],
    curr_words: list[OCRWord],
) -> tuple[str, list[OCRWord]]:
    """Join lines with cross-line hyphenation restoration (e.g., 'inter-' + 'national' -> 'international')."""
    left = prev_text.rstrip()
    right = curr_text.lstrip()

    m_left = re.search(r"([A-Za-z]{2,})-$", left)
    m_right = re.match(r"^([a-z]{2,})\b", right)
    if m_left and m_right:
        candidate = (m_left.group(1) + m_right.group(1)).lower()
        # De-hyphenate when the joined token is a valid English word
        if candidate in _SPELL:
            merged_text = left[:-1] + right
            words = list(acc_words)
            next_words = list(curr_words)
            if words and next_words and words[-1].w.rstrip().endswith("-"):
                # Keep left word box attached to the restored full word so double-click gets full word
                words[-1] = OCRWord(
                    w=words[-1].w.rstrip()[:-1] + next_words[0].w.lstrip(),
                    box=words[-1].box,
                )
                next_words[0] = OCRWord(w=words[-1].w, box=next_words[0].box)
            words.extend(next_words)
            return merged_text, words

    merged_text = f"{left} {right}".strip()
    return merged_text, [*acc_words, *curr_words]


def aggregate_lines_to_utterances(lines: Sequence[OCRLine]) -> list[AggregatedUtterance]:
    """
    Aggregate reading-ordered OCR lines into semantic utterances while preserving
    individual tight line rects (Multi-Rect Shared Topology) and nested word boxes.
    """
    if not lines:
        return []

    groups: list[list[OCRLine]] = [[lines[0]]]
    for line in lines[1:]:
        if _can_merge_lines(groups[-1][-1], line):
            groups[-1].append(line)
        else:
            groups.append([line])

    utterances: list[AggregatedUtterance] = []
    for grp in groups:
        text = grp[0].text.strip()
        words = list(grp[0].words)
        rects = [list(grp[0].box)]
        total_chars = max(1, len(text))
        weighted_conf = grp[0].score * total_chars

        for nxt in grp[1:]:
            text, words = _join_line_texts_and_words(text, nxt.text.strip(), words, nxt.words)
            rects.append(list(nxt.box))
            c_len = max(1, len(nxt.text.strip()))
            weighted_conf += nxt.score * c_len
            total_chars += c_len

        utterances.append(
            AggregatedUtterance(
                rects=rects,
                text=text,
                confidence=round(weighted_conf / max(1, total_chars), 4),
                words=words,
                region_label=grp[0].region_label,
            )
        )
    return utterances
