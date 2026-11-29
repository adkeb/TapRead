from __future__ import annotations

"""
Innovation 4: Pedagogical Context-Aware Text Normalization & Speaker-Adaptive Multi-Voice Routing.

Transforms raw OCR display text into clean English TTS-ready spoken text:
- Silences pure Chinese exercise instructions (CJK ratio > 0.5 without English example phrases)
- Strips IPA (/ˈhelmɪt/, [...]), POS tags (n., vt., adj.), and trailing Chinese glosses in vocab lists
- Removes leading exercise numbers, expands slashes ('He / She' -> 'He or She'), blanks ('____' -> 'blank'),
  and classroom year readings (1998 -> 'nineteen ninety-eight')
- Parses dialogue speakers ('Mike:', 'Mrs Smith:') and assigns book-consistent US/UK Kokoro-82M voices.
"""

from dataclasses import dataclass
import re
from typing import Optional

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_IPA_RE = re.compile(r"/[^/\n]{1,40}/|\[[^\]\n]{1,40}\]")
_POS_RE = re.compile(
    r"(?:^|\s)(?:n|v|vt|vi|adj|adv|prep|conj|pron|num|art|interj|pl|aux|modal\s+v|abbr)\.(?=\s|$|[\u4e00-\u9fff])",
    re.IGNORECASE,
)
_LEADING_NUM_RE = re.compile(r"^(?:\(\d+\)|\d+[a-zA-Z]?[.)、]|\d+\s+(?=[A-Z])|[A-F][.)]\s+|[•●▪]\s*)")
_SPEAKER_RE = re.compile(
    r"^((?:(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+)?[A-Z][A-Za-z'\-]*(?:\s+[A-Z][A-Za-z'\-]*){0,2})\s*[:：]\s*(.+)$"
)
_SLASH_CHOICE_RE = re.compile(r"\b([A-Za-z']+)\s*/\s*([A-Za-z']+)\b")
_BLANK_RE = re.compile(r"_{2,}|\(\s*\)")
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20[0-2]\d)\b")
_PAREN_CJK_RE = re.compile(r"[（(][^()（）]*[\u4e00-\u9fff][^()（）]*[）)]")
_TAIL_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef].*$")
_STANDALONE_PAGE_OR_SECTION_RE = re.compile(r"^(?:p\.?\s*\d+|\d+\s*[-–]\s*\d+|\d+)$", re.IGNORECASE)
_BARE_SPEAKER_PROMPT_RE = re.compile(
    r"^(?:\d+[.)]\s*)?(?:(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+)?[A-Z][A-Za-z'\-]*(?:\s+[A-Z][A-Za-z'\-]*){0,2}\s*[:：]\s*$"
)

# Kokoro-82M curated US & UK English voice pools (28 English voices total)
US_FEMALE_VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_nova", "af_jessica"]
US_MALE_VOICES = ["am_michael", "am_adam", "am_liam", "am_eric", "am_fenrir", "am_onyx", "am_puck"]
UK_FEMALE_VOICES = ["bf_emma", "bf_alice", "bf_isabella", "bf_lily"]
UK_MALE_VOICES = ["bm_george", "bm_daniel", "bm_fable", "bm_lewis"]

_FEMALE_HINTS = frozenset(
    {
        "mrs", "ms", "miss", "woman", "girl", "mom", "mum", "mother", "grandma", "sister",
        "aunt", "lady", "sarah", "amy", "chen", "jie", "chen jie", "emma", "ella", "helen",
        "lucy", "lily", "kate", "ann", "anna", "mary", "alice", "linda", "susan", "jane",
        "lingling", "meimei", "teng", "miss white", "ms gao", "mrs smith", "zip",
    }
)
_MALE_HINTS = frozenset(
    {
        "mr", "man", "boy", "dad", "father", "grandpa", "brother", "uncle", "sir",
        "mike", "john", "oliver", "wu", "binbin", "wu binbin", "zhang", "peng", "zhang peng",
        "peter", "tom", "sam", "ben", "tim", "bob", "jim", "max", "leo", "jack", "david",
        "daming", "yaming", "teng fei", "fu xing", "robin", "zoom",
    }
)

_ONES = [
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _two_digit_words(n: int) -> str:
    if n == 0:
        return "hundred"
    if n < 10:
        return f"oh {_ONES[n]}"
    if n < 20:
        return _ONES[n]
    t, o = divmod(n, 10)
    return f"{_TENS[t]} {_ONES[o]}".strip()


def expand_year(year_str: str) -> str:
    """Convert classroom years like 1998 -> 'nineteen ninety-eight', 2008 -> 'two thousand eight'."""
    y = int(year_str)
    if 2000 <= y <= 2009:
        rem = y - 2000
        return "two thousand" if rem == 0 else f"two thousand {_ONES[rem]}"
    century, rem = divmod(y, 100)
    c_word = _ONES[century] if century < 20 else _two_digit_words(century)
    if rem == 0:
        return f"{c_word} hundred"
    return f"{c_word} {_two_digit_words(rem)}"


@dataclass
class NormalizedUtterance:
    skip: bool
    reason: str
    display_text: str
    tts_text: str
    speaker: Optional[str] = None
    voice_us: str = "af_heart"
    voice_uk: str = "bf_emma"
    is_vocab: bool = False


class SpeakerVoiceRouter:
    """Maintains book-level consistent speaker -> (US voice, UK voice) mapping."""

    def __init__(self) -> None:
        self._speaker_map: dict[str, tuple[str, str]] = {}
        self._f_idx = 0
        self._m_idx = 0

    def _infer_gender(self, speaker: str) -> str:
        low = speaker.lower().strip()
        if low in _FEMALE_HINTS:
            return "f"
        if low in _MALE_HINTS:
            return "m"
        tokens = re.findall(r"[a-z]+", low)
        for tok in tokens:
            if tok in _FEMALE_HINTS:
                return "f"
            if tok in _MALE_HINTS:
                return "m"
        # Alternate gender deterministically for anonymous roles like A/B or Student 1/2
        if len(tokens) == 1 and tokens[0] in {"b", "d", "f"}:
            return "m"
        return "f" if (self._f_idx <= self._m_idx) else "m"

    def resolve(self, speaker: Optional[str], is_vocab: bool = False) -> tuple[str, str]:
        if not speaker:
            # Clear narrator voice: standard female US/UK classroom voice
            return ("af_heart", "bf_emma") if not is_vocab else ("af_bella", "bf_emma")

        key = speaker.strip().lower()
        if key in self._speaker_map:
            return self._speaker_map[key]

        gender = self._infer_gender(speaker)
        if gender == "m":
            us = US_MALE_VOICES[self._m_idx % len(US_MALE_VOICES)]
            uk = UK_MALE_VOICES[self._m_idx % len(UK_MALE_VOICES)]
            self._m_idx += 1
        else:
            us = US_FEMALE_VOICES[self._f_idx % len(US_FEMALE_VOICES)]
            uk = UK_FEMALE_VOICES[self._f_idx % len(UK_FEMALE_VOICES)]
            self._f_idx += 1

        self._speaker_map[key] = (us, uk)
        return (us, uk)


def normalize_for_pedagogy(
    display_text: str,
    voice_router: Optional[SpeakerVoiceRouter] = None,
) -> NormalizedUtterance:
    """Apply pedagogical text normalization and speaker-adaptive voice assignment."""
    router = voice_router or SpeakerVoiceRouter()
    raw = re.sub(r"\s+", " ", display_text).strip()
    if not raw:
        return NormalizedUtterance(True, "empty", raw, "")

    if _STANDALONE_PAGE_OR_SECTION_RE.match(raw):
        return NormalizedUtterance(True, "standalone_number", raw, "")
    if _BARE_SPEAKER_PROMPT_RE.match(raw):
        return NormalizedUtterance(True, "bare_speaker_prompt", raw, "")

    compact = re.sub(r"\s+", "", raw)
    cjk_count = len(_CJK_RE.findall(compact))
    cjk_ratio = cjk_count / max(1, len(compact))
    en_words = _EN_WORD_RE.findall(_IPA_RE.sub(" ", raw))

    # 1. Pure Chinese instructions -> silent block (no clickable hotspot)
    if cjk_ratio > 0.50 and len(en_words) < 2:
        return NormalizedUtterance(True, "cjk_instruction", raw, "")
    if not en_words and len(re.findall(r"[A-Za-z]", raw)) == 0:
        return NormalizedUtterance(True, "no_english_text", raw, "")

    # 2. Detect vocabulary list entry (contains IPA or POS marker)
    has_ipa = bool(_IPA_RE.search(raw))
    has_pos = bool(_POS_RE.search(raw))
    is_vocab = has_ipa or (has_pos and cjk_count > 0)

    working = raw
    # Strip parenthesized Chinese notes e.g. "(注意发音)"
    working = _PAREN_CJK_RE.sub(" ", working)

    if is_vocab:
        # Keep headword(s) before IPA/POS/Chinese definition
        working = _IPA_RE.sub(" ", working)
        pos_match = _POS_RE.search(working)
        if pos_match:
            working = working[: pos_match.start()]
        working = _TAIL_CJK_RE.sub("", working)
    else:
        # Remove any inline Chinese instructions while preserving English phrases
        working = _CJK_RE.sub(" ", working)

    # 3. Strip leading list/exercise indices like "1.", "2a", "(1)"
    working = _LEADING_NUM_RE.sub("", working).strip()

    # 4. Extract dialogue speaker prefix (e.g. "Mike: Good morning!")
    speaker: Optional[str] = None
    if not is_vocab:
        m_spk = _SPEAKER_RE.match(working)
        if m_spk:
            cand_speaker = m_spk.group(1).strip()
            # Guard against section labels like "Unit 1:" or "Tips:" or "Note:"
            if cand_speaker.lower() not in {"unit", "part", "section", "tip", "tips", "note", "notes", "example", "word", "words"}:
                speaker = cand_speaker
                working = m_spk.group(2).strip()

    # 5. Classroom spoken expansions: slashes, fill-in-the-blanks, years
    working = _SLASH_CHOICE_RE.sub(r"\1 or \2", working)
    working = _BLANK_RE.sub(" blank ", working)
    working = _YEAR_RE.sub(lambda m: expand_year(m.group(1)), working)

    # Clean stray symbols/brackets/multiple spaces
    working = re.sub(r"[★☆▲△◆◇□■●○※→←↑↓|~^*#]+", " ", working)
    working = re.sub(r"\s+([,.;:?!])", r"\1", working)
    working = re.sub(r"\s+", " ", working).strip(" -–—·:：")

    # Re-verify speakable English content remains
    if not re.search(r"[A-Za-z]", working):
        return NormalizedUtterance(True, "non_speakable", raw, "")

    voice_us, voice_uk = router.resolve(speaker, is_vocab=is_vocab)
    return NormalizedUtterance(
        skip=False,
        reason="ok",
        display_text=raw,
        tts_text=working,
        speaker=speaker,
        voice_us=voice_us,
        voice_uk=voice_uk,
        is_vocab=is_vocab,
    )
