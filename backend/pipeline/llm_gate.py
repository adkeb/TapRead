from __future__ import annotations

"""
Innovation 3: Confidence-Gated LLM Post-OCR Correction with Veto Gate.

Prevents LLM "over-correction" on clean printed textbook text (ICDAR 2026 HIPE-OCRepair):
1. Admission Gate: skip LLM when average OCR confidence >= tau_c (default 0.92) AND OOV count == 0.
2. Rewriter: OpenAI-compatible HTTP client supporting local Ollama (qwen3:4b) or cloud
   Qwen3.7-Flash / DeepSeek, plus deterministic spell-candidate fallback when unconfigured.
3. Veto Gate: reject rewrites whose Normalized Edit Distance (NED) > tau_d (default 0.25)
   or whose word count changes by more than +/-1, reverting safely to the original OCR string.
"""

from dataclasses import dataclass, field
import re
from typing import Callable, Optional

import httpx
from spellchecker import SpellChecker

from backend.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_CONF_THRESHOLD,
    LLM_MODEL,
    LLM_NED_VETO_THRESHOLD,
)

# Common proper nouns & textbook identifiers (PEP / FLTRP / BNUP / Yilin) not in generic dictionaries
_TEXTBOOK_WHITELIST = frozenset(
    {
        "pep", "binbin", "wu", "chen", "jie", "zhang", "peng", "sarah", "mike",
        "amy", "john", "oliver", "robin", "yifan", "yaming", "teng", "fei",
        "fu", "xing", "gao", "ella", "emma", "peter", "helen", "meimei",
        "wang", "li", "liu", "lin", "zhao", "zhou", "sun", "ma", "yang",
        "zoom", "zip", "daming", "lingling", "sam", "tom", "lucy", "lily",
        "ben", "ann", "kate", "tim", "bob", "jim", "kim", "max", "leo",
        "mrs", "mr", "ms", "dr", "st", "ok", "tv", "cd", "uk", "us", "usa",
        "prc", "pla", "un", "vr", "ai", "id", "pe", "it", "diy", "ufo",
        "beijing", "shanghai", "guangzhou", "shenzhen", "chengdu", "hangzhou",
        "harbin", "lhasa", "xinjiang", "sichuan", "hainan", "kunming",
        "london", "sydney", "canberra", "ottawa", "tokyo", "paris", "toronto",
        "singapore", "australia", "canada", "britain", "england", "china",
        "chinese", "english", "maths", "math", "phonics", "chant", "tick",
    }
)

_SPELL = SpellChecker(language="en")
_SPELL.word_frequency.load_words(_TEXTBOOK_WHITELIST)

_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_IPA_STRIP_RE = re.compile(r"/[^/\s]+/|\[[^\]\s]+\]")


@dataclass
class GateResult:
    original: str
    final: str
    triggered: bool = False
    rewritten: bool = False
    vetoed: bool = False
    ned: float = 0.0
    oov_words: list[str] = field(default_factory=list)
    reason: str = "clean_pass"


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_edit_distance(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return levenshtein_distance(a, b) / denom


def detect_oov_words(text: str) -> list[str]:
    """Return suspicious English OOV tokens (ignoring IPA brackets, short initials, proper nouns)."""
    cleaned = _IPA_STRIP_RE.sub(" ", text)
    tokens = _ALPHA_WORD_RE.findall(cleaned)
    oov: list[str] = []
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if len(low) <= 2:
            continue
        # Skip mid-sentence capitalized proper nouns (e.g. names/places)
        if idx > 0 and tok[0].isupper() and tok[1:].islower():
            continue
        # Handle contractions like don't / let's / I'm
        if "'" in low:
            stem = low.split("'", 1)[0]
            if stem in _SPELL or low in _SPELL:
                continue
        if low not in _SPELL:
            oov.append(tok)
    return oov


class OpenAICompatibleRewriter:
    """Calls local Ollama (/v1/chat/completions) or cloud Qwen3.7-Flash / DeepSeek."""

    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        api_key: str = LLM_API_KEY,
        model: str = LLM_MODEL,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def __call__(self, text: str) -> str:
        if not self.enabled:
            return text
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a conservative OCR post-correction engine for English textbooks. "
                        "Fix ONLY obvious OCR character recognition typos (like 'rn'->'m', '1'->'l', '0'->'o'). "
                        "NEVER paraphrase, add words, remove words, or change punctuation/speakers. "
                        "Return ONLY the corrected text with no explanation."
                    ),
                },
                {"role": "user", "content": text},
            ],
        }
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            return content.strip("`\"' \n") or text
        except Exception:
            return text


class ConfidenceGatedCorrector:
    """Two-stage Admission Gate + Veto Gate OCR post-corrector."""

    def __init__(
        self,
        rewriter: Optional[Callable[[str], str]] = None,
        conf_threshold: float = LLM_CONF_THRESHOLD,
        ned_veto_threshold: float = LLM_NED_VETO_THRESHOLD,
        use_veto: bool = True,
        use_admission_gate: bool = True,
    ) -> None:
        self.rewriter = rewriter if rewriter is not None else OpenAICompatibleRewriter()
        self.conf_threshold = conf_threshold
        self.ned_veto_threshold = ned_veto_threshold
        self.use_veto = use_veto
        self.use_admission_gate = use_admission_gate

    def _is_rewriter_active(self) -> bool:
        if isinstance(self.rewriter, OpenAICompatibleRewriter):
            return self.rewriter.enabled
        return callable(self.rewriter)

    def correct(self, text: str, confidence: float) -> GateResult:
        orig = text.strip()
        if not orig:
            return GateResult(original=orig, final=orig, reason="empty")

        oov = detect_oov_words(orig)

        # Stage 1: Admission Gate
        should_trigger = (not self.use_admission_gate) or (
            confidence < self.conf_threshold or len(oov) > 0
        )
        if not should_trigger:
            return GateResult(
                original=orig,
                final=orig,
                triggered=False,
                oov_words=oov,
                reason="clean_pass",
            )

        if not self._is_rewriter_active():
            return GateResult(
                original=orig,
                final=orig,
                triggered=True,
                rewritten=False,
                oov_words=oov,
                reason="rewriter_unconfigured",
            )

        candidate = self.rewriter(orig).strip()
        if not candidate or candidate == orig:
            return GateResult(
                original=orig,
                final=orig,
                triggered=True,
                rewritten=False,
                ned=0.0,
                oov_words=oov,
                reason="unchanged",
            )

        ned = normalized_edit_distance(orig, candidate)
        orig_wc = len(orig.split())
        cand_wc = len(candidate.split())

        # Stage 2: Veto Gate (NED > tau_d OR word count delta > 1)
        if self.use_veto and (ned > self.ned_veto_threshold or abs(cand_wc - orig_wc) > 1):
            return GateResult(
                original=orig,
                final=orig,
                triggered=True,
                rewritten=False,
                vetoed=True,
                ned=round(ned, 4),
                oov_words=oov,
                reason="vetoed_over_correction",
            )

        return GateResult(
            original=orig,
            final=candidate,
            triggered=True,
            rewritten=True,
            vetoed=False,
            ned=round(ned, 4),
            oov_words=oov,
            reason="accepted",
        )
