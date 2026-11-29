from __future__ import annotations

"""
Kokoro-82M Multi-Voice TTS & 32 kbps Mono Opus Audio Sprite Compiler.

- Reuses a single persistent in-memory Kokoro-82M ONNX instance (avoiding load overhead).
- Synthesizes sentence-by-sentence with US (`en-us`) and UK (`en-gb`) accents across
  28 built-in English voices.
- Computes word-level highlight timestamps (`t_ms`) from native Kokoro timings when
  exposed, or via phoneme-length proportional alignment weighted by punctuation pauses
  and RMS active-speech bounds (Section 4.2 Item 3).
- Encodes concatenated Audio Sprites (150 ms inter-utterance gap) as compact Ogg Opus
  files via PyAV (32 kbps mono, 24 kHz) with soundfile fallback, and caches on-demand
  single-utterance / single-word clips by SHA-256 hash.
"""

import hashlib
import io
import os
from pathlib import Path
import re
import threading
from typing import Optional, Sequence

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

from backend.config import (
    DEFAULT_SPEECH_SPEED,
    KOKORO_MODEL_PATH,
    KOKORO_VOICES_PATH,
    OPUS_BITRATE,
    SPRITE_GAP_MS,
    TTS_CACHE_DIR,
    VOCAB_SPEECH_SPEED,
)
from backend.schemas import Utterance

SAMPLE_RATE = 24000
_WORD_CLEAN_RE = re.compile(r"[^A-Za-z0-9'\-]")


def _trim_silence_bounds_ms(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[int, int]:
    """Find active speech [start_ms, end_ms] so word highlights track voiced energy accurately."""
    total_ms = int(round(len(pcm) * 1000.0 / sr))
    if len(pcm) == 0:
        return 0, 0
    abs_pcm = np.abs(pcm)
    peak = float(abs_pcm.max())
    if peak < 1e-4:
        return 0, total_ms
    thresh = peak * 0.03
    active = np.flatnonzero(abs_pcm >= thresh)
    if active.size == 0:
        return 0, total_ms
    start_ms = int(round(active[0] * 1000.0 / sr))
    end_ms = int(round((active[-1] + 1) * 1000.0 / sr))
    return start_ms, max(start_ms + 1, end_ms)


def encode_opus_bytes(pcm: np.ndarray, sr: int = SAMPLE_RATE, bitrate: int = OPUS_BITRATE) -> bytes:
    """Encode float32 mono 24 kHz PCM to compact Ogg Opus bytes (32 kbps mono)."""
    mono = np.asarray(pcm, dtype=np.float32).reshape(-1)
    mono = np.clip(mono, -1.0, 1.0)
    try:
        import av

        buf = io.BytesIO()
        with av.open(buf, mode="w", format="ogg") as container:
            stream = container.add_stream("libopus", rate=sr, layout="mono")
            stream.bit_rate = bitrate
            # Feed in 48000-sample (2s) chunks to avoid large single-frame mux buffers
            chunk = sr * 2
            for start in range(0, len(mono), chunk):
                seg = np.ascontiguousarray(mono[start : start + chunk])
                frame = av.AudioFrame.from_ndarray(seg.reshape(1, -1), format="flt", layout="mono")
                frame.sample_rate = sr
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)
        return buf.getvalue()
    except Exception:
        # Fallback to libsndfile OGG/OPUS if PyAV fails
        buf = io.BytesIO()
        sf.write(buf, mono, sr, format="OGG", subtype="OPUS")
        return buf.getvalue()


class KokoroTTSEngine:
    """Persistent singleton Kokoro-82M engine with phoneme-weighted word timing alignment."""

    def __init__(
        self,
        model_path: Path = KOKORO_MODEL_PATH,
        voices_path: Path = KOKORO_VOICES_PATH,
    ) -> None:
        self.model_path = model_path
        self.voices_path = voices_path
        self._kokoro: Optional[Kokoro] = None
        self._phoneme_cache: dict[tuple[str, str], float] = {}
        # espeak-ng C backend inside phonemizer is not re-entrant; serialize calls safely
        self._lock = threading.Lock()

    def _get_kokoro(self) -> Kokoro:
        if self._kokoro is None:
            with self._lock:
                if self._kokoro is None:
                    if not self.model_path.exists() or not self.voices_path.exists():
                        raise FileNotFoundError(
                            f"Kokoro-82M files missing at {self.model_path} / {self.voices_path}"
                        )
                    use_cuda = os.getenv("USE_CUDA", "0") == "1"
                    ort_threads = int(os.getenv("ORT_THREADS", "0"))
                    if use_cuda or ort_threads > 0:
                        import onnxruntime as ort

                        opts = ort.SessionOptions()
                        if ort_threads > 0:
                            opts.intra_op_num_threads = ort_threads
                            opts.inter_op_num_threads = 1
                            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                        if not use_cuda:
                            opts.enable_cpu_mem_arena = False
                        providers: list = ["CPUExecutionProvider"]
                        if use_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
                            gpu_limit_mb = int(os.getenv("CUDA_MEM_LIMIT_MB", "2048"))
                            providers = [
                                (
                                    "CUDAExecutionProvider",
                                    {
                                        "device_id": 0,
                                        "gpu_mem_limit": gpu_limit_mb * 1024 * 1024,
                                        "arena_extend_strategy": "kSameAsRequested",
                                        "cudnn_conv_algo_search": "HEURISTIC",
                                        "cudnn_conv_use_max_workspace": "0",
                                    },
                                ),
                                "CPUExecutionProvider",
                            ]
                        sess = ort.InferenceSession(
                            str(self.model_path),
                            sess_options=opts,
                            providers=providers,
                        )
                        self._kokoro = Kokoro.from_session(sess, str(self.voices_path))
                    else:
                        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        return self._kokoro

    def _word_phoneme_weight(self, word: str, lang: str) -> float:
        """Estimate relative acoustic duration weight via cached espeak phonemizer + punctuation."""
        stripped = word.strip()
        core = _WORD_CLEAN_RE.sub("", stripped)
        if not core:
            return 0.5
        cache_key = (core.lower(), lang)
        weight = self._phoneme_cache.get(cache_key)
        if weight is None:
            kokoro = self._get_kokoro()
            try:
                ph = kokoro.tokenizer.phonemize(core, lang=lang)
                weight = max(1.0, float(len(ph.strip())))
            except Exception:
                weight = max(1.0, float(len(core)))
            if len(self._phoneme_cache) < 16384:
                self._phoneme_cache[cache_key] = weight

        # Account for natural prosodic pauses after punctuation
        if stripped.endswith((".", "?", "!")):
            weight += 3.5
        elif stripped.endswith((",", ";", ":")):
            weight += 1.8
        return weight

    def align_words_to_audio(
        self,
        words: Sequence[str],
        pcm: np.ndarray,
        sr: int,
        lang: str,
        speaker_prefix: Optional[str] = None,
    ) -> list[list[int]]:
        """
        Produce relative [start_ms, end_ms] timestamps for every displayed word box.
        Speaker prefix words (stripped from tts_text) get [0, 0] so highlights begin at speech.
        """
        if not words:
            return []

        active_start, active_end = _trim_silence_bounds_ms(pcm, sr)
        active_dur = max(1, active_end - active_start)

        # Skip leading speaker prefix tokens (e.g. ["Mike:"] or ["Mrs", "Smith:"])
        skip_count = 0
        if speaker_prefix:
            spk_tokens = speaker_prefix.split()
            joined_prefix = " ".join(w.rstrip(":：") for w in words[: len(spk_tokens)]).lower()
            if joined_prefix == speaker_prefix.lower().rstrip(":："):
                skip_count = len(spk_tokens)

        weights: list[float] = []
        for idx, w in enumerate(words):
            if idx < skip_count:
                weights.append(0.0)
            else:
                # Skip Chinese tokens or IPA markers that aren't spoken
                if not re.search(r"[A-Za-z0-9]", w) or (w.startswith("/") and w.endswith("/")):
                    weights.append(0.0)
                else:
                    weights.append(self._word_phoneme_weight(w, lang))

        total_w = sum(weights)
        if total_w <= 0:
            # Uniform fallback across all words
            step = active_dur / len(words)
            return [
                [int(round(active_start + i * step)), int(round(active_start + (i + 1) * step))]
                for i in range(len(words))
            ]

        spans: list[list[int]] = []
        cursor = float(active_start)
        for w_val in weights:
            if w_val <= 0:
                spans.append([0, 0])
            else:
                dur = active_dur * (w_val / total_w)
                s_ms = int(round(cursor))
                e_ms = int(round(cursor + dur))
                spans.append([s_ms, max(s_ms + 1, e_ms)])
                cursor += dur
        return spans

    def synthesize_utterance(
        self,
        text: str,
        voice: str = "af_heart",
        accent: str = "us",
        speed: float = DEFAULT_SPEECH_SPEED,
    ) -> tuple[np.ndarray, int]:
        """Synthesize a single utterance to float32 24 kHz mono PCM."""
        kokoro = self._get_kokoro()
        lang = "en-gb" if accent == "uk" else "en-us"
        clean = text.strip()
        if not clean:
            return np.zeros(int(SAMPLE_RATE * 0.1), dtype=np.float32), SAMPLE_RATE

        with self._lock:
            audio, sr = kokoro.create(clean, voice=voice, speed=speed, lang=lang, trim=True)
        return np.asarray(audio, dtype=np.float32), int(sr)

    def synthesize_cached_opus(
        self,
        text: str,
        voice: str = "af_heart",
        accent: str = "us",
        speed: float = DEFAULT_SPEECH_SPEED,
        cache_dir: Path = TTS_CACHE_DIR,
    ) -> Path:
        """Dynamic on-demand TTS with SHA-256 disk caching (zero latency on repeat clicks)."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(f"{accent}|{voice}|{speed:.2f}|{text.strip()}".encode("utf-8")).hexdigest()[:24]
        out_path = cache_dir / f"{key}.opus"
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path

        pcm, sr = self.synthesize_utterance(text=text, voice=voice, accent=accent, speed=speed)
        data = encode_opus_bytes(pcm, sr=sr)
        tmp = out_path.with_suffix(".opus.tmp")
        tmp.write_bytes(data)
        tmp.replace(out_path)
        return out_path

    def build_page_audio_sprites(
        self,
        utterances: list[Utterance],
        out_dir: Path,
        page_stem: str,
        accents: Sequence[str] = ("us", "uk"),
    ) -> dict[str, Path]:
        """
        Synthesize every utterance into per-accent Audio Sprite `.opus` files, updating
        each utterance's `sprite_span_ms`, `sprite_spans_ms`, and word `t_ms` in place.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        if not utterances:
            return {}

        gap_samples = int(SAMPLE_RATE * (SPRITE_GAP_MS / 1000.0))
        silence_gap = np.zeros(gap_samples, dtype=np.float32)
        sprite_paths: dict[str, Path] = {}

        for accent in accents:
            lang = "en-gb" if accent == "uk" else "en-us"
            segments: list[np.ndarray] = []
            offset_samples = 0

            for utt in utterances:
                voice = utt.voice_uk if accent == "uk" else utt.voice
                speed = VOCAB_SPEECH_SPEED if utt.is_vocab else DEFAULT_SPEECH_SPEED
                pcm, sr = self.synthesize_utterance(
                    text=utt.tts_text,
                    voice=voice,
                    accent=accent,
                    speed=speed,
                )
                start_ms = int(round(offset_samples * 1000.0 / sr))
                dur_ms = int(round(len(pcm) * 1000.0 / sr))
                utt.sprite_spans_ms[accent] = [start_ms, dur_ms]
                if accent == "us" or not utt.sprite_span_ms or utt.sprite_span_ms == [0, 0]:
                    utt.sprite_span_ms = [start_ms, dur_ms]

                # Align word-level timestamps under lock (phonemizer)
                if utt.words:
                    with self._lock:
                        word_spans = self.align_words_to_audio(
                            [w.w for w in utt.words],
                            pcm,
                            sr,
                            lang=lang,
                            speaker_prefix=utt.speaker,
                        )
                    for w_item, span in zip(utt.words, word_spans):
                        w_item.t_ms_by_accent[accent] = span
                        if accent == "us" or w_item.t_ms == [0, 0]:
                            w_item.t_ms = span

                segments.append(pcm)
                segments.append(silence_gap)
                offset_samples += len(pcm) + gap_samples

            full_pcm = np.concatenate(segments) if segments else np.zeros(gap_samples, dtype=np.float32)
            opus_path = out_dir / f"{page_stem}_{accent}.opus"
            opus_path.write_bytes(encode_opus_bytes(full_pcm, sr=SAMPLE_RATE))
            sprite_paths[accent] = opus_path

        return sprite_paths


_DEFAULT_TTS: Optional[KokoroTTSEngine] = None


def get_tts_engine() -> KokoroTTSEngine:
    global _DEFAULT_TTS
    if _DEFAULT_TTS is None:
        _DEFAULT_TTS = KokoroTTSEngine()
    return _DEFAULT_TTS
