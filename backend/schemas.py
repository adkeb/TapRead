from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class WordItem(BaseModel):
    w: str
    box: list[int]  # [x1, y1, x2, y2] in original image pixel coords
    t_ms: list[int] = Field(default_factory=lambda: [0, 0])  # relative [start, end] ms in US sprite
    t_ms_by_accent: dict[str, list[int]] = Field(default_factory=dict)


class Utterance(BaseModel):
    id: str
    order: int
    rects: list[list[int]]  # Multi-Rect Shared Topology: list of [x1, y1, x2, y2]
    display_text: str
    tts_text: str
    speaker: Optional[str] = None
    voice: str = "af_heart"
    voice_uk: str = "bf_emma"
    is_vocab: bool = False
    confidence: float = 1.0
    corrected: bool = False
    sprite_span_ms: list[int] = Field(default_factory=lambda: [0, 0])  # [offset_ms, duration_ms]
    sprite_spans_ms: dict[str, list[int]] = Field(default_factory=dict)
    words: list[WordItem] = Field(default_factory=list)


class FilteredNoiseItem(BaseModel):
    box: list[int]
    label: str
    reason: str
    text: str = ""


class PageManifest(BaseModel):
    page_id: str
    book_id: Optional[str] = None
    page_num: Optional[int] = None
    image_url: str
    image_size: list[int]  # [width, height] -> SVG viewBox="0 0 W H"
    audio_sprite_url: Optional[str] = None
    audio_sprite_urls: dict[str, str] = Field(default_factory=dict)
    utterances: list[Utterance] = Field(default_factory=list)
    filtered_noise: list[FilteredNoiseItem] = Field(default_factory=list)
    pipeline_stats: dict[str, Any] = Field(default_factory=dict)


class BookSummary(BaseModel):
    book_id: str
    title: str
    stage: str  # 小学英语 / 初中英语 / 高中英语
    edition: str  # 人教PEP版 / 人教版 / 北师大版 / 外研版 / 译林版 / 上教与上外版
    filename: str
    page_count: int
    compiled_pages: list[int] = Field(default_factory=list)
    file_size_mb: float = 0.0
