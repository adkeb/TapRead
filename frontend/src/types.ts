export interface WordItem {
  w: string
  box: [number, number, number, number]
  t_ms: [number, number]
  t_ms_by_accent?: Record<string, [number, number]>
}

export interface Utterance {
  id: string
  order: number
  rects: [number, number, number, number][]
  display_text: string
  tts_text: string
  speaker: string | null
  voice: string
  voice_uk: string
  is_vocab: boolean
  confidence: number
  corrected: boolean
  sprite_span_ms: [number, number]
  sprite_spans_ms?: Record<string, [number, number]>
  words: WordItem[]
}

export interface FilteredNoiseItem {
  box: [number, number, number, number]
  label: string
  reason: string
  text: string
}

export interface PageManifest {
  page_id: string
  book_id: string | null
  page_num: number | null
  image_url: string
  image_size: [number, number]
  audio_sprite_url: string | null
  audio_sprite_urls: Record<string, string>
  utterances: Utterance[]
  filtered_noise: FilteredNoiseItem[]
  pipeline_stats: Record<string, unknown>
}

export interface BookSummary {
  book_id: string
  title: string
  stage: string
  edition: string
  filename: string
  page_count: number
  compiled_pages: number[]
  file_size_mb: number
}

export interface TcoRow {
  plan: string
  single_book_rmb: number
  twelve_books_rmb: number
  semester_total_rmb: number
  click_latency: string
  offline_ready: boolean
}

export type Accent = 'us' | 'uk'
export type PlayMode = 'single' | 'continuous'
