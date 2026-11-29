import type { Accent, BookSummary, PageManifest, TcoRow } from './types'

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(`${res.status}: ${detail}`)
  }
  return (await res.json()) as T
}

export function fetchBooks(params?: { stage?: string; q?: string }): Promise<BookSummary[]> {
  const qs = new URLSearchParams()
  if (params?.stage) qs.set('stage', params.stage)
  if (params?.q) qs.set('q', params.q)
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return reqJson<BookSummary[]>(`/api/books${suffix}`)
}

export function fetchBook(bookId: string): Promise<BookSummary> {
  return reqJson<BookSummary>(`/api/books/${bookId}`)
}

export async function fetchCompiledPage(bookId: string, pageNum: number): Promise<PageManifest | null> {
  const res = await fetch(`/api/books/${bookId}/pages/${pageNum}`)
  if (res.status === 404) return null
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`)
  return (await res.json()) as PageManifest
}

export function compileBookPage(bookId: string, pageNum: number, force = false): Promise<PageManifest> {
  return reqJson<PageManifest>(
    `/api/books/${bookId}/pages/${pageNum}/compile?force=${force ? 'true' : 'false'}`,
    { method: 'POST' },
  )
}

export function getPreviewUrl(bookId: string, pageNum: number): string {
  return `/api/books/${bookId}/pages/${pageNum}/preview`
}

export async function parseUploadedPhoto(file: File): Promise<PageManifest> {
  const fd = new FormData()
  fd.append('file', file)
  return reqJson<PageManifest>('/api/dynamic/parse', {
    method: 'POST',
    body: fd,
  })
}

export function getSpeakUrl(text: string, voice: string, accent: Accent, speed: number): string {
  const qs = new URLSearchParams({
    text,
    voice,
    accent,
    speed: speed.toFixed(2),
  })
  return `/api/tts/speak?${qs.toString()}`
}

export function fetchTcoBenchmark(): Promise<TcoRow[]> {
  return reqJson<TcoRow[]>('/api/eval/tco')
}
