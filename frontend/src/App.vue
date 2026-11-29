<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Howl } from 'howler'
import {
  compileBookPage,
  fetchBook,
  fetchBooks,
  fetchCompiledPage,
  fetchTcoBenchmark,
  getPreviewUrl,
  getSpeakUrl,
  parseUploadedPhoto,
} from './api'
import PageViewer from './components/PageViewer.vue'
import type { Accent, BookSummary, PageManifest, PlayMode, TcoRow, Utterance } from './types'

const books = ref<BookSummary[]>([])
const stageFilter = ref<string>('')
const searchQuery = ref<string>('')
const selectedBook = ref<BookSummary | null>(null)
const pageNum = ref<number>(1)

const manifest = ref<PageManifest | null>(null)
const previewUrl = ref<string | null>(null)
const isDynamicMode = ref<boolean>(false)
const loading = ref<boolean>(false)
const compiling = ref<boolean>(false)
const errorMsg = ref<string | null>(null)

// Interactive reading controls
const accent = ref<Accent>('us')
const speed = ref<number>(1.0)
const playMode = ref<PlayMode>('single')
const zoom = ref<number>(1.0)
const showOutlines = ref<boolean>(true)
const showNoiseMasks = ref<boolean>(false)
const showInspector = ref<boolean>(true)
const showTcoModal = ref<boolean>(false)
const tcoRows = ref<TcoRow[]>([])

// Audio playback state
const activeUtteranceId = ref<string | null>(null)
const activeWordIndex = ref<number>(-1)
const isPlaying = ref<boolean>(false)
const lastLatencyMs = ref<number | null>(null)

let spriteHowl: Howl | null = null
let activeHowlId: number | null = null
let dynamicHowl: Howl | null = null
let rafHandle: number | null = null
let currentUtterance: Utterance | null = null

const stages = ['全部', '小学英语', '初中英语', '高中英语']

const filteredBooks = computed(() => {
  return books.value.filter((b) => {
    if (stageFilter.value && stageFilter.value !== '全部' && b.stage !== stageFilter.value) {
      return false
    }
    if (searchQuery.value.trim()) {
      const q = searchQuery.value.trim().toLowerCase()
      return (
        b.title.toLowerCase().includes(q) ||
        b.edition.toLowerCase().includes(q) ||
        b.stage.toLowerCase().includes(q)
      )
    }
    return true
  })
})

const activeUtteranceObj = computed<Utterance | null>(() => {
  if (!manifest.value || !activeUtteranceId.value) return null
  return manifest.value.utterances.find((u) => u.id === activeUtteranceId.value) ?? null
})

function stopAudio() {
  if (rafHandle !== null) {
    cancelAnimationFrame(rafHandle)
    rafHandle = null
  }
  if (spriteHowl && activeHowlId !== null) {
    spriteHowl.stop(activeHowlId)
    activeHowlId = null
  }
  if (dynamicHowl) {
    dynamicHowl.stop()
    dynamicHowl.unload()
    dynamicHowl = null
  }
  isPlaying.value = false
  activeWordIndex.value = -1
}

function getSpriteSpan(utt: Utterance): [number, number] {
  const byAcc = utt.sprite_spans_ms?.[accent.value]
  return byAcc && byAcc[1] > 0 ? byAcc : utt.sprite_span_ms
}

function getWordSpan(utt: Utterance, idx: number): [number, number] {
  const w = utt.words[idx]
  if (!w) return [0, 0]
  return w.t_ms_by_accent?.[accent.value] ?? w.t_ms
}

function rebuildSpriteHowl() {
  stopAudio()
  if (spriteHowl) {
    spriteHowl.unload()
    spriteHowl = null
  }
  if (!manifest.value) return
  const spriteUrl =
    manifest.value.audio_sprite_urls?.[accent.value] || manifest.value.audio_sprite_url
  if (!spriteUrl) return

  const spriteMap: Record<string, [number, number]> = {}
  for (const utt of manifest.value.utterances) {
    const span = getSpriteSpan(utt)
    if (span && span[1] > 0) {
      spriteMap[utt.id] = [span[0], span[1]]
    }
  }
  if (Object.keys(spriteMap).length === 0) return

  spriteHowl = new Howl({
    src: [spriteUrl],
    format: ['ogg'],
    sprite: spriteMap,
    preload: true,
    onend: () => {
      handlePlaybackEnded()
    },
  })
}

function handlePlaybackEnded() {
  if (rafHandle !== null) {
    cancelAnimationFrame(rafHandle)
    rafHandle = null
  }
  const finished = currentUtterance
  activeWordIndex.value = -1
  isPlaying.value = false

  if (playMode.value === 'continuous' && manifest.value && finished) {
    const idx = manifest.value.utterances.findIndex((u) => u.id === finished.id)
    const next = manifest.value.utterances[idx + 1]
    if (next) {
      playUtterance(next)
    }
  }
}

function startWordHighlightLoop(utt: Utterance, startOffsetMs: number, usingSprite: boolean) {
  const tick = () => {
    if (!isPlaying.value) return
    let relMs = 0
    if (usingSprite && spriteHowl && activeHowlId !== null) {
      const posSec = Number(spriteHowl.seek(activeHowlId) || 0)
      relMs = posSec * 1000 - startOffsetMs
    } else if (!usingSprite && dynamicHowl) {
      relMs = Number(dynamicHowl.seek() || 0) * 1000
    }

    let found = -1
    for (let i = 0; i < utt.words.length; i++) {
      const [ws, we] = getWordSpan(utt, i)
      if (we > ws && relMs >= ws - 25 && relMs <= we + 45) {
        found = i
        break
      }
    }
    activeWordIndex.value = found
    rafHandle = requestAnimationFrame(tick)
  }
  rafHandle = requestAnimationFrame(tick)
}

function playUtterance(utt: Utterance) {
  const t0 = performance.now()
  stopAudio()
  currentUtterance = utt
  activeUtteranceId.value = utt.id

  // Static Audio Sprite path (< 15 ms local response)
  const span = getSpriteSpan(utt)
  if (spriteHowl && span && span[1] > 0) {
    activeHowlId = spriteHowl.play(utt.id)
    if (speed.value !== 1.0) {
      spriteHowl.rate(speed.value, activeHowlId)
    }
    isPlaying.value = true
    lastLatencyMs.value = Math.max(1, Math.round(performance.now() - t0))
    startWordHighlightLoop(utt, span[0], true)
    return
  }

  // Dynamic on-demand TTS streaming + disk cache path (for uploaded photos)
  const voice = accent.value === 'uk' ? utt.voice_uk : utt.voice
  const url = getSpeakUrl(utt.tts_text, voice, accent.value, utt.is_vocab ? 0.85 : 0.92)
  dynamicHowl = new Howl({
    src: [url],
    format: ['ogg'],
    rate: speed.value,
    onplay: () => {
      isPlaying.value = true
      lastLatencyMs.value = Math.round(performance.now() - t0)
      startWordHighlightLoop(utt, 0, false)
    },
    onend: () => {
      handlePlaybackEnded()
    },
  })
  dynamicHowl.play()
}

function speakSingleWord(payload: { word: string; voice: string; speed?: number }) {
  stopAudio()
  const url = getSpeakUrl(payload.word, payload.voice, accent.value, payload.speed ?? 0.88)
  dynamicHowl = new Howl({
    src: [url],
    format: ['ogg'],
  })
  dynamicHowl.play()
}

function togglePagePlay() {
  if (isPlaying.value) {
    stopAudio()
    return
  }
  if (!manifest.value || manifest.value.utterances.length === 0) return
  const target = activeUtteranceObj.value ?? manifest.value.utterances[0]
  playUtterance(target)
}

async function loadBookPage(book: BookSummary, page: number) {
  stopAudio()
  selectedBook.value = book
  pageNum.value = page
  isDynamicMode.value = false
  loading.value = true
  errorMsg.value = null
  manifest.value = null
  previewUrl.value = null
  activeUtteranceId.value = null

  try {
    const compiled = await fetchCompiledPage(book.book_id, page)
    if (compiled) {
      manifest.value = compiled
      rebuildSpriteHowl()
    } else {
      previewUrl.value = getPreviewUrl(book.book_id, page)
    }
  } catch (err) {
    errorMsg.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
}

async function handleCompileCurrentPage(force = false) {
  if (!selectedBook.value) return
  compiling.value = true
  errorMsg.value = null
  try {
    const compiled = await compileBookPage(selectedBook.value.book_id, pageNum.value, force)
    manifest.value = compiled
    previewUrl.value = null
    if (!selectedBook.value.compiled_pages.includes(pageNum.value)) {
      selectedBook.value.compiled_pages = [...selectedBook.value.compiled_pages, pageNum.value].sort(
        (a, b) => a - b,
      )
    }
    rebuildSpriteHowl()
  } catch (err) {
    errorMsg.value = err instanceof Error ? err.message : String(err)
  } finally {
    compiling.value = false
  }
}

async function handlePhotoUpload(ev: Event) {
  const input = ev.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  stopAudio()
  loading.value = true
  errorMsg.value = null
  isDynamicMode.value = true
  previewUrl.value = null
  try {
    const parsed = await parseUploadedPhoto(file)
    manifest.value = parsed
    rebuildSpriteHowl()
  } catch (err) {
    errorMsg.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
    input.value = ''
  }
}

async function selectBook(book: BookSummary) {
  let target = book
  if (target.page_count <= 0) {
    try {
      const updated = await fetchBook(target.book_id)
      target.page_count = updated.page_count
      target.compiled_pages = updated.compiled_pages
    } catch {
      // ignore; loadBookPage will surface any real error
    }
  }
  const initialPage = target.compiled_pages.length > 0 ? target.compiled_pages[0] : 1
  loadBookPage(target, initialPage)
}

function stepPage(delta: number) {
  if (!selectedBook.value) return
  const next = Math.min(selectedBook.value.page_count, Math.max(1, pageNum.value + delta))
  if (next !== pageNum.value) {
    loadBookPage(selectedBook.value, next)
  }
}

async function openTcoModal() {
  showTcoModal.value = true
  if (tcoRows.value.length === 0) {
    tcoRows.value = await fetchTcoBenchmark()
  }
}

watch(accent, () => {
  rebuildSpriteHowl()
})

watch(speed, (val) => {
  if (spriteHowl && activeHowlId !== null) spriteHowl.rate(val, activeHowlId)
  if (dynamicHowl) dynamicHowl.rate(val)
})

onMounted(async () => {
  try {
    books.value = await fetchBooks()
    const firstCompiled = books.value.find((b) => b.compiled_pages.length > 0) ?? books.value[0]
    if (firstCompiled) {
      selectBook(firstCompiled)
    }
  } catch (err) {
    errorMsg.value = err instanceof Error ? err.message : String(err)
  }
})

onBeforeUnmount(() => {
  stopAudio()
  if (spriteHowl) spriteHowl.unload()
})
</script>

<template>
  <div class="app-shell">
    <!-- Left Sidebar: 56-Textbook Library Browser -->
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-title">英语教材智能点读系统</div>
        <div class="brand-sub">PP-DocLayoutV3 · PP-OCRv6 · Kokoro-82M</div>
      </div>

      <div class="sidebar-controls">
        <input
          v-model="searchQuery"
          class="search-input"
          placeholder="搜索教材（如 七年级 / PEP / 必修）..."
        />
        <div class="stage-pills">
          <button
            v-for="st in stages"
            :key="st"
            class="pill"
            :class="{ active: (stageFilter || '全部') === st }"
            @click="stageFilter = st === '全部' ? '' : st"
          >
            {{ st.replace('英语', '') }}
          </button>
        </div>
      </div>

      <div class="book-list">
        <div class="book-count">共 {{ filteredBooks.length }} 册教材</div>
        <div
          v-for="b in filteredBooks"
          :key="b.book_id"
          class="book-item"
          :class="{ selected: selectedBook?.book_id === b.book_id && !isDynamicMode }"
          @click="selectBook(b)"
        >
          <div class="book-meta">
            <span class="badge stage">{{ b.stage.replace('英语', '') }}</span>
            <span class="badge edition">{{ b.edition }}</span>
            <span class="pages-tag">{{ b.page_count > 0 ? `${b.page_count}页` : `${b.file_size_mb}MB` }}</span>
          </div>
          <div class="book-title">{{ b.title.replace(/^【[^】]+】英语_/, '') }}</div>
          <div v-if="b.compiled_pages.length > 0" class="compiled-chips">
            <template v-if="b.compiled_pages.length <= 8">
              <span class="chip-label">已编译:</span>
              <button
                v-for="p in b.compiled_pages"
                :key="p"
                class="page-chip"
                :class="{ current: selectedBook?.book_id === b.book_id && pageNum === p }"
                @click.stop="loadBookPage(b, p)"
              >
                P{{ p }}
              </button>
            </template>
            <span v-else class="chip-summary">
              ✓ 已编译 {{ b.compiled_pages.length }}<template v-if="b.page_count > 0">/{{ b.page_count }}</template> 页
            </span>
          </div>
        </div>
      </div>
    </aside>

    <!-- Main Workspace -->
    <div class="main-col">
      <!-- Top Toolbar -->
      <header class="toolbar">
        <div class="toolbar-group">
          <template v-if="selectedBook && !isDynamicMode">
            <button class="btn" :disabled="pageNum <= 1" @click="stepPage(-1)">上一页</button>
            <div class="page-jump">
              <span>第</span>
              <input
                type="number"
                :value="pageNum"
                :min="1"
                :max="selectedBook.page_count"
                @change="(e) => loadBookPage(selectedBook!, Number((e.target as HTMLInputElement).value))"
              />
              <span>/ {{ selectedBook.page_count }} 页</span>
            </div>
            <button class="btn" :disabled="pageNum >= selectedBook.page_count" @click="stepPage(1)">
              下一页
            </button>
          </template>
          <span v-else-if="isDynamicMode" class="dynamic-banner">
            📷 实时实拍解析模式（按需流式合成 + 哈希缓存）
          </span>
        </div>

        <div class="toolbar-group">
          <label class="btn upload-btn">
            📷 上传实拍页
            <input type="file" accept="image/*" hidden @change="handlePhotoUpload" />
          </label>
          <button
            v-if="manifest && !isDynamicMode"
            class="btn"
            :disabled="compiling"
            @click="handleCompileCurrentPage(true)"
          >
            {{ compiling ? '编译中...' : '重编译本页' }}
          </button>
          <button class="btn" :class="{ active: showOutlines }" @click="showOutlines = !showOutlines">
            热区序号
          </button>
          <button
            class="btn"
            :class="{ active: showNoiseMasks }"
            @click="showNoiseMasks = !showNoiseMasks"
          >
            去噪遮罩
          </button>
          <div class="zoom-group">
            <button class="btn" @click="zoom = Math.max(0.6, +(zoom - 0.15).toFixed(2))">−</button>
            <span class="zoom-val">{{ Math.round(zoom * 100) }}%</span>
            <button class="btn" @click="zoom = Math.min(1.9, +(zoom + 0.15).toFixed(2))">+</button>
          </div>
          <button class="btn" @click="openTcoModal">成本对比</button>
          <button class="btn" @click="showInspector = !showInspector">
            {{ showInspector ? '隐藏侧栏' : '台词列表' }}
          </button>
        </div>
      </header>

      <!-- Workspace Body: Canvas + Inspector -->
      <div class="workspace-body">
        <main class="canvas-scroll">
          <div v-if="errorMsg" class="error-box">{{ errorMsg }}</div>

          <div v-if="loading || compiling" class="status-box">
            <div class="spinner"></div>
            <div>
              {{
                compiling
                  ? '正在执行 PP-DocLayoutV3 版面去噪 + PP-OCRv6 词框识别 + Kokoro-82M 双口音语音精灵编译...'
                  : '正在加载页面...'
              }}
            </div>
          </div>

          <!-- Compiled Interactive Point-and-Read Page -->
          <PageViewer
            v-else-if="manifest"
            :manifest="manifest"
            :active-utterance-id="activeUtteranceId"
            :active-word-index="activeWordIndex"
            :zoom="zoom"
            :show-outlines="showOutlines"
            :show-noise-masks="showNoiseMasks"
            :accent="accent"
            @play-utterance="playUtterance"
            @speak-word="speakSingleWord"
          />

          <!-- Uncompiled Page Preview with One-Click On-Demand Compilation -->
          <div v-else-if="previewUrl && selectedBook" class="preview-card">
            <div class="preview-banner">
              <div>
                <strong>第 {{ pageNum }} 页尚未编译为静态点读包</strong>
                <p>点击右侧按钮执行离线管线，自动生成 SVG 矢量热区与美/英双口音 Opus 语音精灵。</p>
              </div>
              <button class="btn primary" @click="handleCompileCurrentPage(false)">
                ⚡ 立即编译本页点读
              </button>
            </div>
            <img class="preview-img" :src="previewUrl" alt="Page Preview" />
          </div>
        </main>

        <!-- Right Inspector: Ordered Utterances & Telemetry -->
        <aside v-if="showInspector && manifest" class="inspector">
          <div class="inspector-head">
            <strong>点读语句（XY-Cut++ 排序）</strong>
            <span class="stat-pill">{{ manifest.utterances.length }} 句</span>
          </div>

          <div class="telemetry-grid">
            <div class="t-item">
              <span>版面降噪</span>
              <b>{{ manifest.filtered_noise.length }} 处</b>
            </div>
            <div class="t-item">
              <span>图像体积</span>
              <b>{{ manifest.pipeline_stats.webp_kb ?? '-' }} KB</b>
            </div>
            <div class="t-item">
              <span>Opus 精灵</span>
              <b>
                {{
                  (manifest.pipeline_stats.opus_kb as Record<string, number> | undefined)?.[accent] ??
                  '按需流式'
                }}{{ (manifest.pipeline_stats.opus_kb as Record<string, number> | undefined)?.[accent] ? ' KB' : '' }}
              </b>
            </div>
            <div class="t-item">
              <span>点读响应</span>
              <b>{{ lastLatencyMs !== null ? `${lastLatencyMs} ms` : '< 15 ms' }}</b>
            </div>
          </div>

          <div class="utt-list">
            <div
              v-for="u in manifest.utterances"
              :key="u.id"
              class="utt-card"
              :class="{ active: activeUtteranceId === u.id }"
              @click="playUtterance(u)"
            >
              <div class="utt-card-top">
                <span class="utt-order">#{{ u.order + 1 }}</span>
                <span v-if="u.speaker" class="spk-tag">{{ u.speaker }}</span>
                <span v-if="u.is_vocab" class="vocab-tag">生词慢读</span>
                <span class="voice-tag">{{ accent === 'uk' ? u.voice_uk : u.voice }}</span>
              </div>
              <div class="utt-display">{{ u.display_text }}</div>
              <div v-if="u.tts_text !== u.display_text" class="utt-tts">
                发音归一化: {{ u.tts_text }}
              </div>
            </div>
          </div>
        </aside>
      </div>

      <!-- Bottom Audio Player Bar -->
      <footer class="audio-bar">
        <div class="audio-controls">
          <button class="btn primary" :disabled="!manifest" @click="togglePagePlay">
            {{ isPlaying ? '⏹ 停止' : '▶ 播放' }}
          </button>

          <div class="seg-group">
            <button
              class="seg"
              :class="{ active: playMode === 'single' }"
              @click="playMode = 'single'"
            >
              单句点读
            </button>
            <button
              class="seg"
              :class="{ active: playMode === 'continuous' }"
              @click="playMode = 'continuous'"
            >
              整页连读
            </button>
          </div>

          <div class="seg-group">
            <button class="seg" :class="{ active: accent === 'us' }" @click="accent = 'us'">
              美音 US
            </button>
            <button class="seg" :class="{ active: accent === 'uk' }" @click="accent = 'uk'">
              英音 UK
            </button>
          </div>

          <div class="seg-group">
            <button
              v-for="s in [0.85, 1.0, 1.15]"
              :key="s"
              class="seg"
              :class="{ active: speed === s }"
              @click="speed = s"
            >
              {{ s === 0.85 ? '0.85x 慢读' : `${s}x` }}
            </button>
          </div>
        </div>

        <div class="now-playing">
          <template v-if="activeUtteranceObj">
            <span class="np-voice">
              {{ activeUtteranceObj.speaker ? `${activeUtteranceObj.speaker} · ` : ''
              }}{{ accent === 'uk' ? activeUtteranceObj.voice_uk : activeUtteranceObj.voice }}
            </span>
            <span class="np-text">{{ activeUtteranceObj.display_text }}</span>
            <span v-if="lastLatencyMs !== null" class="np-lat">{{ lastLatencyMs }} ms</span>
          </template>
          <span v-else class="np-hint">
            提示：单击原图任意英文句子即读 · 双击单个单词弹出慢速跟读卡
          </span>
        </div>
      </footer>
    </div>

    <!-- Section 2.5 TCO Comparison Modal -->
    <div v-if="showTcoModal" class="modal-backdrop" @click.self="showTcoModal = false">
      <div class="modal-card">
        <div class="modal-head">
          <h3>全栈架构总拥有成本（TCO）定量对比</h3>
          <button class="btn" @click="showTcoModal = false">关闭</button>
        </div>
        <p class="modal-desc">
          按单本 120 页（3,600 句）、全套 12 册（1,440 页）、100 名学生一学期 36 万次点读交互建模（人民币 ¥）：
        </p>
        <table class="tco-table">
          <thead>
            <tr>
              <th>部署方案</th>
              <th>单本成本</th>
              <th>12 册成本</th>
              <th>学期总支出</th>
              <th>点击延迟</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in tcoRows" :key="r.plan">
              <td>{{ r.plan }}</td>
              <td>¥{{ r.single_book_rmb.toFixed(2) }}</td>
              <td>¥{{ r.twelve_books_rmb.toFixed(2) }}</td>
              <td><b>¥{{ r.semester_total_rmb.toFixed(2) }}</b></td>
              <td>{{ r.click_latency }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>

<style>
* {
  box-sizing: border-box;
}

body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Segoe UI', sans-serif;
  background: #f1f5f9;
  color: #0f172a;
}

.app-shell {
  display: flex;
  height: 100vh;
  overflow: hidden;
}

.sidebar {
  width: 272px;
  background: #0f172a;
  color: #e2e8f0;
  display: flex;
  flex-direction: column;
  border-right: 1px solid #1e293b;
  flex-shrink: 0;
}

.brand {
  padding: 16px 16px 12px;
  border-bottom: 1px solid #1e293b;
}

.brand-title {
  font-size: 16px;
  font-weight: 700;
  color: #ffffff;
}

.brand-sub {
  margin-top: 4px;
  font-size: 11px;
  color: #94a3b8;
}

.sidebar-controls {
  padding: 12px;
  border-bottom: 1px solid #1e293b;
}

.search-input {
  width: 100%;
  padding: 8px 10px;
  border-radius: 8px;
  border: 1px solid #334155;
  background: #1e293b;
  color: #f8fafc;
  font-size: 13px;
  outline: none;
}

.search-input:focus {
  border-color: #38bdf8;
}

.stage-pills {
  display: flex;
  gap: 6px;
  margin-top: 8px;
}

.pill {
  flex: 1;
  border: 1px solid #334155;
  background: #1e293b;
  color: #cbd5e1;
  border-radius: 6px;
  padding: 4px 0;
  font-size: 12px;
  cursor: pointer;
}

.pill.active {
  background: #2563eb;
  border-color: #2563eb;
  color: #ffffff;
}

.book-list {
  flex: 1;
  overflow-y: auto;
  padding: 10px;
}

.book-count {
  font-size: 11px;
  color: #94a3b8;
  margin: 0 4px 8px;
}

.book-item {
  padding: 10px;
  border-radius: 8px;
  margin-bottom: 6px;
  background: #1e293b;
  border: 1px solid transparent;
  cursor: pointer;
  transition: background 0.12s ease, border-color 0.12s ease;
}

.book-item:hover {
  background: #263449;
}

.book-item.selected {
  border-color: #38bdf8;
  background: #1d3557;
}

.book-meta {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 4px;
}

.badge {
  font-size: 10px;
  padding: 2px 6px;
  border-radius: 4px;
}

.badge.stage {
  background: rgba(56, 189, 248, 0.2);
  color: #7dd3fc;
}

.badge.edition {
  background: rgba(148, 163, 184, 0.2);
  color: #cbd5e1;
}

.pages-tag {
  margin-left: auto;
  font-size: 11px;
  color: #94a3b8;
}

.book-title {
  font-size: 13px;
  line-height: 1.35;
  color: #f8fafc;
}

.compiled-chips {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  margin-top: 6px;
}

.chip-label {
  font-size: 10px;
  color: #86efac;
}

.chip-summary {
  font-size: 11px;
  color: #86efac;
  background: rgba(34, 197, 94, 0.14);
  border: 1px solid rgba(34, 197, 94, 0.4);
  border-radius: 5px;
  padding: 1px 7px;
  font-weight: 500;
}

.page-chip {
  border: 1px solid rgba(34, 197, 94, 0.5);
  background: rgba(34, 197, 94, 0.15);
  color: #86efac;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 11px;
  cursor: pointer;
}

.page-chip.current {
  background: #22c55e;
  color: #052e16;
  font-weight: 700;
}

.main-col {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.toolbar {
  height: 54px;
  background: #ffffff;
  border-bottom: 1px solid #e2e8f0;
  padding: 0 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-shrink: 0;
}

.toolbar-group {
  display: flex;
  align-items: center;
  gap: 8px;
}

.page-jump {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  color: #334155;
}

.page-jump input {
  width: 58px;
  padding: 4px 6px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  text-align: center;
}

.btn {
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #1e293b;
  border-radius: 7px;
  padding: 6px 10px;
  font-size: 12px;
  cursor: pointer;
  white-space: nowrap;
}

.btn:hover:not(:disabled) {
  background: #f8fafc;
  border-color: #94a3b8;
}

.btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.btn.active {
  background: #dbeafe;
  border-color: #3b82f6;
  color: #1d4ed8;
}

.btn.primary {
  background: #2563eb;
  border-color: #2563eb;
  color: #ffffff;
  font-weight: 600;
}

.btn.primary:hover:not(:disabled) {
  background: #1d4ed8;
}

.zoom-group {
  display: flex;
  align-items: center;
  gap: 4px;
}

.zoom-val {
  font-size: 12px;
  min-width: 40px;
  text-align: center;
  color: #475569;
}

.dynamic-banner {
  font-size: 13px;
  font-weight: 600;
  color: #0369a1;
}

.workspace-body {
  flex: 1;
  display: flex;
  min-height: 0;
}

.canvas-scroll {
  flex: 1;
  overflow: auto;
  padding: 20px;
}

.error-box {
  max-width: 760px;
  margin: 0 auto 14px;
  padding: 12px 14px;
  border-radius: 8px;
  background: #fef2f2;
  border: 1px solid #fecaca;
  color: #b91c1c;
  font-size: 13px;
}

.status-box {
  max-width: 560px;
  margin: 80px auto;
  padding: 28px;
  background: #ffffff;
  border-radius: 12px;
  text-align: center;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 14px;
  color: #334155;
  font-size: 14px;
}

.spinner {
  width: 34px;
  height: 34px;
  border: 3px solid #dbeafe;
  border-top-color: #2563eb;
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

.preview-card {
  max-width: 760px;
  margin: 0 auto;
}

.preview-banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 14px 18px;
  margin-bottom: 14px;
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-radius: 10px;
}

.preview-banner p {
  margin: 4px 0 0;
  font-size: 12px;
  color: #475569;
}

.preview-img {
  width: 100%;
  border-radius: 10px;
  box-shadow: 0 6px 24px rgba(15, 23, 42, 0.1);
}

.inspector {
  width: 286px;
  background: #ffffff;
  border-left: 1px solid #e2e8f0;
  display: flex;
  flex-direction: column;
  flex-shrink: 0;
}

.inspector-head {
  padding: 12px 14px;
  border-bottom: 1px solid #e2e8f0;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 13px;
}

.stat-pill {
  background: #dbeafe;
  color: #1d4ed8;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
}

.telemetry-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  padding: 10px 12px;
  background: #f8fafc;
  border-bottom: 1px solid #e2e8f0;
}

.t-item {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 6px 8px;
  display: flex;
  flex-direction: column;
  font-size: 11px;
  color: #64748b;
}

.t-item b {
  margin-top: 2px;
  font-size: 13px;
  color: #0f172a;
}

.utt-list {
  flex: 1;
  overflow-y: auto;
  padding: 10px;
}

.utt-card {
  padding: 9px 10px;
  border-radius: 8px;
  border: 1px solid #e2e8f0;
  margin-bottom: 8px;
  cursor: pointer;
  transition: border-color 0.12s ease, background 0.12s ease;
}

.utt-card:hover {
  border-color: #93c5fd;
  background: #f8fafc;
}

.utt-card.active {
  border-color: #2563eb;
  background: #eff6ff;
}

.utt-card-top {
  display: flex;
  align-items: center;
  gap: 5px;
  margin-bottom: 4px;
  font-size: 11px;
}

.utt-order {
  font-weight: 700;
  color: #2563eb;
}

.spk-tag {
  background: #fef3c7;
  color: #92400e;
  padding: 1px 6px;
  border-radius: 4px;
  font-weight: 600;
}

.vocab-tag {
  background: #dcfce7;
  color: #166534;
  padding: 1px 6px;
  border-radius: 4px;
}

.voice-tag {
  margin-left: auto;
  color: #64748b;
  font-family: ui-monospace, monospace;
  font-size: 10px;
}

.utt-display {
  font-size: 13px;
  line-height: 1.4;
  color: #0f172a;
}

.utt-tts {
  margin-top: 4px;
  font-size: 11px;
  color: #0369a1;
  background: #f0f9ff;
  padding: 3px 6px;
  border-radius: 4px;
}

.audio-bar {
  height: 64px;
  background: #ffffff;
  border-top: 1px solid #e2e8f0;
  padding: 0 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-shrink: 0;
}

.audio-controls {
  display: flex;
  align-items: center;
  gap: 10px;
}

.seg-group {
  display: inline-flex;
  border: 1px solid #cbd5e1;
  border-radius: 7px;
  overflow: hidden;
}

.seg {
  border: none;
  background: #ffffff;
  color: #334155;
  padding: 5px 10px;
  font-size: 12px;
  cursor: pointer;
}

.seg + .seg {
  border-left: 1px solid #cbd5e1;
}

.seg.active {
  background: #0f172a;
  color: #ffffff;
}

.now-playing {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
  font-size: 13px;
}

.np-voice {
  background: #f1f5f9;
  color: #334155;
  padding: 3px 8px;
  border-radius: 6px;
  font-size: 11px;
  white-space: nowrap;
}

.np-text {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: #0f172a;
  font-weight: 500;
}

.np-lat {
  background: #dcfce7;
  color: #166534;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
}

.np-hint {
  color: #64748b;
  font-size: 12px;
}

.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 42, 0.5);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 50;
}

.modal-card {
  background: #ffffff;
  border-radius: 12px;
  padding: 20px 24px;
  width: min(760px, 92vw);
  box-shadow: 0 20px 50px rgba(15, 23, 42, 0.25);
}

.modal-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.modal-head h3 {
  margin: 0;
  font-size: 17px;
}

.modal-desc {
  margin: 8px 0 14px;
  font-size: 13px;
  color: #475569;
}

.tco-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}

.tco-table th,
.tco-table td {
  padding: 9px 10px;
  border-bottom: 1px solid #e2e8f0;
  text-align: left;
}

.tco-table th {
  background: #f8fafc;
  color: #475569;
  font-weight: 600;
}
</style>
