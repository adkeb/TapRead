<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Accent, PageManifest, Utterance, WordItem } from '../types'

const props = defineProps<{
  manifest: PageManifest
  activeUtteranceId: string | null
  activeWordIndex: number
  zoom: number
  showOutlines: boolean
  showNoiseMasks: boolean
  accent: Accent
}>()

const emit = defineEmits<{
  (e: 'play-utterance', utt: Utterance): void
  (e: 'speak-word', payload: { word: string; voice: string; speed?: number }): void
}>()

const hoveredId = ref<string | null>(null)
const wordPopup = ref<{
  word: string
  voice: string
  xPct: number
  yPct: number
} | null>(null)

const viewBox = computed(() => `0 0 ${props.manifest.image_size[0]} ${props.manifest.image_size[1]}`)

const stageStyle = computed(() => {
  if (props.zoom <= 1) {
    return {
      width: `${Math.round(props.zoom * 100)}%`,
      maxWidth: `${Math.round(740 * props.zoom)}px`,
    }
  }
  return {
    width: `${Math.round(680 * props.zoom)}px`,
  }
})

function onUtteranceClick(utt: Utterance) {
  wordPopup.value = null
  emit('play-utterance', utt)
}

function onWordDblClick(utt: Utterance, word: WordItem) {
  const cleanWord = word.w.replace(/^[^A-Za-z0-9]+|[^A-Za-z0-9'\-]+$/g, '')
  if (!cleanWord) return
  const [imgW, imgH] = props.manifest.image_size
  const cx = (word.box[0] + word.box[2]) / 2
  const topY = word.box[1]
  const voice = props.accent === 'uk' ? utt.voice_uk : utt.voice
  wordPopup.value = {
    word: cleanWord,
    voice,
    xPct: Math.min(88, Math.max(12, (cx / imgW) * 100)),
    yPct: Math.max(4, (topY / imgH) * 100),
  }
  emit('speak-word', { word: cleanWord, voice, speed: 0.88 })
}

function closePopup() {
  wordPopup.value = null
}
</script>

<template>
  <div class="viewer-stage" :style="stageStyle" @click.self="closePopup">
    <img
      class="page-image"
      :src="manifest.image_url"
      :alt="manifest.page_id"
      draggable="false"
    />

    <!-- Zero-drift SVG vector hotspot overlay sharing exact pixel viewBox with original image -->
    <svg
      class="hotspot-svg"
      :viewBox="viewBox"
      preserveAspectRatio="none"
      xmlns="http://www.w3.org/2000/svg"
    >
      <!-- Optional noise mask overlay (Innovation 1 & 4 visualization) -->
      <g v-if="showNoiseMasks" class="noise-layer" pointer-events="none">
        <g v-for="(noise, idx) in manifest.filtered_noise" :key="`n_${idx}`">
          <rect
            :x="noise.box[0]"
            :y="noise.box[1]"
            :width="Math.max(2, noise.box[2] - noise.box[0])"
            :height="Math.max(2, noise.box[3] - noise.box[1])"
            rx="4"
            class="noise-rect"
          />
          <text
            :x="noise.box[0] + 4"
            :y="Math.max(18, noise.box[1] - 6)"
            class="noise-label"
          >
            {{ noise.label }}
          </text>
        </g>
      </g>

      <!-- Multi-Rect Shared Topology hotspots per utterance (Innovation 2) -->
      <g
        v-for="utt in manifest.utterances"
        :key="utt.id"
        class="utterance-hotspot"
        :class="{
          active: activeUtteranceId === utt.id,
          hovered: hoveredId === utt.id,
          outlined: showOutlines,
        }"
        @mouseenter="hoveredId = utt.id"
        @mouseleave="hoveredId = null"
        @click.stop="onUtteranceClick(utt)"
      >
        <title>{{ utt.display_text }} (点击朗读 · 双击查词)</title>
        <rect
          v-for="(r, rIdx) in utt.rects"
          :key="`${utt.id}_r${rIdx}`"
          :x="r[0] - 3"
          :y="r[1] - 2"
          :width="Math.max(6, r[2] - r[0] + 6)"
          :height="Math.max(6, r[3] - r[1] + 4)"
          rx="6"
          class="utt-rect"
        />

        <!-- Reading order badge when outlines enabled -->
        <g v-if="showOutlines && utt.rects.length > 0" pointer-events="none">
          <rect
            :x="Math.max(0, utt.rects[0][0] - 28)"
            :y="utt.rects[0][1]"
            width="24"
            height="22"
            rx="5"
            class="order-pill"
          />
          <text
            :x="Math.max(12, utt.rects[0][0] - 16)"
            :y="utt.rects[0][1] + 15"
            text-anchor="middle"
            class="order-text"
          >
            {{ utt.order + 1 }}
          </text>
        </g>

        <!-- Sub-word boxes for real-time word highlight + double-click word pronunciation -->
        <rect
          v-for="(word, wIdx) in utt.words"
          :key="`${utt.id}_w${wIdx}`"
          :x="word.box[0] - 1"
          :y="word.box[1] - 1"
          :width="Math.max(4, word.box[2] - word.box[0] + 2)"
          :height="Math.max(4, word.box[3] - word.box[1] + 2)"
          rx="4"
          class="word-rect"
          :class="{ 'word-speaking': activeUtteranceId === utt.id && activeWordIndex === wIdx }"
          @dblclick.stop="onWordDblClick(utt, word)"
        />
      </g>
    </svg>

    <!-- Double-click single-word pronunciation popover -->
    <div
      v-if="wordPopup"
      class="word-popup"
      :style="{ left: `${wordPopup.xPct}%`, top: `${wordPopup.yPct}%` }"
      @click.stop
    >
      <div class="word-popup-head">
        <strong>{{ wordPopup.word }}</strong>
        <button class="popup-close" @click="closePopup">×</button>
      </div>
      <div class="word-popup-actions">
        <button @click="emit('speak-word', { word: wordPopup.word, voice: wordPopup.voice, speed: 0.92 })">
          🔊 标准读
        </button>
        <button @click="emit('speak-word', { word: wordPopup.word, voice: wordPopup.voice, speed: 0.72 })">
          🐢 慢速跟读
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.viewer-stage {
  position: relative;
  margin: 0 auto;
  background: #ffffff;
  border-radius: 10px;
  box-shadow: 0 8px 30px rgba(15, 23, 42, 0.12);
  overflow: visible;
  user-select: none;
}

.page-image {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 10px;
}

.hotspot-svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  border-radius: 10px;
}

.utterance-hotspot {
  cursor: pointer;
}

.utt-rect {
  fill: transparent;
  stroke: transparent;
  stroke-width: 2;
  transition: fill 0.12s ease, stroke 0.12s ease;
}

.utterance-hotspot.outlined .utt-rect {
  fill: rgba(59, 130, 246, 0.06);
  stroke: rgba(59, 130, 246, 0.45);
  stroke-dasharray: 6 4;
}

.utterance-hotspot.hovered .utt-rect {
  fill: rgba(14, 165, 233, 0.16);
  stroke: rgba(2, 132, 199, 0.7);
  stroke-dasharray: none;
}

.utterance-hotspot.active .utt-rect {
  fill: rgba(37, 99, 235, 0.18);
  stroke: #2563eb;
  stroke-width: 3;
  stroke-dasharray: none;
}

.word-rect {
  fill: transparent;
  stroke: transparent;
  transition: fill 0.08s ease;
}

.word-rect:hover {
  fill: rgba(245, 158, 11, 0.18);
}

.word-rect.word-speaking {
  fill: rgba(251, 191, 36, 0.48);
  stroke: rgba(217, 119, 6, 0.9);
  stroke-width: 2.5;
}

.order-pill {
  fill: #2563eb;
  opacity: 0.88;
}

.order-text {
  fill: #ffffff;
  font-size: 13px;
  font-weight: 700;
  font-family: ui-sans-serif, system-ui, sans-serif;
}

.noise-rect {
  fill: rgba(239, 68, 68, 0.14);
  stroke: rgba(220, 38, 38, 0.8);
  stroke-width: 2.5;
  stroke-dasharray: 8 5;
}

.noise-label {
  fill: #b91c1c;
  font-size: 16px;
  font-weight: 700;
  font-family: ui-monospace, monospace;
}

.word-popup {
  position: absolute;
  transform: translate(-50%, -115%);
  background: #0f172a;
  color: #f8fafc;
  padding: 10px 12px;
  border-radius: 10px;
  box-shadow: 0 10px 25px rgba(15, 23, 42, 0.35);
  z-index: 30;
  min-width: 170px;
}

.word-popup-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
  font-size: 15px;
}

.popup-close {
  border: none;
  background: transparent;
  color: #94a3b8;
  font-size: 18px;
  cursor: pointer;
  line-height: 1;
}

.word-popup-actions {
  display: flex;
  gap: 6px;
}

.word-popup-actions button {
  border: 1px solid #334155;
  background: #1e293b;
  color: #e2e8f0;
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 12px;
  cursor: pointer;
}

.word-popup-actions button:hover {
  background: #2563eb;
  border-color: #2563eb;
}
</style>
