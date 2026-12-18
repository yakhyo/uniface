<script setup lang="ts">
import { withBase } from 'vitepress'
import { onBeforeUnmount, onMounted, ref } from 'vue'

declare const __UNIFACE_VERSION__: string

const command = 'pip install uniface'
const version = __UNIFACE_VERSION__
const frame = ref<HTMLElement>()
const video = ref<HTMLVideoElement>()
const playing = ref(false)
const held = ref(false) // paused by the user, or by reduced motion
const typed = ref('')
const installed = ref(false)
const terminal = ref(true)
const revealed = ref(0) // tiles uncovered so far
let timers: number[] = []
let observer: IntersectionObserver | undefined
let visible = false
let pending = true // the intro runs once, the first time the demo plays on screen

function finish() {
  pending = false
  timers.forEach(clearTimeout)
  timers = []
  typed.value = command
  installed.value = true
  terminal.value = false
  revealed.value = 9
}

// Plays only while on screen, so the 1080p clip isn't decoded once you scroll past it.
function sync() {
  if (visible && !held.value) video.value?.play().catch(() => {})
  else video.value?.pause()
}

// Pausing also ends the intro, so nothing keeps moving.
function toggle() {
  held.value = playing.value
  if (held.value) finish()
  sync()
}

function intro() {
  pending = false
  const at = (ms: number, fn: () => void) => timers.push(window.setTimeout(fn, ms))
  let t = 300
  for (let i = 1; i <= command.length; i++, t += 55) at(t, () => (typed.value = command.slice(0, i)))
  at((t += 300), () => (installed.value = true))
  at((t += 1000), () => (terminal.value = false))
  t += 400
  for (let i = 1; i <= 9; i++) at(t + i * 250, () => (revealed.value = i))
}

onMounted(() => {
  held.value = matchMedia('(prefers-reduced-motion: reduce)').matches
  if (held.value) finish()
  observer = new IntersectionObserver(
    ([entry]) => {
      visible = entry.intersectionRatio >= 0.6 // isIntersecting is true for any overlap
      // The intro waits for the demo to be on screen, so it isn't missed below the fold.
      if (visible && !held.value && pending) intro()
      sync()
    },
    { threshold: 0.6 },
  )
  observer.observe(frame.value!)
})

onBeforeUnmount(() => {
  timers.forEach(clearTimeout)
  observer?.disconnect()
})
</script>

<template>
  <div class="demo-reel">
    <!-- The clip sits on a gray canvas (the SCRFD README demo's background) as a plain rectangle. -->
    <div ref="frame" class="demo-frame">
      <div class="demo-stage">
        <video
          ref="video"
          :poster="withBase('/assets/demo/uniface-demo.jpg')"
          width="1920"
          height="1080"
          muted
          loop
          playsinline
          preload="metadata"
          @play="playing = true"
          @pause="playing = false"
          aria-label="UniFace running nine tasks on video: detection, landmarks, face mesh, tracking, recognition, attributes, head pose, face parsing and anonymization"
        >
          <!-- AV1 is the source track copied as-is; browsers without AV1 decoding (older Safari) take the H.264 copy. -->
          <source :src="withBase('/assets/demo/uniface-demo-av1.mp4')" type='video/mp4; codecs="av01.0.08M.08"' />
          <source :src="withBase('/assets/demo/uniface-demo.mp4')" type="video/mp4" />
        </video>
        <div class="demo-covers" aria-hidden="true">
          <span v-for="i in 9" :key="i" :class="{ open: i <= revealed }" />
        </div>
        <!-- Paint the clip's dark 6px tile separators in the canvas color -->
        <div class="demo-gaps" aria-hidden="true"><span v-for="i in 4" :key="i" /></div>
        <button class="demo-toggle" type="button" :aria-label="playing ? 'Pause demo' : 'Play demo'" @click="toggle">
          <svg v-if="playing" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h4v14H7zM13 5h4v14h-4z" /></svg>
          <svg v-else viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z" /></svg>
        </button>
      </div>
      <div class="demo-terminal" :class="{ gone: !terminal }" aria-hidden="true">
        <div class="demo-terminal-box">
          <div>
            <span class="demo-prompt">$</span> {{ typed }}<span v-if="!installed" class="demo-cursor" />
          </div>
          <div class="demo-installed" :class="{ shown: installed }">Successfully installed uniface-{{ version }}</div>
        </div>
      </div>
    </div>
  </div>
</template>
