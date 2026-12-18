<script setup lang="ts">
import { withBase } from 'vitepress'
import { onBeforeUnmount, onMounted, ref } from 'vue'

// One task tile cut from the landing clip (public/assets/demo/<name>.mp4), looped while on screen.
defineProps<{ name: string; label: string }>()

const video = ref<HTMLVideoElement>()
const playing = ref(false)
const held = ref(false) // paused by the user, or by reduced motion
let visible = false
let observer: IntersectionObserver | undefined

function sync() {
  if (visible && !held.value) video.value?.play().catch(() => {})
  else video.value?.pause()
}

function toggle() {
  held.value = playing.value
  sync()
}

onMounted(() => {
  held.value = matchMedia('(prefers-reduced-motion: reduce)').matches
  observer = new IntersectionObserver(
    ([entry]) => {
      visible = entry.intersectionRatio >= 0.6 // isIntersecting is true for any overlap
      sync()
    },
    { threshold: 0.6 },
  )
  observer.observe(video.value!)
})

onBeforeUnmount(() => observer?.disconnect())
</script>

<template>
  <div class="demo-frame demo-clip">
    <div class="demo-stage">
      <video
        ref="video"
        :src="withBase(`/assets/demo/${name}.mp4`)"
        width="1280"
        height="720"
        :aria-label="label"
        muted
        loop
        playsinline
        preload="metadata"
        @play="playing = true"
        @pause="playing = false"
      />
      <button class="demo-toggle" type="button" :aria-label="playing ? 'Pause video' : 'Play video'" @click="toggle">
        <svg v-if="playing" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h4v14H7zM13 5h4v14h-4z" /></svg>
        <svg v-else viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z" /></svg>
      </button>
    </div>
  </div>
</template>
