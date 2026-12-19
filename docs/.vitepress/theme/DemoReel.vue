<script setup lang="ts">
import { withBase } from 'vitepress'
import { onBeforeUnmount, onMounted, ref } from 'vue'

const frame = ref<HTMLElement>()
const video = ref<HTMLVideoElement>()
const playing = ref(false)
const held = ref(false) // paused by the user, or by reduced motion
let observer: IntersectionObserver | undefined
let visible = false

// Plays only while on screen, so the 1080p clip isn't decoded once you scroll past it.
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
  // A quarter on screen is enough: on a 1280x800 laptop about half the demo shows before any scroll.
  observer = new IntersectionObserver(
    ([entry]) => {
      visible = entry.intersectionRatio >= 0.25 // isIntersecting is true for any overlap
      sync()
    },
    { threshold: 0.25 },
  )
  observer.observe(frame.value!)
})

onBeforeUnmount(() => observer?.disconnect())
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
        <!-- Paint the clip's dark 6px tile separators in the canvas color -->
        <div class="demo-gaps" aria-hidden="true"><span v-for="i in 4" :key="i" /></div>
        <button class="demo-toggle" type="button" :aria-label="playing ? 'Pause demo' : 'Play demo'" @click="toggle">
          <svg v-if="playing" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h4v14H7zM13 5h4v14h-4z" /></svg>
          <svg v-else viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z" /></svg>
        </button>
      </div>
    </div>
  </div>
</template>
