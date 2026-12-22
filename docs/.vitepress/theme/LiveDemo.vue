<script setup lang="ts">
import { useData } from 'vitepress'
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'

// The Hugging Face Space (examples/huggingface/uniface), in the same light or dark theme as the docs.
// Set VITE_DEMO_URL to preview a local copy.
const space = import.meta.env.VITE_DEMO_URL ?? 'https://yakhyo-uniface.hf.space'

const { isDark } = useData()
const frame = ref<HTMLIFrameElement>()
const src = ref('')

const theme = () => (isDark.value ? 'dark' : 'light')

// The first theme goes in the address. Later changes are messages, so a loaded photo is kept
function sendTheme() {
  frame.value?.contentWindow?.postMessage({ unifaceTheme: theme() }, space)
}

// The demo loads its scripts late, so it says when it can listen
function onMessage({ data, source }: MessageEvent) {
  if (data === 'uniface-ready' && source === frame.value?.contentWindow) sendTheme()
}

onMounted(() => {
  window.addEventListener('message', onMessage)
  src.value = `${space}/?__theme=${theme()}`
})
onBeforeUnmount(() => window.removeEventListener('message', onMessage))
watch(isDark, sendTheme)
</script>

<template>
  <iframe v-if="src" ref="frame" :src="src" title="UniFace live demo" allow="camera" />
</template>
