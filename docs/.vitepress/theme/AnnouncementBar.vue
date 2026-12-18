<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'

const key = 'uniface-announcement-dismissed'
const show = ref(false)

// The bar sits above the fixed nav; the class sets --vp-layout-top-height so the nav moves down to make room.
watch(show, (visible) => document.documentElement.classList.toggle('has-announcement', visible))
onMounted(() => (show.value = localStorage.getItem(key) !== '1'))

function dismiss() {
  show.value = false
  localStorage.setItem(key, '1')
}
</script>

<template>
  <div v-if="show" class="announcement">
    <a href="https://github.com/yakhyo/uniface" target="_blank" rel="noopener">
      Support our work — give UniFace a ⭐ on <strong>GitHub</strong> and help us reach more developers!
    </a>
    <button type="button" aria-label="Dismiss announcement" @click="dismiss">×</button>
  </div>
</template>
