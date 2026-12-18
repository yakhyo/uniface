<script setup lang="ts">
import { ref } from 'vue'

const command = 'pip install uniface'
const copied = ref(false)

async function copy() {
  // A browser that denies clipboard access leaves the label at Copy; the command stays selectable.
  copied.value = await navigator.clipboard.writeText(command).then(
    () => true,
    () => false,
  )
  setTimeout(() => (copied.value = false), 2000)
}
</script>

<!-- The install command under the hero buttons, copied on click -->
<template>
  <div class="hero-install">
    <button type="button" :aria-label="`Copy ${command}`" @click="copy">
      <span class="hero-install-prompt" aria-hidden="true">$</span>
      <code>{{ command }}</code>
      <span class="hero-install-state" aria-live="polite">{{ copied ? 'Copied' : 'Copy' }}</span>
    </button>
  </div>
</template>
