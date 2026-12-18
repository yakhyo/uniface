<script setup lang="ts">
import { useData } from 'vitepress'
import { VPImage } from 'vitepress/theme'

const { frontmatter } = useData()
const logo = {
  light: '/assets/brand/logo/uniface-logo-light.svg',
  dark: '/assets/brand/logo/uniface-logo-dark.svg',
  alt: 'UniFace',
}
</script>

<!-- Replaces the hero's text name with the wordmark logo; the logo is the page's h1. -->
<template>
  <h1 class="hero-logo"><VPImage :image="logo" /></h1>
  <p v-if="frontmatter.hero.tagline" class="hero-tagline">{{ frontmatter.hero.tagline }}</p>
</template>
