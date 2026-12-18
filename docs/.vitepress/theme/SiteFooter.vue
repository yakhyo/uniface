<script setup lang="ts">
import { useData } from 'vitepress'
import { useSidebar, VPImage, VPLink } from 'vitepress/theme'

const { site, theme } = useData()
const { hasSidebar } = useSidebar()

const repo = 'https://github.com/yakhyo/uniface'
const columns = [
  {
    title: 'Docs',
    links: [
      { text: 'Installation', link: '/installation' },
      { text: 'Quickstart', link: '/quickstart' },
      { text: 'Model Zoo', link: '/models' },
      { text: 'API Reference', link: '/modules/detection' },
    ],
  },
  {
    title: 'Community',
    links: [
      { text: 'GitHub', link: repo },
      { text: 'Discussions', link: `${repo}/discussions` },
      { text: 'Issues', link: `${repo}/issues` },
      { text: 'Contributing', link: '/contributing' },
    ],
  },
  {
    title: 'Resources',
    links: [
      { text: 'PyPI', link: 'https://pypi.org/project/uniface/' },
      { text: 'Changelog', link: `${repo}/blob/main/CHANGELOG.md` },
      { text: 'Brand Assets', link: '/brand' },
      { text: 'License', link: '/license-attribution' },
    ],
  },
]
</script>

<!-- Same rule as VitePress's own footer: only on pages without a sidebar (home, 404). -->
<template>
  <footer v-if="!hasSidebar" class="site-footer">
    <div class="site-footer-main">
      <div class="site-footer-brand">
        <VPLink class="site-footer-name" href="/">
          <VPImage class="site-footer-logo" :image="theme.logo" alt="" />
          {{ site.title }}
        </VPLink>
        <p>{{ site.description }}</p>
      </div>
      <nav class="site-footer-columns" aria-label="Footer">
        <div v-for="column in columns" :key="column.title">
          <p class="site-footer-title">{{ column.title }}</p>
          <ul>
            <li v-for="item in column.links" :key="item.text">
              <VPLink :href="item.link" no-icon>{{ item.text }}</VPLink>
            </li>
          </ul>
        </div>
      </nav>
    </div>
    <div class="site-footer-bottom">
      <span>Released under the MIT License.</span>
      <span>Copyright © 2026 Yakhyokhuja Valikhujaev</span>
    </div>
  </footer>
</template>
