<script setup lang="ts">
import { useData } from 'vitepress'
import { useSidebar, VPImage, VPLink, VPSocialLinks } from 'vitepress/theme'

const { site, theme } = useData()
const year = new Date().getFullYear()
const { hasSidebar } = useSidebar()

const repo = 'https://github.com/yakhyo/uniface'
// A website has no brand icon: a filled globe (Material Icons "language"), so it takes the same fill as the others
const globe =
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M11.99 2C6.47 2 2 6.48 2 12s4.47 10 9.99 10C17.52 22 22 17.52 22 12S17.52 2 11.99 2zm6.93 6h-2.95c-.32-1.25-.78-2.45-1.38-3.56 1.84.63 3.37 1.91 4.33 3.56zM12 4.04c.83 1.2 1.48 2.53 1.91 3.96h-3.82c.43-1.43 1.08-2.76 1.91-3.96zM4.26 14C4.1 13.36 4 12.69 4 12s.1-1.36.26-2h3.38c-.08.66-.14 1.32-.14 2 0 .68.06 1.34.14 2H4.26zm.82 2h2.95c.32 1.25.78 2.45 1.38 3.56-1.84-.63-3.37-1.9-4.33-3.56zm2.95-8H5.08c.96-1.66 2.49-2.93 4.33-3.56C8.81 5.55 8.35 6.75 8.03 8zM12 19.96c-.83-1.2-1.48-2.53-1.91-3.96h3.82c-.43 1.43-1.08 2.76-1.91 3.96zM14.34 14H9.66c-.09-.66-.16-1.32-.16-2 0-.68.07-1.35.16-2h4.68c.09.65.16 1.32.16 2 0 .68-.07 1.34-.16 2zm.25 5.56c.6-1.11 1.06-2.31 1.38-3.56h2.95c-.96 1.65-2.49 2.93-4.33 3.56zM16.36 14c.08-.66.14-1.32.14-2 0-.68-.06-1.34-.14-2h3.38c.16.64.26 1.31.26 2s-.1 1.36-.26 2h-3.38z"/></svg>'
const socials = [
  { icon: 'github', link: 'https://github.com/yakhyo', ariaLabel: 'Yakhyokhuja Valikhujaev on GitHub' },
  { icon: 'huggingface', link: 'https://huggingface.co/yakhyo', ariaLabel: 'Yakhyokhuja Valikhujaev on Hugging Face' },
  { icon: 'x', link: 'https://x.com/y_valikhujaev', ariaLabel: 'Yakhyokhuja Valikhujaev on X' },
  { icon: { svg: globe }, link: 'https://yakhyo.github.io/', ariaLabel: "Yakhyokhuja Valikhujaev's website" },
]
const columns = [
  {
    title: 'Docs',
    links: [
      { text: 'Installation', link: '/installation' },
      { text: 'Quickstart', link: '/quickstart' },
      { text: 'Notebooks', link: '/notebooks' },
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
      { text: 'Kaggle', link: 'https://www.kaggle.com/yakhyokhuja/code' },
      { text: 'Changelog', link: `${repo}/blob/main/CHANGELOG.md` },
      { text: 'Brand Assets', link: '/brand' },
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
        <VPSocialLinks class="site-footer-social" :links="socials" />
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
      <span>Copyright © {{ year }} Yakhyokhuja Valikhujaev</span>
    </div>
  </footer>
</template>
