import DefaultTheme from 'vitepress/theme'
import { h } from 'vue'
import AnnouncementBar from './AnnouncementBar.vue'
import DemoReel from './DemoReel.vue'
import DemoVideo from './DemoVideo.vue'
import HeroInfo from './HeroInfo.vue'
import SiteFooter from './SiteFooter.vue'
import './style.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('DemoVideo', DemoVideo)
  },
  Layout: () =>
    h(DefaultTheme.Layout, null, {
      'layout-top': () => h(AnnouncementBar),
      'home-hero-info': () => h(HeroInfo),
      'home-hero-after': () => h(DemoReel),
      'layout-bottom': () => h(SiteFooter),
    }),
}
