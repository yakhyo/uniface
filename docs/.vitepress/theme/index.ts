import DefaultTheme from 'vitepress/theme'
import { h } from 'vue'
import DemoReel from './DemoReel.vue'
import DemoVideo from './DemoVideo.vue'
import FeatureGroups from './FeatureGroups.vue'
import HeroInfo from './HeroInfo.vue'
import HeroInstall from './HeroInstall.vue'
import LiveDemo from './LiveDemo.vue'
import SiteFooter from './SiteFooter.vue'
import './style.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('DemoVideo', DemoVideo)
    app.component('FeatureGroups', FeatureGroups)
    app.component('LiveDemo', LiveDemo)
  },
  Layout: () =>
    h(DefaultTheme.Layout, null, {
      'home-hero-info': () => h(HeroInfo),
      'home-hero-actions-after': () => h(HeroInstall),
      'home-hero-after': () => h(DemoReel),
      'layout-bottom': () => h(SiteFooter),
    }),
}
