import { readFileSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import footnote from 'markdown-it-footnote'
import { defineConfig, type HeadConfig, type MarkdownRenderer } from 'vitepress'

const siteUrl = 'https://yakhyo.github.io/uniface/'
const description = 'A Unified Face Analysis Library for Python'

// The release pipeline bumps pyproject.toml before it builds the docs, so this is the released version.
const pyproject = readFileSync(new URL('../../pyproject.toml', import.meta.url), 'utf8')
const version = pyproject.match(/^version = "(.+)"$/m)?.[1]
if (!version) throw new Error('No version = "..." line found in pyproject.toml')

// Structured data for the landing page, so search results can show it as a Python package
const softwareSchema = {
  '@context': 'https://schema.org',
  '@type': 'SoftwareSourceCode',
  name: 'UniFace',
  description,
  url: siteUrl,
  codeRepository: 'https://github.com/yakhyo/uniface',
  programmingLanguage: 'Python',
  license: 'https://opensource.org/licenses/MIT',
  version,
  author: { '@type': 'Person', name: 'Yakhyokhuja Valikhujaev' },
}

// Python-Markdown's slugify, which the MkDocs site used, so existing #anchor links keep working.
function slugify(text: string): string {
  return text
    .normalize('NFKD')
    .replace(/[^\x00-\x7F]/g, '')
    .replace(/[^\w\s-]/g, '')
    .trim()
    .toLowerCase()
    .replace(/[-\s]+/g, '-')
}

// A table fills the column inside a .table-wrap that scrolls on a narrow screen. A single word or a short value stays
// on one line, so "AgeDB-30" or "12 MB" never breaks in two, while phrases still wrap at their spaces. A column of
// numbers is right-aligned (theme/style.css).
const NUMBER = /^[~≈<>]?[\d.,]+([-–][\d.,]+)?\s?(%|MB|M|K|°|ms|px)?[*†]?$/ // 12 MB, 91.7%, 92-249 MB
const DASH = /^[—–-]$/
const keepWhole = (text: string) => text.length <= 10 || (text.length <= 24 && !/\s/.test(text))

function tables(md: MarkdownRenderer) {
  md.renderer.rules.table_open = () => '<div class="table-wrap"><table>\n'
  md.renderer.rules.table_close = () => '</table></div>\n'
  md.core.ruler.push('table_cells', (state) => {
    const tokens = state.tokens
    let rows: { open: (typeof tokens)[number]; text: string }[][] = []
    tokens.forEach((token, i) => {
      if (token.type === 'table_open') rows = []
      else if (token.type === 'tr_open') rows.push([])
      else if (token.type === 'th_open' || token.type === 'td_open') {
        const parts = tokens[i + 1].children?.filter((c) => c.type === 'text' || c.type === 'code_inline') ?? []
        rows.at(-1)!.push({ open: token, text: parts.map((c) => c.content).join('').trim() })
      } else if (token.type === 'table_close') {
        const [head, ...body] = rows
        body.flat().forEach((cell) => keepWhole(cell.text) && cell.open.attrJoin('class', 'nowrap'))
        head?.forEach((_, col) => {
          const cells = body.map((row) => row[col]).filter(Boolean)
          const numeric = cells.every((c) => NUMBER.test(c.text) || DASH.test(c.text))
          if (numeric && cells.some((c) => NUMBER.test(c.text))) [head[col], ...cells].forEach((c) => c.open.attrJoin('class', 'num'))
        })
      }
    })
  })
}

export default defineConfig({
  title: 'UniFace',
  description,
  base: '/uniface/',
  lastUpdated: true,
  sitemap: { hostname: siteUrl },
  vite: {
    // The module pages show the figures in ../assets/demo, outside the docs root, as @figures/<name>.jpg: the build
    // bundles them and the dev server serves them, which a ../../ path would not, and README keeps its links to main.
    resolve: { alias: { '@figures': fileURLToPath(new URL('../../assets/demo', import.meta.url)) } },
    server: { fs: { allow: [fileURLToPath(new URL('../..', import.meta.url))] } },
  },
  markdown: {
    anchor: { slugify },
    config: (md) => md.use(footnote).use(tables),
  },
  head: [
    ['link', { rel: 'icon', href: '/uniface/assets/brand/icon/favicon.ico' }],
    ['link', { rel: 'apple-touch-icon', href: '/uniface/assets/brand/icon/uniface-icon-180.png' }],
    ['script', { async: '', src: 'https://www.googletagmanager.com/gtag/js?id=G-FGEHR2K5ZE' }],
    [
      'script',
      {},
      "window.dataLayer = window.dataLayer || [];function gtag(){dataLayer.push(arguments);}gtag('js', new Date());gtag('config', 'G-FGEHR2K5ZE');",
    ],
  ],

  // Link previews (Open Graph / X) for every page; the card image is public/assets/og-image.jpg.
  transformHead({ pageData }) {
    const home = pageData.frontmatter.layout === 'home'
    const title = home ? pageData.title : `${pageData.title} - UniFace`
    const desc = pageData.frontmatter.description || description
    const url = siteUrl + pageData.relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '.html')
    const image = `${siteUrl}assets/og-image.jpg`
    return [
      ['meta', { property: 'og:type', content: 'website' }],
      ['meta', { property: 'og:site_name', content: 'UniFace' }],
      ['meta', { property: 'og:title', content: title }],
      ['meta', { property: 'og:description', content: desc }],
      ['meta', { property: 'og:url', content: url }],
      ['meta', { property: 'og:image', content: image }],
      ['meta', { property: 'og:image:width', content: '1200' }],
      ['meta', { property: 'og:image:height', content: '630' }],
      ['meta', { property: 'og:image:alt', content: 'UniFace - a unified face analysis library for Python' }],
      ['meta', { name: 'twitter:card', content: 'summary_large_image' }],
      ['meta', { name: 'twitter:site', content: '@y_valikhujaev' }],
      ['meta', { name: 'twitter:title', content: title }],
      ['meta', { name: 'twitter:description', content: desc }],
      ['meta', { name: 'twitter:image', content: image }],
      ['link', { rel: 'canonical', href: url }],
      ...(home ? [['script', { type: 'application/ld+json' }, JSON.stringify(softwareSchema)]] : []),
    ] as HeadConfig[]
  },

  // The MkDocs site served pages at /page/ (PyPI and READMEs link there); VitePress serves /page.html.
  // Write a redirect at each old address. Not cleanUrls: with it, GitHub Pages would loop between the two.
  async buildEnd(config) {
    for (const page of config.pages) {
      if (page === 'index.md' || page.endsWith('/index.md')) continue
      const slug = page.replace(/\.md$/, '')
      const target = `../${slug.split('/').pop()}.html`
      const file = join(config.outDir, slug, 'index.html')
      await mkdir(dirname(file), { recursive: true })
      await writeFile(
        file,
        `<!doctype html><meta charset="utf-8"><title>Redirecting…</title>` +
          `<link rel="canonical" href="${siteUrl}${slug}.html">` +
          `<meta http-equiv="refresh" content="0; url=${target}">` +
          `<script>location.replace('${target}' + location.hash)</script>\n`,
      )
    }
  },

  themeConfig: {
    logo: '/assets/brand/icon/uniface-icon.svg',
    nav: [
      { text: 'Getting Started', link: '/installation', activeMatch: '^/(installation|quickstart|notebooks|models|datasets)' },
      { text: 'Tutorials', link: '/recipes/image-pipeline', activeMatch: '^/recipes/' },
      { text: 'API Reference', link: '/modules/detection', activeMatch: '^/modules/' },
      { text: 'Guides', link: '/concepts/overview', activeMatch: '^/concepts/' },
      { text: 'Demo', link: '/demo' },
      // Contributing, License and Brand Assets live in the sidebar and footer; Releases is under the version.
      {
        text: `v${version}`,
        items: [
          { text: 'Changelog', link: 'https://github.com/yakhyo/uniface/blob/main/CHANGELOG.md' },
          { text: 'Releases', link: 'https://github.com/yakhyo/uniface/releases' },
        ],
      },
    ],
    sidebar: [
      {
        text: 'Getting Started',
        items: [
          { text: 'Installation', link: '/installation' },
          { text: 'Quickstart', link: '/quickstart' },
          { text: 'Notebooks', link: '/notebooks' },
          { text: 'Model Zoo', link: '/models' },
          { text: 'Datasets', link: '/datasets' },
        ],
      },
      {
        text: 'Tutorials',
        collapsed: false,
        items: [
          { text: 'Image Pipeline', link: '/recipes/image-pipeline' },
          { text: 'Video & Webcam', link: '/recipes/video-webcam' },
          { text: 'Face Search', link: '/recipes/face-search' },
          { text: 'Batch Processing', link: '/recipes/batch-processing' },
          { text: 'Anonymize Stream', link: '/recipes/anonymize-stream' },
          { text: 'Custom Models', link: '/recipes/custom-models' },
        ],
      },
      {
        text: 'API Reference',
        collapsed: false,
        items: [
          { text: 'Detection', link: '/modules/detection' },
          { text: 'Recognition', link: '/modules/recognition' },
          { text: 'Tracking', link: '/modules/tracking' },
          { text: 'Landmarks', link: '/modules/landmarks' },
          { text: 'Attributes', link: '/modules/attributes' },
          { text: 'Parsing', link: '/modules/parsing' },
          { text: 'Matting', link: '/modules/matting' },
          { text: 'Gaze', link: '/modules/gaze' },
          { text: 'Head Pose', link: '/modules/headpose' },
          { text: 'Anti-Spoofing', link: '/modules/spoofing' },
          { text: 'Quality', link: '/modules/quality' },
          { text: 'Privacy', link: '/modules/privacy' },
          { text: 'Stores', link: '/modules/stores' },
        ],
      },
      {
        text: 'Guides',
        collapsed: false,
        items: [
          { text: 'Overview', link: '/concepts/overview' },
          { text: 'Inputs & Outputs', link: '/concepts/inputs-outputs' },
          { text: 'Coordinate Systems', link: '/concepts/coordinate-systems' },
          { text: 'Execution Providers', link: '/concepts/execution-providers' },
          { text: 'Model Cache', link: '/concepts/model-cache-offline' },
          { text: 'Thresholds', link: '/concepts/thresholds-calibration' },
        ],
      },
      {
        text: 'Resources',
        collapsed: false,
        items: [
          { text: 'Contributing', link: '/contributing' },
          { text: 'License', link: '/license-attribution' },
          { text: 'Brand Assets', link: '/brand' },
        ],
      },
    ],
    socialLinks: [{ icon: 'github', link: 'https://github.com/yakhyo/uniface' }],
    editLink: {
      pattern: 'https://github.com/yakhyo/uniface/edit/main/docs/:path',
      text: 'Edit this page on GitHub',
    },
    lastUpdated: { formatOptions: { dateStyle: 'medium' } },
    search: { provider: 'local' },
    outline: [2, 3],
    // No `footer` here: theme/SiteFooter.vue draws it.
  },
})
