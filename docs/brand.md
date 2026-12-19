---
title: Brand Assets
description: Download the official UniFace logo and icon in SVG and PNG formats.
---

<script setup>
import { withBase } from 'vitepress'

// Brand files live in public/assets/brand and keep their URLs, since other projects' READMEs embed them.
const asset = (path) => withBase(`/assets/brand/${path}`)
</script>

# Brand Assets

Official UniFace logos and icons. Use them freely when you write about UniFace, link to it, or show that your project uses it.

<a class="brand-button" :href="asset('uniface-brand-assets.zip')" download>Download all assets (.zip)</a>

---

## Logo

Use the **light** version on white or light backgrounds and the **dark** version on black or dark backgrounds.

<div class="brand-grid">
<div>

<div class="brand-tile" style="background:#ffffff;border-color:#e5e7eb">
  <img :src="asset('logo/uniface-logo-light.svg')" alt="UniFace logo for light backgrounds" width="300">
</div>

**For light backgrounds**

<a :href="asset('logo/uniface-logo-light.svg')" download>SVG</a> ·
<a :href="asset('logo/uniface-logo-light-1200.png')" download>PNG 1200 px</a> ·
<a :href="asset('logo/uniface-logo-light-2400.png')" download>PNG 2400 px</a>

</div>
<div>

<div class="brand-tile" style="background:#0d1117;border-color:#0d1117">
  <img :src="asset('logo/uniface-logo-dark.svg')" alt="UniFace logo for dark backgrounds" width="300">
</div>

**For dark backgrounds**

<a :href="asset('logo/uniface-logo-dark.svg')" download>SVG</a> ·
<a :href="asset('logo/uniface-logo-dark-1200.png')" download>PNG 1200 px</a> ·
<a :href="asset('logo/uniface-logo-dark-2400.png')" download>PNG 2400 px</a>

</div>
</div>

---

## Icon

Use the icon alone where space is small: avatars, app icons, favicons.

<div class="brand-tile" style="background:#f6f8fa;border-color:#f6f8fa">
  <img :src="asset('icon/uniface-icon.svg')" alt="UniFace icon" width="128">
  <img :src="asset('icon/uniface-icon.svg')" alt="" width="64">
  <img :src="asset('icon/uniface-icon.svg')" alt="" width="32">
  <img :src="asset('icon/uniface-icon.svg')" alt="" width="16">
</div>

| File | Size | Best for |
|---|---|---|
| <a :href="asset('icon/uniface-icon.svg')" download>uniface-icon.svg</a> | Any size | Websites, documents |
| <a :href="asset('icon/uniface-icon-1024.png')" download>uniface-icon-1024.png</a> | 1024 × 1024 | Large displays, print |
| <a :href="asset('icon/uniface-icon-512.png')" download>uniface-icon-512.png</a> | 512 × 512 | Avatars (GitHub, PyPI, Hugging Face) |
| <a :href="asset('icon/uniface-icon-180.png')" download>uniface-icon-180.png</a> | 180 × 180 | Phone home-screen icon |
| <a :href="asset('icon/favicon.ico')" download>favicon.ico</a> | 16, 32, 48, 64 px | Browser tabs |

---

## Which file should I use?

| You need the logo for… | Use |
|---|---|
| A website or README | SVG (always sharp, smallest file) |
| A blog post or docs page that only accepts images | PNG 1200 px |
| Slides, posters, or print | PNG 2400 px |

---

## Colors

| Color | Hex | Used for |
|---|---|---|
| <span class="swatch" style="background:#EE5A2F"></span> UniFace orange | `#EE5A2F` | Icon tile, upper half |
| <span class="swatch" style="background:#C9431F"></span> Deep orange | `#C9431F` | Icon tile, lower half |
| <span class="swatch" style="background:#FFFFFF;border:1px solid #d0d7de"></span> White | `#FFFFFF` | Icon plate, upper half |
| <span class="swatch" style="background:#FFD9CC"></span> Peach | `#FFD9CC` | Icon plate, lower half |
| <span class="swatch" style="background:#0B0F17"></span> Ink | `#0B0F17` | Name on light backgrounds |
| <span class="swatch" style="background:#F0F3F6;border:1px solid #d0d7de"></span> Off-white | `#F0F3F6` | Name on dark backgrounds |

---

## Usage guidelines

- **Keep space around the logo.** Leave at least half the icon's height empty on every side.
- **Keep it readable.** Don't show the full logo narrower than 120 px; use the icon alone instead.
- **Don't change it.** Don't stretch, rotate, recolor, add effects, or rearrange the icon and the name.

---

## Add the logo to your README

Show that your project uses UniFace. This snippet switches between the light and dark versions automatically on GitHub:

```html
<a href="https://github.com/yakhyo/uniface">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://yakhyo.github.io/uniface/assets/brand/logo/uniface-logo-dark.svg">
    <img src="https://yakhyo.github.io/uniface/assets/brand/logo/uniface-logo-light.svg" alt="UniFace" width="200">
  </picture>
</a>
```
