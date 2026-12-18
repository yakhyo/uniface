<script setup lang="ts">
import { useData, withBase } from 'vitepress'

interface Group {
  title: string
  details: string
  image: string // a 2:1 still from the task's demo clip
  alt: string
  links: { text: string; link: string }[]
}

const { frontmatter } = useData()
const groups: Group[] = frontmatter.value.groups
</script>

<template>
  <div class="feature-groups">
    <section v-for="group in groups" :key="group.title" class="feature-group">
      <img
        class="feature-group-still"
        :src="withBase(group.image)"
        :alt="group.alt"
        width="720"
        height="360"
        loading="lazy"
        decoding="async"
      />
      <h3>{{ group.title }}</h3>
      <p>{{ group.details }}</p>
      <ul>
        <li v-for="item in group.links" :key="item.link">
          <a :href="withBase(item.link)">{{ item.text }}</a>
        </li>
      </ul>
    </section>
  </div>
</template>
