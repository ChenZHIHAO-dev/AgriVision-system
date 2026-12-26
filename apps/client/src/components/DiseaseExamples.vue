<script setup lang="ts">
import { computed, ref } from 'vue'
import { diseaseExamples } from '../lib/diseaseExamples'
import { asset } from '../lib/assets'
import { cropNames } from '../lib/crops'
import type { KnowledgeCard, Source } from '../lib/api'
import AppIcon from './AppIcon.vue'
const props = defineProps<{ cards: KnowledgeCard[] }>()
const emit = defineEmits<{ open: [card: KnowledgeCard]; source: [source: Source] }>()
const category = ref('all')
const examples = computed(() =>
  diseaseExamples.flatMap((example) => {
    const card = props.cards.find((card) => card.id === example.cardId)
    return card && card.crop === example.crop ? [{ ...example, card }] : []
  }),
)
const categories = computed(() => [
  { id: 'all', name: '全部作物' },
  ...[...new Set(examples.value.map((example) => example.crop))].map((crop) => ({
    id: crop,
    name: cropNames[crop],
  })),
])
const visible = computed(() =>
  examples.value.filter((example) => category.value === 'all' || example.crop === category.value),
)
function openSource(example: (typeof examples.value)[number]) {
  emit('source', {
    title: example.credit + ' · ' + example.license + ' · 原标签：' + example.sourceLabel,
    url: example.source,
    date: '',
  })
}
</script>
<template>
  <view v-if="examples.length" class="disease-examples"
    ><text class="examples-title">看看病斑的样子</text
    ><text class="examples-caption">授权缩略图与病害资料 · 作者标签不等于确诊</text>
    <scroll-view scroll-x class="examples-filter-scroll"
      ><view class="examples-filters" role="group" aria-label="病斑示例作物分类"
        ><button
          hover-class="none"
          v-for="item in categories"
          :key="item.id"
          :class="{ active: category === item.id }"
          :aria-pressed="category === item.id"
          @click="category = item.id"
        >
          {{ item.name }}
        </button></view
      ></scroll-view
    >
    <scroll-view scroll-x class="examples-scroll"
      ><view class="examples-track"
        ><view v-for="example in visible" :key="example.cardId" class="example-card"
          ><button hover-class="none" class="example-open" @click="emit('open', example.card)">
            <image
              v-if="example.path"
              :src="asset(example.path)"
              mode="aspectFill"
              :aria-label="cropNames[example.crop] + '：' + example.observation"
            /><view v-else class="example-no-image" role="note">
              <AppIcon name="info" :size="20" /><text>暂无配图 · 可查阅资料</text> </view
            ><view
              ><text class="example-name">{{ example.card.title }}</text
              ><text class="example-observation">{{ example.observation }}</text
              ><text class="example-read">查阅症状资料</text></view
            ></button
          ><view class="example-attribution"
            ><text>{{ example.credit }}</text
            ><view
              ><button hover-class="none" class="example-source" @click="openSource(example)">
                <AppIcon name="external" :size="14" /><text>来源与署名</text></button
              ><button
                hover-class="none"
                class="example-source"
                @click="
                  emit('source', {
                    title: '图片许可：' + example.license,
                    url: example.licenseUrl,
                    date: '',
                  })
                "
              >
                {{ example.license }}
              </button></view
            ></view
          ></view
        ></view
      ></scroll-view
    >
    <text class="examples-credit"
      >示例沿用作者标签；有图示例可查看缩略图，资料卡保留来源与许可。</text
    >
  </view>
</template>
<style scoped>
.disease-examples {
  margin: 28px 0 12px;
}
.examples-title {
  display: block;
  font-size: 22px;
  font-weight: 700;
}
.examples-caption {
  display: block;
  font-size: 12px;
  color: var(--muted);
  margin: 6px 0 16px;
}
.examples-filter-scroll {
  width: 100%;
  white-space: nowrap;
  margin-bottom: 14px;
}
.examples-filters {
  display: flex;
  align-items: center;
  gap: 8px;
}
.examples-filters button {
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  min-height: 44px;
  padding: 6px 12px;
  font-size: 13px;
  color: var(--muted);
  border-bottom: 2px solid transparent;
}
.examples-filters button.active {
  color: var(--navigation-ink, var(--accent));
  border-bottom-color: var(--navigation-ink, var(--accent));
  font-weight: 600;
}
.examples-scroll {
  width: 100%;
  white-space: nowrap;
}
.examples-track {
  display: flex;
  gap: 14px;
  padding-bottom: 12px;
}
.example-card {
  flex: 0 0 210px;
  overflow: hidden;
  border-radius: 12px;
  box-shadow: var(--shadow);
  background: var(--surface);
  white-space: normal;
}
.example-open {
  display: block;
  width: 100%;
  text-align: left;
}
.example-open image {
  width: 100%;
  height: 180px;
  background: var(--elevated);
}
.example-open > view {
  padding: 12px 16px 0;
}
.example-no-image {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--muted);
  font-size: 12px;
}
.example-name {
  display: block;
  font-size: 16px;
  font-weight: 650;
}
.example-observation {
  display: block;
  margin: 6px 0;
  min-height: 40px;
  font-size: 12px;
  color: var(--muted);
  line-height: 1.7;
}
.example-read {
  display: block;
  font-size: 13px;
  color: var(--accent);
}
.example-source {
  display: flex;
  align-items: center;
  gap: 5px;
  min-height: 44px;
  padding: 8px 0;
  color: var(--muted);
  font-size: 12px;
}
.example-attribution {
  padding: 10px 16px 0;
}
.example-attribution > text {
  display: block;
  min-height: 34px;
  font-size: 10px;
  line-height: 1.6;
  color: var(--muted);
}
.example-attribution > view {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.examples-credit {
  display: block;
  color: var(--muted);
  font-size: 11px;
  margin-top: 6px;
}
@media (min-width: 1100px) {
  .example-card {
    flex-basis: 240px;
  }
  .example-open image {
    height: 200px;
  }
}
</style>
