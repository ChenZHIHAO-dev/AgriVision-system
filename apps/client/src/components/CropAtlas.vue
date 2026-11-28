<script setup lang="ts">
import { computed, ref } from 'vue'
import { crops } from '../lib/crops'
import { asset } from '../lib/assets'
import { cropPhotos, type PhotoCredit } from '../lib/cropPhotos'
import type { Source } from '../lib/api'
import AppIcon from './AppIcon.vue'
const props = defineProps<{ title?: string; compact?: boolean }>()
const emit = defineEmits<{ open: [crop: string]; source: [source: Source] }>()
const category = ref('all')
const creditsOpen = ref(false)
const categories = [
  { id: 'all', name: '全部' },
  { id: 'grain', name: '粮油作物' },
  { id: 'vegetable', name: '蔬菜' },
]
const group = (id: string) => (['wheat', 'maize', 'peanut'].includes(id) ? 'grain' : 'vegetable')
const visible = computed(() =>
  crops.filter(
    (crop) =>
      cropPhotos[crop.id] && (category.value === 'all' || category.value === group(crop.id)),
  ),
)
function showSource(credit: PhotoCredit) {
  emit('source', { title: credit.author + ' · ' + credit.license, url: credit.sourceUrl, date: '' })
}
</script>
<template>
  <view class="crop-atlas" :class="{ compact }">
    <view class="atlas-heading">
      <view
        ><text class="atlas-title">{{ title || '作物图鉴' }}</text
        ><text class="atlas-subtitle">从植株到收获，认识作物的真实模样</text></view
      >
      <button hover-class="none" aria-label="查看全部作物资料" @click="emit('open', 'all')">
        <AppIcon name="right" :size="20" />
      </button>
    </view>
    <view v-if="!compact" class="atlas-filters" role="group" aria-label="图鉴分类">
      <button
        hover-class="none"
        v-for="item in categories"
        :key="item.id"
        :aria-pressed="category === item.id"
        :class="{ active: category === item.id }"
        @click="category = item.id"
      >
        {{ item.name }}
      </button>
    </view>
    <scroll-view scroll-x class="atlas-scroll">
      <view class="atlas-track">
        <button
          v-for="item in visible"
          :key="item.id"
          class="atlas-card"
          hover-class="none"
          :aria-label="'查看' + item.name + '病害与种植资料'"
          @click="emit('open', item.id)"
        >
          <view class="atlas-photo-frame"
            ><image
              class="atlas-photo"
              :src="asset(cropPhotos[item.id].collage)"
              mode="aspectFill"
              :aria-label="item.name + '的植株与收获部位实拍照片'"
          /></view>
          <view class="atlas-copy"
            ><text>{{ item.name }}</text
            ><view><text>病害与种植</text><AppIcon name="right" :size="15" /></view
          ></view>
        </button>
      </view>
    </scroll-view>
    <button
      hover-class="none"
      class="atlas-credit-toggle"
      :aria-expanded="creditsOpen"
      @click="creditsOpen = !creditsOpen"
    >
      <text>实拍图片与署名</text><AppIcon :name="creditsOpen ? 'chevron' : 'right'" :size="13" />
    </button>
    <view v-if="creditsOpen" class="atlas-credits">
      <text class="atlas-credit-note"
        >照片经裁剪、缩小和斜切拼接；展示植株与收获部位，不代表同一株或同一品种。</text
      >
      <view v-for="item in visible" :key="item.id" class="atlas-credit-row">
        <text>{{ item.name }}</text>
        <button hover-class="none" @click="showSource(cropPhotos[item.id].plantCredit)">
          <text
            >植株：{{ cropPhotos[item.id].plantCredit.author }} ·
            {{ cropPhotos[item.id].plantCredit.license }}</text
          ><AppIcon name="external" :size="13" />
        </button>
        <button hover-class="none" @click="showSource(cropPhotos[item.id].detailCredit)">
          <text
            >收获部位：{{ cropPhotos[item.id].detailCredit.author }} ·
            {{ cropPhotos[item.id].detailCredit.license }}</text
          ><AppIcon name="external" :size="13" />
        </button>
      </view>
    </view>
  </view>
</template>
<style scoped>
.crop-atlas {
  width: 100%;
  min-width: 0;
  margin: 32px 0 0;
}
.atlas-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}
.atlas-heading > view {
  min-width: 0;
}
.atlas-heading > button {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 44px;
  min-height: 44px;
  flex-shrink: 0;
}
.atlas-title {
  display: block;
  font-size: 22px;
  font-weight: 650;
  line-height: 1.4;
}
.atlas-subtitle {
  display: block;
  margin-top: 5px;
  font-size: 13px;
  color: var(--muted);
}
.atlas-filters {
  display: flex;
  gap: 24px;
  margin-bottom: 14px;
}
.atlas-filters button {
  min-height: 42px;
  padding: 6px 0;
  color: var(--muted);
  border-bottom: 2px solid transparent;
  font-size: 13px;
}
.atlas-filters button.active {
  border-bottom-color: var(--navigation-ink);
  color: var(--navigation-ink);
  font-weight: 600;
}
.atlas-scroll {
  width: 100%;
  white-space: nowrap;
}
.atlas-track {
  display: flex;
  gap: 14px;
  padding: 2px 0 10px;
}
.atlas-card {
  display: block;
  flex: 0 0 210px;
  overflow: hidden;
  background: var(--surface);
  border-radius: 12px;
  text-align: left;
  white-space: normal;
}
.atlas-photo-frame {
  position: relative;
  width: 100%;
  padding-top: 64.2857%;
  overflow: hidden;
  background: var(--subtle);
}
.atlas-photo {
  position: absolute;
  display: block;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
}
.atlas-copy {
  padding: 13px 14px;
}
.atlas-copy > text {
  display: block;
  font-size: 17px;
  font-weight: 600;
}
.atlas-copy > view {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 5px;
  font-size: 12px;
  color: var(--muted);
}
.atlas-credit-toggle {
  display: flex;
  align-items: center;
  gap: 5px;
  color: var(--muted);
  font-size: 11px;
  min-height: 36px;
}
.atlas-credits {
  padding: 12px 16px;
  background: var(--surface);
  border-radius: 10px;
}
.atlas-credit-note {
  display: block;
  color: var(--muted);
  font-size: 11px;
  line-height: 1.7;
  margin-bottom: 12px;
}
.atlas-credit-row {
  padding: 8px 0;
}
.atlas-credit-row > text {
  font-size: 13px;
  font-weight: 600;
}
.atlas-credit-row button {
  display: flex;
  align-items: center;
  gap: 6px;
  width: 100%;
  min-height: 44px;
  text-align: left;
  font-size: 11px;
  color: var(--muted);
  overflow-wrap: anywhere;
}
.atlas-credit-row button > text {
  flex: 1;
  min-width: 0;
}
.compact .atlas-card {
  flex-basis: 190px;
}
.atlas-heading button:active .app-icon,
.atlas-filters button:active {
  transform: scale(0.92);
}
.atlas-card:active :deep(.app-icon) {
  transform: scale(0.9);
}
@media (min-width: 761px) {
  .atlas-track {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
    gap: 16px;
  }
  .atlas-card {
    width: 100%;
    min-width: 0;
  }
  .atlas-title {
    font-size: 24px;
  }
}
@media (prefers-reduced-motion: reduce) {
  .atlas-photo {
    transition: none;
  }
}
</style>
