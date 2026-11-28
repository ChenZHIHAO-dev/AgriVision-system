<script setup lang="ts">
import AppIcon from './AppIcon.vue'
import CropAtlas from './CropAtlas.vue'
import KnowledgeLibrary from './KnowledgeLibrary.vue'
import { ref } from 'vue'
import type { KnowledgeCard, Source } from '../lib/api'
defineProps<{ cards: KnowledgeCard[]; section: 'resources' | 'news'; mobile?: boolean }>()
const emit = defineEmits<{
  consult: []
  'update:section': [value: 'resources' | 'news']
  capture: []
  diagnose: []
  library: [crop: string]
  card: [value: KnowledgeCard]
  source: [value: Source]
}>()
const tipsOpen = ref(false)
function search() {
  emit('library', 'all')
}
</script>
<template>
  <scroll-view class="dashboard-scroll" :class="{ 'dashboard-mobile-scroll': mobile }" scroll-y>
    <view class="dashboard">
      <button hover-class="none" class="home-library-search" @click="search">
        <AppIcon name="search" :size="20" /><text>查找作物、病害与种植知识</text
        ><AppIcon name="right" :size="16" />
      </button>
      <button
        hover-class="none"
        class="home-guide-banner"
        :aria-expanded="tipsOpen"
        @click="tipsOpen = !tipsOpen"
      >
        <AppIcon name="camera" :size="28" tone="green" filled />
        <view><text>拍清楚，才能看得更明白</text><text>整株特征 · 病斑近照 · 自然光线</text></view>
        <AppIcon :name="tipsOpen ? 'chevron' : 'right'" :size="18" />
      </button>
      <view v-if="tipsOpen" class="home-guide-detail"
        ><text
          >先拍一张能看清作物特征的照片。诊断时靠近异常部位，轻点屏幕对焦；避开逆光、手指遮挡和多片叶子重叠。识别后可以继续补充叶背或整株照片。</text
        ><button hover-class="none" @click="emit('capture')">
          去拍一张<AppIcon name="right" :size="16" /></button
      ></view>
      <view class="dashboard-actions">
        <button hover-class="none" class="home-action action-capture" @click="emit('capture')">
          <view class="action-icon"><AppIcon name="camera" :size="32" filled tone="green" /></view
          ><text>识别作物</text>
        </button>
        <button hover-class="none" class="home-action action-diagnose" @click="emit('diagnose')">
          <view class="action-icon"><AppIcon name="shield" :size="32" filled tone="amber" /></view
          ><text>作物诊断</text>
        </button>
        <button hover-class="none" class="home-action action-consult" @click="emit('consult')">
          <view class="action-icon"><AppIcon name="chat" :size="32" filled tone="teal" /></view
          ><text>AI 对话</text>
        </button>
      </view>
      <CropAtlas @open="emit('library', $event)" @source="emit('source', $event)" />
      <view class="knowledge-section">
        <view class="home-section-heading"
          ><text>田间知识</text
          ><button hover-class="none" @click="emit('library', 'all')">
            全部资料<AppIcon name="right" :size="16" /></button
        ></view>
        <view class="dashboard-tabs" role="tablist" aria-label="首页栏目"
          ><button
            hover-class="none"
            role="tab"
            :aria-selected="section === 'resources'"
            :class="{ active: section === 'resources' }"
            @click="emit('update:section', 'resources')"
          >
            种植与植保</button
          ><button
            hover-class="none"
            role="tab"
            :aria-selected="section === 'news'"
            :class="{ active: section === 'news' }"
            @click="emit('update:section', 'news')"
          >
            农业资讯
          </button></view
        >
        <KnowledgeLibrary
          embedded
          :section="section === 'news' ? 'news' : 'library'"
          :cards="cards"
          @open="emit('card', $event)"
          @source="emit('source', $event)"
        />
      </view>
    </view>
  </scroll-view>
</template>
<style>
/* #ifdef MP-WEIXIN */
:host {
  display: block;
  flex: 1 1 auto;
  width: 100%;
  min-width: 0;
  min-height: 0;
}
/* #endif */
</style>
<style scoped>
.dashboard-scroll {
  width: 100%;
  flex: 1;
  min-height: 0;
  min-width: 0;
  height: 100%;
}
.dashboard {
  width: 100%;
  max-width: 1512px;
  padding: 24px 32px 40px;
  margin: 0 auto;
}
.dashboard-mobile-scroll .dashboard {
  padding: 10px 16px 32px;
}
.home-library-search {
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  min-height: 46px;
  margin: 0 0 16px;
  padding: 10px 16px;
  background: var(--surface);
  border: 1px solid var(--control-line);
  border-radius: 28px;
  color: var(--muted);
  text-align: left;
  font-size: 14px;
}
.home-library-search text {
  flex: 1;
}
.home-guide-banner {
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  padding: 16px;
  background: var(--warning-soft);
  border-radius: 12px;
  text-align: left;
}
.home-guide-banner > view {
  flex: 1;
  min-width: 0;
}
.home-guide-banner text {
  display: block;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.5;
}
.home-guide-banner text + text {
  font-size: 12px;
  font-weight: 400;
  color: var(--muted);
  margin-top: 4px;
}
.home-guide-detail {
  background: var(--surface);
  padding: 16px;
  margin-top: 8px;
  border-radius: 12px;
  font-size: 13px;
  color: var(--muted);
}
.home-guide-detail button {
  display: flex;
  align-items: center;
  gap: 5px;
  min-height: 44px;
  color: var(--navigation-ink);
}
.dashboard-actions {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin-top: 20px;
}
.home-action {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  min-height: 120px;
  padding: 16px 6px;
  border-radius: 12px;
  background: var(--surface);
  box-shadow: var(--shadow);
}
.action-icon {
  height: 38px;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 5px;
}
.home-action > text {
  font-size: 15px;
  font-weight: 500;
}
.knowledge-section {
  margin: 28px -16px 0;
  padding: 24px 16px 4px;
  background: var(--elevated);
}
.home-section-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.home-section-heading > text {
  font-size: 22px;
  font-weight: 700;
}
.home-section-heading button {
  display: flex;
  align-items: center;
  gap: 4px;
  min-height: 44px;
  color: var(--muted);
  font-size: 13px;
}
.dashboard-tabs {
  display: flex;
  gap: 24px;
  margin: 8px 0 16px;
}
.dashboard-tabs button {
  min-height: 44px;
  font-size: 14px;
  color: var(--muted);
  border-bottom: 3px solid transparent;
}
.dashboard-tabs button.active {
  color: var(--navigation-ink);
  border-bottom-color: var(--capture-fill);
  font-weight: 600;
}
@media (max-width: 360px) {
  .dashboard-actions {
    gap: 8px;
  }
  .home-action > text {
    font-size: 14px;
  }
  .home-guide-banner {
    padding: 14px 12px;
    gap: 8px;
  }
  .home-guide-banner text {
    font-size: 14px;
  }
}

@media (min-width: 761px) {
  .dashboard {
    padding: 24px 32px 40px;
  }
  .dashboard-actions {
    grid-template-columns: repeat(3, minmax(0, 224px));
    justify-content: center;
    gap: 18px;
  }
  .home-action {
    height: 132px;
    min-height: 132px;
    gap: 10px;
    padding: 20px 16px;
  }
  .home-action > text {
    font-size: 17px;
    font-weight: 500;
  }
  .action-icon {
    height: 36px;
    margin-bottom: 0;
  }
  .knowledge-section {
    max-width: 1320px;
    margin-inline: auto;
    padding-inline: 0;
    background: transparent;
  }
  .knowledge-section :deep(.library-items.grid) {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
  }
  .knowledge-section :deep(.library-card) {
    flex: 1 1 248px;
    max-width: 320px;
    width: auto;
  }
}
.home-action .action-icon {
  transition: transform 0.16s ease;
}
.home-action:active .action-icon {
  transform: scale(0.9);
}
@media (prefers-reduced-motion: reduce) {
  .home-action .action-icon {
    transition: none;
  }
}
</style>
