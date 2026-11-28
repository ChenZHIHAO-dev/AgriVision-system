<script setup lang="ts">
import AppIcon from './AppIcon.vue'
import AppearanceSwitch from './AppearanceSwitch.vue'
import ChatTitle from './ChatTitle.vue'

defineProps<{
  showAppearance?: boolean
  title: string
  page: string
  compact?: boolean
  chat: boolean
  backLabel: string
  safeTop: number
  chatOptionsOpen: boolean
  historyOpen: boolean
  search?: string
}>()
const emit = defineEmits<{
  home: []
  back: []
  history: []
  options: []
  search: [value: string]
}>()

function updateSearch(event: unknown) {
  const value = event as { detail?: { value?: string }; target?: { value?: string } }
  emit('search', value.detail?.value ?? value.target?.value ?? '')
}
</script>

<template>
  <view class="mobile-header" :style="{ paddingTop: safeTop ? safeTop + 'px' : undefined }">
    <view
      class="mobile-primary"
      :class="{ 'has-search': search !== undefined, 'compact-primary': compact }"
    >
      <view class="mobile-leading">
        <button
          hover-class="none"
          v-if="chat || ['settings', 'history', 'knowledge'].includes(page)"
          class="mobile-header-action"
          :aria-label="
            chat || page === 'knowledge' ? backLabel : page === 'history' ? '返回诊断' : '返回我的'
          "
          @click="emit('back')"
        >
          <AppIcon name="back" :size="21" />
        </button>
        <button
          hover-class="none"
          v-if="chat || compact"
          class="mobile-header-action"
          aria-label="打开历史记录"
          :aria-expanded="historyOpen"
          @click="emit('history')"
        >
          <AppIcon :name="chat ? 'history' : 'menu'" :size="21" />
        </button>
      </view>
      <view v-if="search !== undefined" class="mobile-header-search">
        <AppIcon name="search" :size="17" />
        <input
          :value="search"
          :adjust-position="false"
          aria-label="搜索历史记录"
          inputmode="search"
          placeholder="搜索作物、问题或备注"
          confirm-type="search"
          @input="updateSearch"
        />
        <button
          hover-class="none"
          v-if="search"
          class="mobile-header-action clear-search"
          aria-label="清除搜索"
          @click="emit('search', '')"
        >
          <AppIcon name="close" :size="16" />
        </button>
      </view>
      <view v-else class="mobile-center">
        <ChatTitle v-if="chat" :title="title" :expanded="chatOptionsOpen" @open="emit('options')" />
        <button
          hover-class="none"
          v-else-if="compact"
          class="header-brand-mark"
          aria-label="宛田观叶，返回首页"
          @click="emit('home')"
        >
          <AppIcon name="leaf" :size="22" tone="green" /><text>宛田观叶</text>
        </button>
        <text v-else class="mobile-title" role="heading" aria-level="1">{{ title }}</text>
      </view>
      <AppearanceSwitch v-if="showAppearance" />
      <view v-if="search === undefined && !compact" class="mobile-trailing" aria-hidden="true" />
    </view>
  </view>
</template>

<style scoped>
.header-brand-mark {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  height: 44px;
  font-family: var(--brand-font);
  font-size: 18px;
  font-weight: 500;
  letter-spacing: 0.04em;
}
.mobile-header {
  display: block;
  flex: 0 0 auto;
  padding-top: env(safe-area-inset-top, 0px);
  background: var(--bg);
  position: relative;
  z-index: 45;
}
.mobile-primary {
  display: flex;
  align-items: center;
  min-height: 54px;
  padding: 0 8px;
  border-bottom: 0;
}
.compact-primary {
  min-height: 48px;
  border-bottom: 0;
}
.compact-primary .mobile-leading {
  flex-basis: 44px;
}
.compact-primary .mobile-center {
  justify-content: flex-start;
  padding-left: 4px;
}
.compact-primary .mobile-title {
  font-size: 16px;
}
.mobile-leading,
.mobile-trailing {
  display: flex;
  flex: 0 0 88px;
}
.has-search .mobile-leading {
  flex-basis: 44px;
}
.mobile-header-action {
  display: grid;
  place-items: center;
  flex: 0 0 44px;
  width: 44px;
  height: 44px;
  border-radius: 12px;
}
.mobile-header-action[aria-expanded='true'] {
  color: var(--navigation-ink);
}
.mobile-header-action:active :deep(.app-icon) {
  transform: scale(0.9);
}
.mobile-center {
  display: flex;
  justify-content: center;
  flex: 1;
  min-width: 0;
}
.mobile-title {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 16px;
  font-weight: 650;
}
.mobile-header-search {
  display: flex;
  align-items: center;
  flex: 1;
  min-width: 0;
  height: 44px;
  gap: 8px;
  padding: 0 4px 0 11px;
  margin: 0 4px;
  border-radius: 12px;
  background: var(--subtle);
}
.mobile-header-search input {
  flex: 1;
  min-width: 0;
  min-height: 32px;
  font-size: 16px;
}
.clear-search {
  width: 44px;
}
</style>
