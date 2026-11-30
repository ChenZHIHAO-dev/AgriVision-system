<script setup lang="ts">
import AppIcon from './AppIcon.vue'
const props = defineProps<{ active: string; keyboardOpen?: boolean; busy?: boolean }>()
const emit = defineEmits<{
  navigate: [value: 'home' | 'identify' | 'profile']
  capture: []
  consult: []
}>()
const items = [
  { id: 'home', icon: 'home', label: '首页' },
  { id: 'identify', icon: 'shield', label: '诊断' },
  { id: 'capture', icon: 'camera', label: '拍照' },
  { id: 'chat', icon: 'chat', label: 'AI 对话' },
  { id: 'profile', icon: 'user', label: '我的' },
] as const
function selected(id: string) {
  if (id === 'home') return ['home', 'knowledge'].includes(props.active)
  if (id === 'profile') return ['profile', 'settings'].includes(props.active)
  if (id === 'identify') return ['identify', 'history'].includes(props.active)
  if (id === 'chat') return props.active === 'assistant'
  return false
}
function activate(id: (typeof items)[number]['id']) {
  if (props.keyboardOpen) return
  if (id === 'capture') {
    if (!props.busy) emit('capture')
    return
  }
  if (id === 'chat') {
    emit('consult')
    return
  }
  emit('navigate', id)
}
</script>
<template>
  <view
    class="av-dock"
    :class="{ 'keyboard-hidden': keyboardOpen }"
    :aria-hidden="keyboardOpen"
    :inert="keyboardOpen || undefined"
    role="navigation"
    aria-label="主页面导航"
  >
    <view class="dock-tabs">
      <button
        v-for="item in items"
        :key="item.id"
        class="dock-tab"
        :class="[{ active: selected(item.id) }, 'dock-' + item.id]"
        :aria-label="item.id === 'capture' ? '拍照识别作物' : item.label"
        :aria-current="selected(item.id) ? 'page' : undefined"
        :disabled="keyboardOpen || (item.id === 'capture' && busy)"
        hover-class="dock-pressed"
        @click="activate(item.id)"
      >
        <view class="dock-icon" :class="{ 'camera-core': item.id === 'capture' }"
          ><AppIcon
            :name="item.icon"
            filled
            :size="item.id === 'capture' ? 34 : 24"
            :tone="item.id === 'capture' ? 'white' : selected(item.id) ? 'green' : 'default'"
        /></view>
        <text v-if="item.id !== 'capture'">{{ item.label }}</text>
      </button>
    </view>
  </view>
</template>
<style scoped>
.av-dock {
  position: relative;
  flex-shrink: 0;
  padding: 0 8px calc(12px + var(--mobile-safe-bottom, env(safe-area-inset-bottom, 0px)));
  background: var(--surface);
  box-shadow: 0 -6px 22px #00000006;
  z-index: 35;
}
.dock-tabs {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  align-items: end;
  max-width: 620px;
  margin: auto;
}
.dock-tab {
  min-width: 0;
  width: 100%;
  height: 64px;
  padding: 9px 0 3px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 3px;
  color: var(--muted);
  font-size: 11px;
  line-height: 18px;
  touch-action: manipulation;
  overflow: visible;
}
.dock-icon {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 28px;
  width: 32px;
}
.dock-tab.active {
  color: var(--navigation-ink);
  font-weight: 600;
}
.dock-tab.dock-capture {
  position: relative;
  height: 76px;
  padding: 0;
  margin-top: -20px;
  align-self: start;
}
.camera-core {
  position: absolute;
  top: 0;
  width: 76px;
  height: 76px;
  border-radius: 50%;
  background: var(--capture-fill);
  border: 8px solid var(--surface);
  box-shadow: 0 -3px 10px #00000004;
}

.dock-tab.dock-pressed .dock-icon {
  transform: scale(0.88);
}
.keyboard-hidden {
  /* #ifdef H5 */
  visibility: hidden;
  /* #endif */
  /* #ifndef H5 */
  display: none;
  /* #endif */
}
@media (max-width: 340px) {
  .camera-core {
    width: 70px;
    height: 70px;
    border-width: 7px;
  }
}
</style>
