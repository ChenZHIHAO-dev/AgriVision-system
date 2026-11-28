<script setup lang="ts">
import { computed, getCurrentInstance, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import type { ImageEvidence } from '../lib/api'
import { detectionBoxes } from '../lib/detectedPhoto'
const props = defineProps<{ src: string; evidence?: ImageEvidence }>()
const frame = ref({ width: 0, height: 0 })
const element = ref<HTMLElement | { $el: HTMLElement }>()
const component = getCurrentInstance()?.proxy
let disposed = false
let observer: ResizeObserver | undefined
const boxes = computed(() => detectionBoxes(frame.value, props.evidence))
function rememberSize(size?: { width: number; height: number } | null) {
  if (!disposed && size) frame.value = { width: size.width, height: size.height }
}
function measure() {
  if (disposed) return
  // #ifdef H5
  const node = element.value && ('$el' in element.value ? element.value.$el : element.value)
  rememberSize(node?.getBoundingClientRect())
  // #endif
  // #ifndef H5
  if (component && uni.createSelectorQuery) {
    uni
      .createSelectorQuery()
      .in(component)
      .select('.detected-photo')
      .boundingClientRect((size) => rememberSize(size as { width: number; height: number } | null))
      .exec()
  }
  // #endif
}
function resize() {
  nextTick(measure)
}
onMounted(() => {
  resize()
  // #ifdef H5
  const node = element.value && ('$el' in element.value ? element.value.$el : element.value)
  if (node && typeof ResizeObserver !== 'undefined') {
    observer = new ResizeObserver(measure)
    observer.observe(node)
  }
  window.addEventListener('resize', resize)
  // #endif
  // #ifndef H5
  uni.onWindowResize?.(resize)
  // #endif
})
onUnmounted(() => {
  disposed = true
  observer?.disconnect()
  // #ifdef H5
  window.removeEventListener('resize', resize)
  // #endif
  // #ifndef H5
  uni.offWindowResize?.(resize)
  // #endif
})
watch(() => [props.src, props.evidence], resize)
</script>
<template>
  <view ref="element" class="detected-photo">
    <image :src="src" mode="aspectFit" @load="resize" />
    <view v-if="boxes.length" class="detection-layer" aria-label="模型标出的疑似病斑位置">
      <view
        v-for="box in boxes"
        :key="box.key"
        class="lesion-box"
        :style="{
          left: box.left + 'px',
          top: box.top + 'px',
          width: box.width + 'px',
          height: box.height + 'px',
        }"
      >
        <text>疑似病斑 · {{ box.name }}</text>
      </view>
    </view>
  </view>
</template>
<style scoped>
.detected-photo {
  position: relative;
  width: 100%;
  height: 100%;
}
.detected-photo > image {
  display: block;
  width: 100%;
  height: 100%;
}
.detection-layer {
  position: absolute;
  inset: 0;
  pointer-events: none;
}
.lesion-box {
  position: absolute;
  box-sizing: border-box;
  border: 1.5px solid var(--navigation-ink);
  border-radius: 3px;
}
.lesion-box > text {
  display: block;
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  width: fit-content;
  box-sizing: border-box;
  font-size: 9px;
  line-height: 16px;
  padding: 0 4px;
  color: var(--ink);
  background: var(--elevated);
  border-radius: 1px;
  text-align: left;
}
</style>
