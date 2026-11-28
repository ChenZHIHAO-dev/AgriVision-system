<script setup lang="ts">
import { computed, ref } from 'vue'
import { asset } from '../lib/assets'
import { crops } from '../lib/crops'
import { resolvedTheme } from '../lib/theme'
const props = withDefaults(
  defineProps<{
    name: string
    size?: number
    filled?: boolean
    white?: boolean
    tone?: 'default' | 'white' | 'green' | 'amber' | 'teal'
  }>(),
  { size: 22, white: false, tone: 'default' },
)
const requestedSource = computed(() => {
  // 小尺寸作物图标复用原创透明底插画，保持轮廓可辨；大幅图鉴另用真实照片。
  const crop = crops.find((crop) => crop.id === props.name)
  if (crop) return asset(crop.illustration)
  const name = props.name
  if (props.filled) {
    const tone =
      props.tone === 'white'
        ? 'white'
        : props.tone === 'default'
          ? resolvedTheme.value
          : props.tone + '-' + resolvedTheme.value
    return asset('icons/solid/' + name + '-' + tone + '.png')
  }
  if (['green', 'amber', 'teal'].includes(props.tone)) {
    return asset('icons/ui/' + name + '-' + props.tone + '-' + resolvedTheme.value + '.png')
  }
  const tone =
    props.tone === 'white'
      ? 'white'
      : props.white
        ? resolvedTheme.value === 'dark'
          ? 'inverse'
          : 'white'
        : resolvedTheme.value
  return asset('icons/ui/' + name + '-' + tone + '.png')
})
const failedSource = ref('')
const source = computed(() =>
  failedSource.value === requestedSource.value
    ? asset(
        'icons/ui/leaf-' +
          (props.tone === 'white' || props.white ? 'white' : resolvedTheme.value) +
          '.png',
      )
    : requestedSource.value,
)
function useFallback() {
  failedSource.value = requestedSource.value
}
</script>
<template>
  <!-- #ifdef H5 -->
  <img
    :key="source"
    :src="source"
    @error="useFallback"
    :width="size"
    :height="size"
    class="app-icon"
    alt=""
    aria-hidden="true"
    draggable="false"
  />
  <!-- #endif -->
  <!-- #ifndef H5 -->
  <!-- A keyed native node prevents the previous bitmap from surviving a theme change. -->
  <image
    v-for="url in [source]"
    :key="url"
    :src="url"
    @error="useFallback"
    :style="{ width: size + 'px', height: size + 'px' }"
    mode="aspectFit"
    class="app-icon"
    aria-hidden="true"
    :draggable="false"
  />
  <!-- #endif -->
</template>
<style scoped>
.app-icon {
  display: inline-block;
  flex-shrink: 0;
  vertical-align: middle;
  object-fit: contain;
}
</style>
