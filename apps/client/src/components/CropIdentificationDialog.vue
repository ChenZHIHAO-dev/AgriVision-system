<script setup lang="ts">
import { computed, ref } from 'vue'
import UiDialog from './UiDialog.vue'
import AppIcon from './AppIcon.vue'
import { crops, diseaseModelReady } from '../lib/crops'
import type { Crop, CropIdentification, Meta } from '../lib/api'

const props = defineProps<{
  ready: boolean
  diagnosisModels: Meta['models']
  desktopWeb: boolean
  busy: boolean
  photo: string
  result: CropIdentification | null
  error: string
}>()
const emit = defineEmits<{
  close: []
  photo: [source: 'album' | 'camera']
  select: [crop: Crop]
}>()

const accepted = computed(() =>
  props.result?.status === 'recognized'
    ? props.result.candidates.find((item) => item.id === props.result?.crop_id)
    : undefined,
)
const supportedCrop = computed(() => crops.find((item) => item.id === accepted.value?.id))
const diagnosisReady = computed(() =>
  diseaseModelReady(props.diagnosisModels, supportedCrop.value?.id),
)
function chooseDiagnosisCrop(crop: Crop) {
  if (!props.busy && diseaseModelReady(props.diagnosisModels, crop)) emit('select', crop)
}
const manualOpen = ref(false)
const status = computed(() => {
  if (props.busy) return '正在识别作物…'
  if (props.error) return props.error
  if (!props.ready || props.result?.status === 'model_unavailable')
    return '作物识别模型尚未开放。你可以手动选择作物。'
  if (props.result?.status === 'service_error') return '作物识别暂时不可用，请重试或手动选择。'
  if (props.result?.status === 'needs_retake')
    return '照片不够清晰，可在光线充足处拍近一些，或换个角度补充整株特征。'
  if (accepted.value && !diagnosisReady.value && ['carrot', 'radish'].includes(accepted.value.id))
    return '叶片也可拍，保留完整叶形，必要时补拍叶背或整株。仅凭叶片不能确认根皮颜色或品种。该作物病害模型暂未接入，可先文字提问。'
  if (accepted.value && !diagnosisReady.value) return '此作物目前仅可查看作物识别结果。'
  if (accepted.value) return '确认作物后，再拍摄异常部位识别症状。'
  if (props.result?.status === 'uncertain')
    return '暂未确认作物，可换角度补拍清晰近照，或直接手动选择。'
  return '叶片、整株或果实都可以拍。保留完整主体与清晰纹理，每张只拍一种作物。'
})
</script>

<template>
  <UiDialog
    title="识别作物"
    subtitle="可拍叶片、整株或果实识别种类；每张只拍一种作物。"
    @close="emit('close')"
  >
    <image v-if="photo" class="crop-lookup-photo" :src="photo" mode="aspectFit" />
    <text v-if="accepted" class="crop-lookup-name">可能是{{ accepted.name }}</text>
    <text v-if="result?.experimental" class="crop-lookup-status">
      测试模型结果，仅供参考；请先确认作物。
    </text>
    <text class="crop-lookup-status" role="status">{{ status }}</text>
    <text v-for="issue in result?.quality_issues || []" :key="issue" class="crop-lookup-status">
      {{ issue }}
    </text>
    <view
      v-if="['recognized', 'uncertain'].includes(result?.status || '') && result?.candidates.length"
      class="crop-lookup-candidates"
    >
      <text v-for="item in result.candidates" :key="item.id">
        {{ item.name }} {{ Math.round(item.score * 100) }}%
      </text>
    </view>
    <text v-if="result?.candidates.length" class="crop-lookup-status">
      百分比为模型候选分数，不代表实际识别正确率。
    </text>
    <view v-if="ready" class="crop-lookup-actions">
      <button
        v-if="!desktopWeb"
        class="button secondary"
        :disabled="busy"
        @click="emit('photo', 'camera')"
      >
        <AppIcon name="camera" :size="18" />拍照识别
      </button>
      <button class="button secondary" :disabled="busy" @click="emit('photo', 'album')">
        <AppIcon name="upload" :size="18" />{{ desktopWeb ? '上传作物照片' : '从相册上传' }}
      </button>
    </view>
    <view v-if="!busy" class="crop-lookup-manual">
      <button
        v-if="supportedCrop && diagnosisReady"
        class="button primary full-width"
        @click="chooseDiagnosisCrop(supportedCrop.id)"
      >
        使用{{ supportedCrop.name }}进入症状识别
      </button>
      <button
        class="crop-manual-toggle"
        :aria-expanded="manualOpen"
        @click="manualOpen = !manualOpen"
      >
        {{ accepted ? '更正作物' : '手动选择作物' }}<AppIcon name="chevron" :size="16" />
      </button>
      <scroll-view v-if="manualOpen" scroll-x class="manual-scroll"
        ><view class="manual-track">
          <button
            v-for="item in crops"
            :key="item.id"
            class="button quiet"
            :disabled="!diseaseModelReady(diagnosisModels, item.id)"
            @click="chooseDiagnosisCrop(item.id)"
          >
            <AppIcon :name="item.id" :size="20" />{{ item.name }}
            <text v-if="!diseaseModelReady(diagnosisModels, item.id)" class="manual-model-state"
              >未接入</text
            >
          </button>
        </view></scroll-view
      >
    </view>
  </UiDialog>
</template>

<style scoped>
.crop-lookup-photo {
  width: 100%;
  height: 160px;
  border-radius: 14px;
  background: var(--subtle);
  margin-bottom: 12px;
}
.crop-lookup-name,
.crop-lookup-status {
  display: block;
}
.crop-lookup-name {
  color: var(--ink);
  font-size: 17px;
  font-weight: 650;
}
.crop-lookup-status {
  margin-top: 6px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.6;
}
.crop-lookup-manual,
.crop-lookup-actions,
.crop-lookup-candidates {
  margin-top: 12px;
}
.crop-lookup-actions,
.crop-lookup-candidates {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.crop-lookup-actions .button {
  min-height: 44px;
}
.crop-lookup-candidates text {
  border-radius: 8px;
  padding: 3px 9px;
  background: var(--subtle);
  color: var(--ink);
  font-size: 12px;
}
</style>

<style scoped>
.crop-manual-toggle {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  min-height: 44px;
  font-size: 14px;
}
.manual-scroll {
  width: 100%;
  white-space: nowrap;
}
.manual-track {
  display: flex;
  gap: 8px;
  padding: 8px 0;
}
.manual-track .button {
  flex: 0 0 auto;
}
.crop-lookup-actions .button {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  flex: 1;
}
</style>

<style scoped>
.manual-model-state {
  font-size: 12px;
  color: var(--muted);
}
.manual-track .button[disabled] {
  opacity: 0.6;
  cursor: not-allowed;
}
</style>
