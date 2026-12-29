<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { request, type KnowledgeCard } from '../lib/api'
import type { CropOption } from '../lib/cropChoice'

const props = defineProps<{ caseId: string; imageId: string; busy: boolean; crops: CropOption[]; expectedRequestId?: string; contextKey?: string }>()
type Diagnosis = 'disease' | 'healthy' | 'other' | 'uncertain'
const diagnosisOptions: { id: Diagnosis; name: string }[] = [
  { id: 'disease', name: '选择病名' },
  { id: 'healthy', name: '健康' },
  { id: 'other', name: '其他' },
  { id: 'uncertain', name: '不确定' },
]
interface FeedbackValues {
  crop: string | null
  diagnosis: Diagnosis
  disease_id: string | null
  note: string
  withdrawn: boolean
}
interface SavedFeedback {
  revision: number
  input: FeedbackValues
  saved_at: string
  training_allowed: false
}
const open = ref(false)
const loading = ref(false)
const saving = ref(false)
const error = ref('')
const saved = ref<SavedFeedback | null>(null)
const requestId = ref('')
const crop = ref('')
const diagnosis = ref<Diagnosis>('uncertain')
const disease = ref('')
const note = ref('')
const consent = ref(false)
const cards = ref<KnowledgeCard[]>([])
const diseases = computed(() => cards.value.filter((card) => card.crop === crop.value))
const savedSummary = computed(() => {
  const value = saved.value
  if (!value || value.input.withdrawn) return value ? '本张纠错已撤回' : ''
  const cropName = props.crops.find((item) => item.id === value.input.crop)?.name || '作物不确定'
  const observation = value.input.diagnosis === 'disease'
    ? cards.value.find((item) => item.id === value.input.disease_id)?.title || '已选择病名'
    : { healthy: '健康', other: '其他', uncertain: '不确定' }[value.input.diagnosis]
  return `${cropName} · ${observation}`
})
const savedTime = computed(() => saved.value ? new Date(saved.value.saved_at).toLocaleString('zh-CN') : '')
let generation = 0
onUnmounted(() => {
  generation++
})
// Every open and photo switch has its own generation. A late read/write cannot
// fill another photo's form or release its loading lock.
watch(
  () => [props.caseId, props.imageId, props.expectedRequestId, props.contextKey],
  () => {
    generation++
    open.value = false
    loading.value = false
    saving.value = false
    saved.value = null
    requestId.value = ''
    crop.value = ''
    diagnosis.value = 'uncertain'
    disease.value = ''
    note.value = ''
    consent.value = false
    error.value = ''
  },
  { flush: 'sync' },
)
watch(crop, () => {
  disease.value = ''
  consent.value = false
  error.value = ''
})

function endpoint() {
  return `/api/cases/${props.caseId}/images/${props.imageId}/feedback`
}
async function show() {
  if (props.busy || saving.value) return
  const current = ++generation
  open.value = true
  loading.value = true
  consent.value = false
  error.value = ''
  try {
    const [result, knowledge] = await Promise.all([
      request<{ feedback: SavedFeedback | null; expected_request_id: string }>(endpoint()),
      request<{ items: KnowledgeCard[] }>('/api/knowledge'),
    ])
    if (current !== generation) return
    if (props.expectedRequestId && result.expected_request_id !== props.expectedRequestId)
      throw new Error('本张预测版本已变化，请重新读取记录后再反馈')
    saved.value = result.feedback
    requestId.value = result.expected_request_id
    cards.value = knowledge.items
    const previous = result.feedback?.input.withdrawn ? null : result.feedback?.input
    crop.value = previous?.crop || ''
    diagnosis.value = previous?.diagnosis || 'uncertain'
    note.value = previous?.note || ''
    // Crop's synchronous reset must not erase the saved disease on reopen.
    await Promise.resolve()
    if (current === generation) disease.value = previous?.disease_id || ''
  } catch (value) {
    if (current === generation)
      error.value = value instanceof Error ? value.message : '暂不能读取纠错记录'
  } finally {
    if (current === generation) loading.value = false
  }
}
async function save(withdrawn = false) {
  if (props.busy || saving.value || loading.value || !requestId.value || (!withdrawn && !consent.value)) return
  if (!withdrawn && diagnosis.value === 'disease' && (!crop.value || !disease.value)) {
    error.value = '请选择对应作物及病名，或选择其他/不确定'
    return
  }
  if (props.expectedRequestId && requestId.value !== props.expectedRequestId) {
    error.value = '本张预测版本已变化，请重新读取记录后再反馈'
    return
  }
  const current = generation
  saving.value = true
  error.value = ''
  const input = {
    submission_id: makeId(),
    expected_request_id: requestId.value,
    expected_revision: saved.value?.revision || 0,
    retain_consent: withdrawn ? false : consent.value,
    crop: withdrawn ? null : crop.value || null,
    diagnosis: withdrawn ? 'uncertain' : diagnosis.value,
    disease_id: !withdrawn && diagnosis.value === 'disease' ? disease.value : null,
    note: withdrawn ? '' : note.value,
    withdrawn,
  }
  try {
    const result = await request<SavedFeedback>(endpoint(), 'POST', input)
    if (current !== generation) return
    saved.value = result
    consent.value = false
    if (withdrawn) { crop.value = ''; diagnosis.value = 'uncertain'; disease.value = ''; note.value = '' }
  } catch (value) {
    if (current === generation)
      error.value = value instanceof Error ? value.message : '保存未确认，请重新读取核对后再试'
  } finally {
    if (current === generation) saving.value = false
  }
}
function close() {
  generation++
  open.value = false
  loading.value = false
  consent.value = false
}
function chooseDiagnosis(value: Diagnosis) {
  diagnosis.value = value
  consent.value = false
  error.value = ''
}
function chooseDisease(value: string) {
  disease.value = value
  consent.value = false
  error.value = ''
}
// Submission IDs provide collision-resistant replay keys; they confer no identity.
function makeId() {
  return 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'.replace(/x/g, () =>
    Math.floor(Math.random() * 16).toString(16),
  )
}
</script>
<template>
  <view class="field-feedback">
    <button class="button quiet full-width" :disabled="busy || saving" @click="show">
      反馈识别错误 / 查看已保存纠错
    </button>
    <text v-if="saved" class="feedback-echo" role="status">{{ savedSummary }} · {{ savedTime }}</text>
    <view v-if="open" class="feedback-form" aria-label="本张照片纠错">
      <text class="feedback-title">本张照片 · 测试员独立纠错</text>
      <text>原预测保留不变，纠错不是专业确诊，不自动进入训练。</text>
      <text v-if="loading" role="status">正在读取本张已保存意见…</text>
      <template v-else>
        <view v-if="saved" class="feedback-saved" role="status">
          <text
            >{{ saved.input.withdrawn ? '已撤回纠错' : '已保存纠错' }} · 第{{
              saved.revision
            }}版</text
          >
          <text>{{ savedSummary }} · {{ savedTime }}</text>
        </view>
        <text>你认为照片中的作物是：</text>
        <view class="feedback-options">
          <button
            v-for="item in crops"
            :key="item.id"
            :disabled="saving || busy"
            :aria-pressed="crop === item.id"
            @click="crop = item.id"
          >
            {{ item.name }}
          </button>
          <button :disabled="saving || busy" :aria-pressed="!crop" @click="crop = ''">
            其他 / 不确定
          </button>
        </view>
        <text>你观察到的状态：</text>
        <view class="feedback-options">
          <button
            v-for="item in diagnosisOptions"
            :key="item.id"
            :disabled="saving || busy"
            :aria-pressed="diagnosis === item.id"
            @click="chooseDiagnosis(item.id)"
          >
            {{ item.name }}
          </button>
        </view>
        <view v-if="diagnosis === 'disease'" class="feedback-options">
          <text v-if="!diseases.length">此作物没有可用病名列表，请选择其他或不确定。</text>
          <button
            v-for="card in diseases"
            :key="card.id"
            :disabled="saving || busy"
            :aria-pressed="disease === card.id"
            @click="chooseDisease(card.id)"
          >
            {{ card.title }}
          </button>
        </view>
        <textarea
          v-model="note"
          :disabled="saving || busy"
          :maxlength="1000"
          placeholder="备注（可选，不填姓名、电话或地点等个人信息）"
          aria-label="纠错备注"
        />
        <button
          role="checkbox"
          :aria-checked="consent"
          :disabled="saving || busy"
          @click="consent = !consent"
        >
          {{ consent ? '☑' : '☐' }} 我同意留存本次纠错，与本张原图及预测版本关联，仅供授权内测复核
        </button>
        <view class="feedback-options">
          <button
            class="button primary"
            :disabled="!consent || loading || saving || busy || !requestId"
            @click="save(false)"
          >
            {{ saving ? '正在保存…' : '保存本张纠错' }}
          </button>
          <button
            v-if="saved && !saved.input.withdrawn"
            class="button quiet"
            :disabled="saving || busy"
            @click="save(true)"
          >
            撤回本张纠错
          </button>
          <button class="button quiet" :disabled="saving" @click="close">收起</button>
        </view>
      </template>
      <text v-if="error" role="alert">{{ error }}</text>
    </view>
  </view>
</template>
<style scoped>
.field-feedback {
  margin: 20px 0;
}
.feedback-form {
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding: 16px;
  border: 1px solid var(--line);
  border-radius: 14px;
  margin-top: 12px;
}
.feedback-form text {
  font-size: 13px;
  line-height: 1.8;
  overflow-wrap: anywhere;
}
.feedback-title {
  font-weight: 650;
}
.feedback-options {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}
.feedback-form button {
  min-height: 44px;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: 10px;
  white-space: normal;
  line-height: 1.5;
}
.feedback-options button[aria-pressed='true'] {
  background: var(--subtle);
  color: var(--ink);
  border-color: var(--accent, #26734d);
}
.feedback-form textarea {
  box-sizing: border-box;
  width: 100%;
  min-height: 90px;
  padding: 12px;
  background: var(--subtle);
  border-radius: 10px;
  color: var(--ink);
}
.feedback-saved {
  display: flex;
  flex-direction: column;
  padding: 10px;
  border-radius: 8px;
  background: var(--subtle);
}
</style>
