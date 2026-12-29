<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import AppIcon from './AppIcon.vue'
import RecognitionSummary from './RecognitionSummary.vue'
import DetectedPhoto from './DetectedPhoto.vue'
import ContentReference from './ContentReference.vue'
import FieldFeedback from './FieldFeedback.vue'
import type { AdminTrialCrop, CaseRecord, KnowledgeCard, RecognitionReceipt, Source } from '../lib/api'
import { imageUrl } from '../lib/api'
import { dateLabel, statusLabel } from '../lib/options'
import { filterCropOptions, leafConfirmationApplies, type CropOption } from '../lib/cropChoice'
import { recognitionGuidance } from '../lib/recognitionGuidance'
import { adminLeafApplies, latestImagePrediction, lowConfidenceReference } from '../lib/adminFieldTrial'
const props = defineProps<{
  record: CaseRecord
  receipt?: RecognitionReceipt
  busy: boolean
  cropOptions?: CropOption[]
  ownerManualTrial?: boolean
  manualTrialCrops?: { id: string; name: string }[]
  // 仅本机 live 模式的管理员试用：器官检查未经认证时可勾选“这是清晰的叶片照片”。
  leafConfirmation?: boolean
  adminTrialCrops?: AdminTrialCrop[]
  feedbackContext?: string
  knowledgeCards?: KnowledgeCard[]
  // 作物确认或纠正提交后、收到回应前显示的文字；此时旧结果不显示。
  pending?: string
  visionAvailable?: boolean
  fieldTrial?: boolean
  legacyApi?: boolean
}>()
const emit = defineEmits<{
  photo: [id?: string]
  source: [source: Source]
  edit: []
  retry: []
  'confirm-crop': [imageId: string, cropId: string, manualTrial?: boolean, leafConfirmed?: boolean]
  scope: []
  vision: [imageId: string]
  back: []
  consult: []
}>()
const details = ref(false)
const selectedPhoto = ref('')
const selectedIndex = computed(() =>
  Math.max(
    0,
    props.record.images.findIndex((image) => image.id === photoEvidence.value?.image_id),
  ),
)
const visionConsent = ref(false)
const correctingCrop = ref(false)
const cropQuery = ref('')
const cropLeafConfirmed = ref(false)
// 列表里当前选中的作物。叶片确认只与“当前照片的 ID + 这个作物 ID”绑定。
const draftCrop = ref('')
const draftCropName = computed(
  () => props.cropOptions?.find((item) => item.id === draftCrop.value)?.name || '',
)
// 只有带就绪试用专家的作物才会带叶片确认标记；其余作物不带，避免误报专家未就绪。
const leafTrialCrops = computed(
  () => new Set([...(props.manualTrialCrops || []).map((item) => item.id), ...(props.adminTrialCrops || []).map((item) => item.crop)]),
)
const percent = (value?: number | null) =>
  value === undefined || value === null ? '' : Math.round(value * 100) + '%'
// 作物可信、等待用户确认；排名靠前的作物不会被自动提交。
const confirmingCrop = computed(
  () => photoEvidence.value?.status === 'awaiting_crop_confirmation' && !!routing.value?.crop_id,
)
const choosingCrop = computed(
  () =>
    photoEvidence.value?.status === 'needs_crop_confirmation' &&
    !!routing.value?.crop_candidates.length,
)
const cropChoices = computed(() => filterCropOptions(props.cropOptions || [], cropQuery.value))
const leafConfirmationAllowed = computed(() => {
  const photo = props.record.images.find((item) => item.id === photoEvidence.value?.image_id)
  return (
    !!photo &&
    photo.quality?.issues?.length === 0 &&
    ((!!props.adminTrialCrops?.length && adminLeafApplies(photoEvidence.value)) ||
      (!!props.leafConfirmation && leafConfirmationApplies(routing.value)))
  )
})
// 作物不可信时直接给出可搜索的列表，不默认提交排在前面的作物。
const cropListOpen = computed(
  () => correctingCrop.value || leafConfirmationAllowed.value || choosingCrop.value || (props.fieldTrial && confirmingCrop.value),
)
const manualTrialOpen = ref(false)
const leafConfirmed = ref(false)
const photoEvidence = computed(() => {
  const id = props.record.images.some((image) => image.id === selectedPhoto.value)
    ? selectedPhoto.value
    : props.record.images[props.record.images.length - 1]?.id
  return (props.receipt || props.record.recognition)?.image_results?.find(
    (image) => image.image_id === id,
  )
})
const routing = computed(() => photoEvidence.value?.routing)
const latestVersion = computed(() => latestImagePrediction(props.record, photoEvidence.value?.image_id))
const lowReference = computed(() => props.legacyApi ? null : lowConfidenceReference(
  props.record, photoEvidence.value?.image_id, props.adminTrialCrops || [],
))
const adminDeclaration = computed(() => !!props.adminTrialCrops?.length)
const declarationRequired = computed(() => adminDeclaration.value && leafConfirmationAllowed.value &&
  (props.adminTrialCrops || []).some(item => item.crop === draftCrop.value))

const manualTrialAllowed = computed(() => {
  if (!props.ownerManualTrial || props.record.is_demo || !props.manualTrialCrops?.length)
    return false
  const photo = props.record.images.find((item) => item.id === photoEvidence.value?.image_id)
  return (
    !!photo &&
    photo.quality?.issues?.length === 0 &&
    photoEvidence.value?.quality_issues?.length === 0
  )
})
// 记录里识别结果的次数。发送对话消息只会更新记录的更新时间，不改变它，所以下面的重置以它为准。
// 每个监听都按各个来源的值比较，换成新的记录对象本身不会触发重置。
const resultCount = computed(() => props.record.versions?.length ?? 0)
// Consent belongs to this case/photo/confirmation version, including withdrawal.
watch(
  () =>
    JSON.stringify([
      props.visionAvailable,
      props.record.id,
      photoEvidence.value?.image_id,
      props.record.crop,
      props.record.versions,
      photoEvidence.value?.routing,
    ]),
  () => {
    visionConsent.value = false
  },
  { flush: 'sync' },
)
watch([() => props.record.id, () => photoEvidence.value?.image_id, manualTrialAllowed], () => {
  manualTrialOpen.value = false
  leafConfirmed.value = false
})
// 叶片确认只对当前这张照片和选中的作物有效；换照片、换作物或结果更新后要重新勾选。
watch([() => props.record.id, () => photoEvidence.value?.image_id, resultCount,
  () => JSON.stringify(props.adminTrialCrops)], () => {
  cropLeafConfirmed.value = false
  draftCrop.value = ''
})
// 切换记录或识别结果更新后，纠正面板和搜索词回到初始状态。
watch([() => props.record.id, resultCount], () => {
  correctingCrop.value = false
  cropQuery.value = ''
})
watch(
  () => props.record.id,
  () => {
    selectedPhoto.value = ''
  },
)
function selectPhoto(id: string) {
  if (props.busy) return
  selectedPhoto.value = id
  correctingCrop.value = false
  cropQuery.value = ''
  visionConsent.value = false
}
function sendVision() {
  const imageId = photoEvidence.value?.image_id
  if (
    props.legacyApi || !imageId ||
    props.busy ||
    !visionConsent.value ||
    !props.visionAvailable ||
    props.record.is_demo
  )
    return
  visionConsent.value = false
  emit('vision', imageId)
}
function confirmCrop(id: string, leafConfirmed = false) {
  if (props.legacyApi) return
  const imageId = photoEvidence.value?.image_id
  if (imageId && !props.busy) emit('confirm-crop', imageId, id, undefined, leafConfirmed)
}
// 选择作物：不提供叶片确认的作物立即提交；提供时先选中，勾选叶片确认后再确认。
function pickCrop(id: string) {
  if (props.busy) return
  if (!leafConfirmationAllowed.value || !leafTrialCrops.value.has(id)) {
    confirmCrop(id)
    return
  }
  if (draftCrop.value !== id) {
    // 勾选属于上一个作物，换作物后立即失效。
    draftCrop.value = id
    cropLeafConfirmed.value = false
    return
  }
  if (declarationRequired.value && !cropLeafConfirmed.value) return
  confirmCrop(id, cropLeafConfirmed.value)
}
function confirmDraft() {
  if (draftCrop.value && !props.busy && (!declarationRequired.value || cropLeafConfirmed.value))
    confirmCrop(draftCrop.value, cropLeafConfirmed.value)
}
function toggleCropCorrection() {
  correctingCrop.value = !correctingCrop.value
  cropQuery.value = ''
  manualTrialOpen.value = false
  cropLeafConfirmed.value = false
  draftCrop.value = ''
}
function toggleManualTrial() {
  manualTrialOpen.value = !manualTrialOpen.value
  correctingCrop.value = false
  leafConfirmed.value = false
}
function confirmManualTrial(id: string) {
  const imageId = photoEvidence.value?.image_id
  if (
    imageId &&
    !props.busy &&
    manualTrialAllowed.value &&
    leafConfirmed.value &&
    props.manualTrialCrops?.some((item) => item.id === id)
  ) {
    emit('confirm-crop', imageId, id, true)
    manualTrialOpen.value = false
    leafConfirmed.value = false
  }
}
const score = computed(() =>
  photoEvidence.value?.status === 'identified' && photoEvidence.value.candidates.length
    ? photoEvidence.value.candidates[0].score
    : null,
)
const retryable = computed(
  () =>
    props.receipt &&
    ['service_error', 'mixed_model_versions', 'model_unavailable'].includes(props.receipt.outcome),
)
const guidance = computed(() => recognitionGuidance(photoEvidence.value))
// Case advice may still describe a different image while this image awaits confirmation.
// Disease-specific case text and citations are usable only for an identified matching result.
const currentAdvice = computed(() => {
  const photo = photoEvidence.value
  const matchingResult = photo?.status === 'identified' &&
    (props.record.images.length === 1 ||
      (!!photo.disease_id && photo.disease_id === props.record.disease_id && props.record.status === 'identified'))
  if (matchingResult && !guidance.value) return props.record.advice
  const diseaseId = photo?.disease_id || latestVersion.value?.disease_id
  const cropId = photo?.routing?.crop_id || latestVersion.value?.crop
  const card = photo?.status === 'identified' && diseaseId
    ? props.knowledgeCards?.find(item => item.id === diseaseId && (!cropId || item.crop === cropId))
    : undefined
  if (card) return { summary: card.summary, actions: card.actions, sources: card.sources, products: [] }
  // Keep the existing single-image offline/no-routing hint, without disease citations.
  if (props.record.images.length === 1 && photo?.status === 'needs_model' &&
      !photo.routing && !props.fieldTrial && !props.adminTrialCrops?.length)
    return { ...props.record.advice, products: [], sources: [] }
  return {
    summary: guidance.value?.summary || photo?.title || '本张照片尚未形成独立病害判断，请先核对当前图。',
    actions: guidance.value?.actions || ['核对当前照片的作物、部位与逐图回执，或主动文字咨询。'],
    products: [],
    sources: [],
  }
})

</script>
<template>
  <view class="recognition-result">
    <view v-if="fieldTrial && !record.is_demo" class="sample-note"
      >内部实地测试参考 · 非确诊 · 未经田间认证。逐图核对并独立反馈。</view
    >
    <text v-if="photoEvidence" class="selected-photo-label"
      >第 {{ selectedIndex + 1 }} / {{ record.images.length }} 张照片</text
    >
    <view v-if="record.is_demo" class="sample-note">演示样例 · 不是对用户照片的识别</view>
    <view
      v-if="visionAvailable && !record.is_demo && photoEvidence"
      class="sample-note vision-consent"
    >
      <text
        >AI 视觉辅助参考，非确诊。仅发送本张缩放、去元数据图片；不会发送账号、定位或其他照片。</text
      >
      <button
        role="checkbox"
        :aria-checked="visionConsent"
        :disabled="busy"
        @click="visionConsent = !visionConsent"
      >
        {{ visionConsent ? '☑' : '☐' }} 我有权外发本张图片，已确认无敏感内容，并同意提供商可能计费
      </button>
      <button class="button quiet" :disabled="busy || !visionConsent" @click="sendVision">
        发送本张图片作 AI 视觉参考
      </button>
    </view>
    <view class="recognition-layout">
      <view class="result-photo-area"
        ><button
          class="result-image"
          aria-label="放大当前照片"
          @click="emit('photo', photoEvidence?.image_id)"
        >
          <DetectedPhoto
            :src="imageUrl(record, photoEvidence?.image_id)"
            :evidence="photoEvidence"
          /></button
        ><view v-if="record.images.length > 1" class="photo-strip"
          ><button
            v-for="(image, index) in record.images"
            :key="image.id"
            :aria-label="'选择第' + (index + 1) + '张照片'"
            :aria-pressed="photoEvidence?.image_id === image.id"
            :disabled="busy"
            @click="selectPhoto(image.id)"
          >
            <image :src="imageUrl(record, image.id)" mode="aspectFill" /><text>{{
              index + 1
            }}</text>
          </button></view
        ><view class="photo-metadata"
          ><text>{{ dateLabel(record.created_at) }}</text
          ><button @click="emit('edit')">补充种植信息 ↗</button></view
        ></view
      >
      <view class="result-copy">
        <text v-if="routing?.crop_id" class="photo-route">
          <template v-if="confirmingCrop && !fieldTrial">照片可能是</template>{{ routing.crop_name
          }}<template v-if="routing.crop_source === 'model' && routing.crop_score != null">
            （作物判断分数 {{ percent(routing.crop_score) }}）</template
          >
          · {{ routing.organ_name
          }}<template
            v-if="
              routing.organ_source === 'model' &&
              routing.organ_verified &&
              routing.organ_score != null
            "
          >
            （部位判断分数 {{ percent(routing.organ_score) }}）</template
          >
          ·
          {{
            routing.crop_source === 'model'
              ? '模型判断'
              : routing.crop_source === 'user_manual_trial'
                ? '手动试用（实验）'
                : '已确认作物'
          }}
        </text>
        <view class="result-state"
          ><text>{{
            guidance?.state ||
            statusLabel(
              photoEvidence?.status || record.status,
              (receipt || record.recognition)?.outcome,
            )
          }}</text
          ><text v-if="record.experimental">实验识别</text></view
        >
        <text v-if="pending" class="correction-pending" role="status">{{ pending }}</text>
        <template v-else>
          <view class="diagnosis-heading"
            ><text class="diagnosis-name">{{
              guidance?.title ||
              (record.images.length === 1 ? record.title : photoEvidence?.title) ||
              record.title
            }}</text
            ><view v-if="score !== null" class="diagnosis-score"
              ><text>{{ (score * 100).toFixed(1) }}<text>%</text></text
              ><text>模型匹配分数</text></view
            ></view
          >
          <text class="diagnosis-summary">{{ currentAdvice.summary }}</text>
          <view v-if="lowReference" class="crop-confirmation low-reference" role="note" aria-label="本张低置信疑似参考">
            <text class="strong">疑似参考 Top3 · 原识别仍为低置信拒识</text>
            <text>仅供管理员内测观察，非确诊、未经田间认证；原预测与拒识原因保留，分数不是正确率。</text>
            <view v-for="item in lowReference.candidates?.slice(0, 3)" :key="item.id" class="reference-score">
              <text>{{ item.name }}</text><text>{{ (item.score * 100).toFixed(1) }}%</text>
            </view>
            <text>专家版本：{{ lowReference.model_version }}</text>
          </view>
          <text v-if="adminDeclaration && latestVersion?.routing?.organ_source === 'user_confirmed' && latestVersion?.routing?.organ_verified === false" class="crop-score-note">
            本张按管理员人工叶片声明处理；不是模型器官认证，原器官判断继续保留。
          </text>
          <view v-if="guidance?.systemLimited" class="guidance-actions">
            <button class="button quiet" :disabled="busy" @click="emit('back')">
              保留观察并返回
            </button>
            <button class="button quiet" :disabled="busy" @click="emit('consult')">
              主动文字咨询
            </button>
          </view>
          <view
            v-if="confirmingCrop && !fieldTrial && !legacyApi"
            class="crop-confirmation"
            role="group"
            aria-label="确认照片中的作物"
          >
            <text>照片中的作物是{{ routing?.crop_name }}吗？确认后才会识别病害。</text>
            <text class="crop-score-note">分数用于比较候选，不代表实际识别正确率。</text>
            <view>
              <button
                class="button primary"
                :disabled="busy"
                @click="confirmCrop(routing?.crop_id || '')"
              >
                确认{{ routing?.crop_name }}并识别
              </button>
              <button
                class="button quiet"
                :disabled="busy"
                :aria-expanded="correctingCrop"
                @click="toggleCropCorrection"
              >
                更换作物
              </button>
            </view>
          </view>
          <view v-if="choosingCrop && !fieldTrial && !legacyApi" class="crop-confirmation">
            <text>暂不能确认作物。请从列表中选择，不会自动采用排在前面的作物。</text>
            <view
              ><button
                v-for="item in routing?.crop_candidates || []"
                :key="item.id"
                class="button quiet"
                :disabled="busy"
                @click="pickCrop(item.id)"
              >
                {{ item.name }}
              </button></view
            >
          </view>
          <view v-if="photoEvidence && !record.is_demo && !legacyApi" class="crop-correction">
            <button
              v-if="!confirmingCrop && !choosingCrop && !leafConfirmationAllowed"
              class="text-button"
              :disabled="busy"
              :aria-expanded="cropListOpen"
              @click="toggleCropCorrection"
            >
              {{ routing?.crop_id ? '识别错了？更正作物' : '手动核对作物' }}
            </button>
            <view
              v-if="cropListOpen"
              class="crop-confirmation field-crop-group"
              role="group"
              aria-label="更正照片中的作物"
            >
              <view
            v-if="fieldTrial && routing?.crop_candidates?.length"
            class="crop-confirmation"
            aria-label="作物候选前两项"
          >
            <text>作物候选 Top2 · 分数不是正确率</text>
            <view
              ><button
                v-for="item in routing.crop_candidates.slice(0, 2)"
                :key="item.id"
                class="button quiet"
                :disabled="busy"
                @click="pickCrop(item.id)"
              >
                {{ item.name }} {{ percent(item.score) }}
              </button></view
            >
          </view>
              <template v-if="leafConfirmationAllowed">
                <text class="crop-score-note"
                  >叶片确认只对当前照片和你选中的作物有效，换作物后需要重新勾选。</text
                >
                <button
                  class="button quiet"
                  :disabled="busy || !draftCrop"
                  :aria-pressed="cropLeafConfirmed"
                  @click="cropLeafConfirmed = !cropLeafConfirmed"
                >
                  {{ cropLeafConfirmed ? '✓ ' : ''
                  }}{{
                    draftCrop
                      ? `我确认这是${draftCropName}的清晰叶片照片（${adminDeclaration ? '管理员内测声明，非器官验证' : '本机试用'}）`
                      : `先选择作物，再确认这是它的清晰叶片照片（${adminDeclaration ? '管理员内测声明，非器官验证' : '本机试用'}）`
                  }}
                </button>
              </template>
              <text v-if="fieldTrial" class="crop-score-note">更换作物或选择不确定：完整列表如下，确认只作用于当前照片。</text>
              <input
                v-model="cropQuery"
                class="crop-search"
                type="text"
                placeholder="搜索作物"
                aria-label="搜索作物"
                confirm-type="search"
              />
              <view class="crop-actions">
                <button
                  v-for="item in cropChoices"
                  :key="item.id"
                  class="button quiet"
                  :disabled="busy"
                  :aria-pressed="draftCrop === item.id || undefined"
                  @click="pickCrop(item.id)"
                >
                  {{ item.name }}<text v-if="item.supported === false">暂不支持</text>
                </button>
                <text v-if="!cropChoices.length" class="crop-score-note">没有匹配的作物</text>
                <!-- 确认或更正作物后仍可撤回：服务端用 expected_request_id 判断这次操作基于的结果。 -->
                <button class="button quiet" :disabled="busy" @click="confirmCrop('other')">
                  不确定/其他
                </button>
                <button
                  v-if="leafConfirmationAllowed && draftCrop"
                  class="button primary"
                  :disabled="busy || (declarationRequired && !cropLeafConfirmed)"
                  @click="confirmDraft"
                >
                  确认{{ draftCropName }}并识别
                </button>
              </view>
            </view>
            <button v-if="record.crop" class="text-button" :disabled="busy" @click="emit('scope')">
              查看识别范围
            </button>
            <button
              v-if="manualTrialAllowed"
              class="text-button"
              :disabled="busy"
              :aria-expanded="manualTrialOpen"
              @click="toggleManualTrial"
            >
              手动试用叶病模型（实验）
            </button>
            <view
              v-if="manualTrialAllowed && manualTrialOpen"
              class="crop-confirmation field-crop-group"
              role="group"
              aria-label="手动试用叶病模型"
            >
              <text>实验模型可能误判。确认照片主体是叶片，再选择作物。</text>
              <button
                class="button quiet"
                :disabled="busy"
                :aria-pressed="leafConfirmed"
                @click="leafConfirmed = !leafConfirmed"
              >
                我确认这是叶片近照
              </button>
              <view>
                <button
                  v-for="item in manualTrialCrops || []"
                  :key="item.id"
                  class="button quiet"
                  :disabled="busy || !leafConfirmed"
                  @click="confirmManualTrial(item.id)"
                >
                  {{ item.name }}
                </button>
              </view>
            </view>
            <text v-if="photoEvidence.manual_trial" class="photo-route">
              已按你确认的作物与叶片试用模型，原自动判断记录继续保留。
            </text>
          </view>
          <text v-if="legacyApi" class="crop-score-note">旧版接口按上传时确认的作物处理；不支持在本张结果上改选或撤回作物。取消未上传照片不发送请求；已用于对话的照片按服务端实际限制处理。</text>
          <FieldFeedback
            v-if="fieldTrial && photoEvidence && !record.is_demo"
            :case-id="record.id"
            :image-id="photoEvidence.image_id"
            :expected-request-id="latestVersion?.request_id"
            :context-key="feedbackContext"
            :busy="busy"
            :crops="cropOptions || []"
          />
          <ContentReference kind="recognition" />
          <text v-if="score !== null" class="score-explanation"
            >分数用于比较候选类别，不代表确诊概率。</text
          >
          <view class="brief-advice"
            ><text class="advice-title">建议</text
            ><view
              v-for="(action, index) in currentAdvice.actions.slice(0, 3)"
              :key="action"
              ><text>{{ index + 1 }}</text
              ><text>{{ action }}</text></view
            ></view
          >
          <view v-if="currentAdvice.products.length" class="matched-products"
            ><view v-for="product in currentAdvice.products" :key="product.id"
              ><text>{{ product.name }}</text
              ><text>{{ product.instructions }}</text
              ><button
                @click="emit('source', { title: product.name, url: product.label_url, date: '' })"
              >
                查看产品标签 ↗
              </button></view
            ></view
          >
          <button
            v-if="retryable"
            class="button quiet full-width result-retry"
            :disabled="busy"
            @click="emit('retry')"
          >
            重新识别现有照片
          </button>
          <RecognitionSummary
            v-if="
              receipt && (record.images.length > 1 || record.status !== 'identified' || details)
            "
            :result="receipt"
          />
          <button
            v-if="record.images.length === 1 && record.status === 'identified'"
            class="details-toggle"
            :aria-expanded="details"
            @click="details = !details"
          >
            {{ details ? '收起识别详情' : '查看识别详情' }}<text>{{ details ? '−' : '＋' }}</text>
          </button>
          <view v-if="currentAdvice.sources.length" class="brief-sources"
            ><text>参考资料</text
            ><button
              v-for="source in currentAdvice.sources"
              :key="source.url"
              @click="emit('source', source)"
            >
              {{ source.title }} ↗
            </button></view
          >
        </template>
      </view></view
    >
  </view>
</template>
<style scoped>
.reference-score { display: flex; justify-content: space-between; gap: 16px; }
.low-reference { display: grid; gap: 10px; line-height: 1.7; overflow-wrap: anywhere; }

.correction-pending {
  display: block;
  margin: 14px 0 22px;
  color: var(--muted);
  font-size: 14px;
}
.crop-score-note {
  display: block;
  margin-top: 4px;
  font-size: 11px;
  color: var(--muted);
}
.crop-search {
  box-sizing: border-box;
  width: 100%;
  min-height: 40px;
  margin-top: 8px;
  padding: 8px 12px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: var(--surface);
  color: var(--ink);
  font-size: 14px;
}
.photo-route {
  display: block;
  color: var(--muted);
  font-size: 13px;
  margin-bottom: 8px;
}
.crop-confirmation {
  margin: 12px 0;
  color: var(--ink);
  font-size: 14px;
}
.crop-confirmation > view,
.crop-confirmation[role='group'] {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 8px;
}
.crop-correction {
  margin: 8px 0;
  font-size: 12px;
}
.recognition-result {
  max-width: 1060px;
  margin: 0 auto;
  padding: 23px 28px 24px;
}
.sample-note {
  font-size: 12px;
  color: var(--muted);
  padding-bottom: 15px;
}
.recognition-layout {
  display: grid;
  grid-template-columns: minmax(240px, 0.8fr) minmax(0, 1.2fr);
  gap: 32px;
  align-items: start;
}
.result-image {
  display: block;
  width: 100%;
  height: 300px;
  background: var(--subtle);
  border: 1px solid var(--line);
  border-radius: 17px;
  overflow: hidden;
}
.result-image > .detected-photo {
  width: 100%;
  height: 100%;
}
.photo-metadata {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  font-size: 10px;
  color: var(--muted);
  padding: 13px 2px;
}
.photo-metadata > button {
  font-size: 11px;
  color: var(--accent);
}
.photo-strip {
  display: flex;
  gap: 8px;
  overflow-x: auto;
  margin-top: 11px;
}
.photo-strip > button {
  position: relative;
  width: 55px;
  height: 55px;
  min-width: 55px;
  border: 1px solid var(--line);
  border-radius: 9px;
  overflow: hidden;
}
.photo-strip image {
  width: 100%;
  height: 100%;
}
.photo-strip text {
  position: absolute;
  bottom: 2px;
  right: 2px;
  background: #15171bb3;
  color: #fff;
  border-radius: 4px;
  padding: 0 4px;
  font-size: 9px;
}
.result-copy {
  min-width: 0;
}
.result-state {
  display: flex;
  gap: 8px;
  align-items: center;
  margin-bottom: 12px;
}
.result-state > text {
  font-size: 10px;
  border-radius: 6px;
  padding: 4px 8px;
  background: var(--accent-soft);
  color: var(--accent);
}
.result-state > text:last-child:not(:first-child) {
  color: var(--muted);
  background: var(--subtle);
}
.diagnosis-heading {
  display: flex;
  gap: 15px;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 14px;
}
.diagnosis-name {
  display: block;
  font-size: 24px;
  font-weight: 650;
  line-height: 1.5;
  letter-spacing: -0.5px;
}
.diagnosis-score {
  text-align: right;
  flex-shrink: 0;
}
.diagnosis-score > text:first-child {
  display: block;
  font-size: 28px;
  font-weight: 600;
  line-height: 1.2;
  letter-spacing: -0.8px;
}
.diagnosis-score > text:first-child > text {
  font-size: 13px;
  letter-spacing: 0;
  margin-left: 1px;
}
.diagnosis-score > text:last-child {
  display: block;
  font-size: 9px;
  color: var(--muted);
  margin-top: 4px;
}
.diagnosis-summary {
  display: block;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.9;
}
.score-explanation {
  display: block;
  font-size: 10px;
  color: var(--muted);
  line-height: 1.8;
  margin-top: 7px;
}
.brief-advice {
  margin: 23px 0 16px;
}
.advice-title {
  font-size: 14px;
  font-weight: 600;
  display: block;
  margin-bottom: 14px;
}
.brief-advice > view {
  display: flex;
  gap: 12px;
  font-size: 13px;
  line-height: 1.8;
  margin: 12px 0;
}
.brief-advice > view > text:first-child {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 23px;
  min-width: 23px;
  height: 25px;
  border-radius: 7px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 11px;
}
.result-retry {
  margin-bottom: 12px;
}
.details-toggle {
  display: flex;
  justify-content: space-between;
  align-items: center;
  width: 100%;
  font-size: 11px;
  color: var(--muted);
  padding: 14px 0;
  border-top: 1px solid var(--line);
}
.brief-sources {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 17px 0 0;
  border-top: 1px solid var(--line);
  font-size: 11px;
  color: var(--muted);
}
.brief-sources > text {
  font-size: 11px;
  font-weight: 550;
}
.brief-sources > button {
  font-size: 10px;
  text-align: left;
  line-height: 1.9;
  color: var(--muted);
}
.matched-products > view {
  display: flex;
  flex-direction: column;
  gap: 8px;
  border: 1px solid var(--line);
  padding: 13px;
  border-radius: 12px;
  font-size: 12px;
  margin: 10px 0;
}
.matched-products > view > button {
  font-size: 11px;
  color: var(--accent);
  text-align: left;
}
@media (max-width: 760px) {
  .recognition-result {
    padding: 15px 16px 20px;
  }
  .recognition-layout {
    display: flex;
    flex-direction: column;
    gap: 11px;
  }
  .result-photo-area,
  .result-copy {
    width: 100%;
  }
  .result-image {
    height: 178px;
    border-radius: 14px;
  }
  .photo-metadata {
    padding: 10px 1px;
    font-size: 9px;
  }
  .photo-metadata > button {
    font-size: 10px;
  }
  .result-state {
    margin-bottom: 10px;
  }
  .diagnosis-name {
    font-size: 22px;
  }
  .diagnosis-score > text:first-child {
    font-size: 25px;
  }
  .diagnosis-summary {
    font-size: 12px;
    line-height: 1.9;
  }
  .brief-advice {
    margin-top: 19px;
  }
  .brief-advice > view {
    font-size: 12px;
    margin: 12px 0;
  }
  .score-explanation {
    font-size: 9px;
  }
  .brief-sources > button {
    font-size: 10px;
  }
}
</style>

<style scoped>
.selected-photo-label {
  display: block;
  font-size: 14px;
  font-weight: 650;
  margin: 12px 0;
}
.photo-strip button[aria-pressed='true'] {
  box-shadow: inset 0 0 0 3px var(--accent, #26734d);
  border-color: var(--accent, #26734d);
}
.recognition-result button {
  min-height: 44px;
}
.recognition-result {
  padding-bottom: 20px;
}
.guidance-actions,
.crop-confirmation > view {
  gap: 10px;
}
</style>

<style scoped>
.field-crop-group { flex-direction: column; gap: 12px; }
.crop-actions { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 12px; }
.photo-strip { padding: 3px; }
@media (max-width: 760px) { .result-image { height: 145px; } .photo-metadata, .photo-metadata > button { font-size: 12px; } }
</style>
