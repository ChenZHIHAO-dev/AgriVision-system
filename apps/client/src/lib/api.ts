import { previewRequest, previewUpload, previewImage } from './preview'
import { asset } from './assets'
import { ApiError, apiBase, dataMode, errorText, serverRequest, inferenceHeaders } from './transport'
export { ApiError, apiBase, setApiBase, dataMode, setDataMode, clientId } from './transport'
export type { DataMode } from './transport'
import { crops, type Crop } from './crops'
export type { Crop } from './crops'
export type ChatModel = 'deepseek-flash' | 'deepseek-v4-pro'
export type PhotoOrgan = 'leaf' | 'edible_organ' | 'whole_plant' | 'unknown'
export interface DocumentAttachment {
  id: string
  name: string
  size: number
  characters: number
  kind: 'document'
  extraction: 'ready' | 'requires-backend'
  created_at: string
  truncated?: boolean
}
export interface FollowUp {
  field: 'crop' | 'stage'
  prompt: string
  options: { value: string; label: string }[]
}
export type ContextField = 'crop' | 'stage' | 'location'
export interface ContextSuggestion {
  field: ContextField
  prompt: string
  options: { value: string; label: string }[]
  optional: true
}
export interface PhotoSuggestion {
  prompt: string
  optional: true
}
export interface Source {
  title: string
  url: string
  date: string
}
export interface KnowledgeCard {
  id: string
  crop: Crop | 'general'
  title: string
  category: string
  kind?: 'disease' | 'symptom' | 'pest'
  organ?: 'leaf' | 'root' | 'stem' | 'whole'
  related_organs?: string[]
  differential_diagnosis?: string[]
  photo_tips?: string[]
  summary: string
  keywords: string[]
  actions: string[]
  sources: Source[]
}
export interface Product {
  id: string
  name: string
  ingredient: string
  formulation: string
  registration: string
  instructions: string
  label_url: string
}
export interface LesionDetection {
  id: string
  name: string
  score: number
  box: [number, number, number, number]
}
export interface PhotoRouting {
  crop_id: string | null
  crop_name: string
  // user_declined：用户选择了“不确定/其他”，没有假定任何作物。
  crop_source: 'model' | 'user_confirmed' | 'user_manual_trial' | 'user_declined'
  crop_candidates: { id: string; name: string; score: number }[]
  crop_model_version: string | null
  // 作物模型自己的判断，手动选择后仍保留，供追溯。
  crop_score?: number | null
  crop_ood_skipped?: true
  organ: PhotoOrgan
  organ_name: string
  organ_source: 'model' | 'unavailable' | 'user_confirmed' | 'unspecified'
  organ_status: 'recognized' | 'uncertain' | 'unvalidated' | 'unavailable' | 'user_confirmed'
  organ_score?: number | null
  decision: string
  // 停止原因；已进入病害识别时为 null。
  stop_reason?: string | null
  organ_verified?: boolean
  expert_ready?: boolean
  expert_called?: boolean
  model_organ_status?: string
}
export interface ImageEvidence {
  disease_id?: string | null
  image_id: string
  image_index: number
  status: string
  title: string
  model_version: string | null
  candidates: { id: string; name: string; score: number }[]
  quality_issues: string[]
  manual_trial?: {
    source: 'user_manual_trial'
    crop_id: Crop
    leaf_confirmed: true
    model_version: string | null
    original_organ: PhotoOrgan
    original_organ_status: string
  }
  organ?: PhotoOrgan
  organ_source?: 'user_confirmed' | 'unspecified' | 'model' | 'unavailable'
  routing?: PhotoRouting | null
  // 这张照片自己的停止原因；路由记录出现之前的旧记录没有这个字段。
  stop_reason?: string | null
  rejection_reason?: string | null
  ood?: {
    status: 'calibrated' | 'uncalibrated' | 'unavailable'
    method: string | null
    score: number | null
    threshold: number | null
    rejected: boolean | null
  } | null
  expert_called?: boolean
  prediction_type?: 'lesion_detection'
  detections?: LesionDetection[]
  box_format?: 'normalized_xyxy'
  image_width?: number
  image_height?: number
}
export interface RecognitionReceipt {
  image_received: boolean
  image_count: number
  status: string
  outcome: string
  summary: string
  model_version: string | null
  disease_id: string | null
  candidates: { id: string; name: string; score: number }[]
  experimental: boolean
  next_steps: string[]
  image_results?: ImageEvidence[]
}
export interface Message {
  role: 'user' | 'assistant'
  text: string
  created_at: string
  provider: string
  sources: Source[]
  products: Product[]
  notice?: string
  model?: ChatModel
  thinking?: boolean
  follow_up?: FollowUp
  context_suggestion?: ContextSuggestion
  photo_suggestion?: PhotoSuggestion
  recognition?: RecognitionReceipt
  // 这条回执关联的照片已有更新的识别结果；回执保留作审计历史，不再代表当前结果。
  superseded?: { image_ids: string[]; request_id: string; created_at: string }
  web_search_used?: boolean
  attachments?: { id: string; name: string; kind: 'image' | 'document' }[]
}
export interface PendingQuestion {
  id: string
  text: string
  model?: ChatModel
  thinking?: boolean
  web_search?: boolean
}
export interface CaseRecord {
  persistence?: 'temporary' | 'account'
  conversation_title?: string
  pending_question?: PendingQuestion
  skipped_context_fields?: ContextField[]
  id: string
  crop: Crop | null
  crop_name: string
  location: string
  stage: string
  note: string
  variety?: string
  documents?: DocumentAttachment[]
  experimental?: boolean
  recognition?: RecognitionReceipt
  created_at: string
  updated_at: string
  is_demo: boolean
  status: string
  title: string
  disease_id: string | null
  model_version: string | null
  candidates: { id: string; name: string; score: number }[]
  images: {
    id: string
    url?: string
    quality: { issues: string[]; width: number; height: number }
    manual_trial?: ImageEvidence['manual_trial']
    created_at: string
  }[]
  messages: Message[]
  versions: PredictionVersion[]
  advice: { summary: string; actions: string[]; sources: Source[]; products: Product[] }
}
export interface PredictionVersion {
  title: string
  created_at: string
  image_id?: string
  request_id?: string
  crop?: string | null
  status?: string
  model_version?: string | null
  candidates?: { id: string; name: string; score: number }[]
  disease_id?: string | null
  expert_called?: boolean
  rejection_reason?: string | null
  reference_only?: boolean
  experimental?: boolean
  field_verified?: boolean
  validation_scope?: string
  routing?: PhotoRouting
  ood?: ImageEvidence['ood']
}
export interface AdminTrialCrop {
  crop: string
  name: string
  version: string
  organ: 'leaf'
  declaration_source: 'admin_declaration'
  model_organ_verified: false
}
export interface CropIdentification {
  experimental?: boolean
  status: 'recognized' | 'uncertain' | 'needs_retake' | 'model_unavailable' | 'service_error'
  crop_id: string | null
  candidates: { id: string; name: string; score: number }[]
  model_version: string | null
  quality_issues: string[]
  organ?: PhotoOrgan
  organ_source?: 'model' | 'unavailable'
  organ_status?: 'recognized' | 'uncertain' | 'unvalidated' | 'unavailable'
  organ_score?: number | null
  organ_candidates?: { id: string; score: number }[]
}
export interface ModelScope {
  ready: boolean
  version: string | null
  experimental?: boolean
  // 兼容旧服务暂未提供范围；不得用本地资料卡补造模型标签。
  labels?: string[]
  label_names?: Record<string, string>
}
export interface VoiceTranscript {
  text: string
  duration_seconds: number
  language: string
  model: string
  model_version: string
  processing_seconds: number
}
export interface Meta {
  admin_field_trial?: {
    schema_version: number
    enabled: boolean
    authorized: boolean
    leaf_declaration_allowed: boolean
    scope: string
    crops: AdminTrialCrop[]
  }
  field_trial?: {
    enabled: boolean
    authorized: boolean
    experimental: true
    field_verified: false
    retention_consent_version: string
    notice: string
  }
  vision?: {
    enabled: boolean
    configured: boolean
    requires_explicit_consent: boolean
    model: string
    notice: string
  }
  owner_local_trial?: {
    manual_leaf_trial: boolean
    crops: { crop: Crop; name: string; version: string }[]
  }
  speech?: {
    ready: boolean
    formats: string[]
    max_duration_seconds: number
    max_upload_mb: number
    model: string
    reason?: string
  }
  crop_recognition?: ModelScope
  // 关闭时，作物可信的结果也先等用户确认，不自动调用病害模型。
  auto_routing?: boolean
  version: string
  models: (ModelScope & {
    crop: Crop
    name: string
    classes: number
  })[]
  deepseek_configured: boolean
  knowledge_count: number
  product_count: number
}

const operationError = '操作未完成，请检查信息后重试'
export function request<T>(
  path: string,
  method: 'GET' | 'POST' | 'DELETE' = 'GET',
  data?: unknown,
): Promise<T> {
  if (dataMode() === 'preview') return previewRequest(path, method, data) as Promise<T>
  return serverRequest<T>(path, method, data, {
    timeout: /\/(messages|resume|vision)$/.test(path) ? 180000 : 35000,
    fallback: operationError,
    networkError: '暂时连接不上本地服务，请确认后端已启动，或检查服务地址',
  })
}
export function upload(
  path: string,
  filePath: string,
  formData: Record<string, string>,
): Promise<CaseRecord> {
  if (dataMode() === 'preview') return previewUpload(path, filePath, formData)
  return uploadLive<CaseRecord>(path, filePath, formData)
}
export function transcribeVoice(filePath: string): Promise<VoiceTranscript> {
  if (dataMode() === 'preview')
    return Promise.reject(new Error('语音转文字需要连接识别服务，请切换到联网模式。'))
  return uploadLive<VoiceTranscript>('/api/speech/transcriptions', filePath, {})
}
export function identifyCrop(filePath: string): Promise<CropIdentification> {
  return uploadLive<CropIdentification>('/api/crop-recognition', filePath, {})
}
function uploadLive<T>(
  path: string,
  filePath: string,
  formData: Record<string, string>,
): Promise<T> {
  return new Promise((resolve, reject) =>
    uni.uploadFile({
      url: apiBase() + path,
      filePath,
      name: 'file',
      formData,
      header: inferenceHeaders(),
      timeout: 60000,
      success: (res) => {
        try {
          const result = JSON.parse(res.data)
          res.statusCode >= 200 && res.statusCode < 300
            ? resolve(result as T)
            : reject(new ApiError(errorText(result, operationError), res.statusCode))
        } catch {
          reject(new Error('服务响应无法读取，请重试'))
        }
      },
      fail: () => reject(new Error('附件上传失败，请检查网络并重试')),
    }),
  )
}
export function imageUrl(record: CaseRecord, imageId?: string) {
  if (record.id.startsWith('preview_')) return previewImage(record, imageId)
  const id = imageId || record.images[record.images.length - 1]?.id
  const provided = record.images.find((image) => image.id === id)?.url
  return provided?.startsWith('/api/')
    ? apiBase() + provided
    : asset(
        crops.find((crop) => crop.id === record.crop)?.illustration || 'icons/ui/leaf-light.png',
      )
}
