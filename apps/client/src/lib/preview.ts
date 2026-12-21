import type {
  CaseRecord,
  Crop,
  KnowledgeCard,
  Message,
  Meta,
  ContextSuggestion,
  ContextField,
} from './api'
import { asset } from './assets'
import { dataMode } from './transport'
import type { User } from './auth'
import { crops, cropNames, exampleIds, mentionedCrops, stages } from './crops'
import { fullVersion } from './appInfo'
import knowledgeData from '../../../../knowledge/cards.json'

export const previewCards = knowledgeData as KnowledgeCard[]
let guestRecords: CaseRecord[] = []
let accountRecords: CaseRecord[] = []
let previewUser: User | null = null

export function currentPreviewUser(): User | null {
  return previewUser ? { ...previewUser } : null
}
export function beginPreviewAccount(continueCaseId?: string) {
  if (dataMode() !== 'preview') throw new Error('演示账号仅用于离线预览')
  const selected = continueCaseId
    ? guestRecords.find((record) => record.id === continueCaseId)
    : undefined
  if (continueCaseId && !selected) throw new Error('这条临时识别记录已失效，请重新拍照或上传')
  previewUser = {
    id: 'preview-demo',
    username: 'preview_demo',
    name: '演示用户',
    role: 'member',
    preview: true,
  }
  accountRecords = selected ? [{ ...clone(selected), persistence: 'account' }] : []
  guestRecords = []
  return { user: { ...previewUser }, continued_case_id: selected?.id }
}
export function endPreviewAccount() {
  previewUser = null
  accountRecords = []
  guestRecords = []
}
function requirePreviewAccount() {
  if (!previewUser) throw new Error('请先登录后再向 AI 提问')
}
const stamp = () => new Date().toISOString()
const makeId = () => `preview_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`
function read(): CaseRecord[] {
  return previewUser ? accountRecords : guestRecords
}
function save(records: CaseRecord[]) {
  if (previewUser) accountRecords = records.slice(0, 100)
  else guestRecords = records.slice(0, 1)
}
function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value))
}
function put(record: CaseRecord) {
  record.persistence = previewUser ? 'account' : 'temporary'
  save([record, ...read().filter((item) => item.id !== record.id)])
  return clone(record)
}
function get(id: string) {
  const found = read().find((item) => item.id === id)
  if (!found) throw new Error('这条记录已不存在，请返回列表刷新')
  return clone(found)
}
export function clearGuestRecords() {
  guestRecords = []
}

function create(data: Record<string, string>, demo = false): CaseRecord {
  const crop = (data.crop || (demo ? 'wheat' : null)) as Crop | null
  const cropName = crop ? cropNames[crop] : '作物待识别'
  const card = demo && crop ? previewCards.find((item) => item.id === exampleIds[crop]) : null
  return {
    id: makeId(),
    crop,
    crop_name: cropName,
    location: data.location || '',
    stage: data.stage || '不清楚',
    note: data.note || '',
    created_at: stamp(),
    updated_at: stamp(),
    is_demo: demo,
    status: demo ? 'demo' : 'needs_model',
    title: demo ? `${card?.title || cropName + '田间观察'} · 演示样例` : '图片已保存，等待模型接入',
    disease_id: card?.id || null,
    model_version: null,
    candidates: [],
    images: [],
    messages: [],
    versions: [],
    advice: {
      summary: card
        ? `这是演示样例的资料说明。${card.summary}`
        : '已记录这次田间观察。目前未连接图片识别服务，你可以继续描述症状并查阅相关资料。',
      actions: card?.actions || [
        '补充症状近照和整株照片',
        '记录出现时间、生育期和田间分布',
        '保留近期用药信息，便于后续核对',
      ],
      sources: card?.sources || [],
      products: [],
    },
  }
}
function isGeneralQuestion(text: string) {
  const fieldDecision =
    /我家|我这|我种|这块田|这株|这张|这次|现在|怎么治|如何治|用量|剂量|多少|混配|兑水|喷什么|用什么药/
  const overview =
    /^\s*(?:请问[,，：:\s]*)?什么是.{1,30}[?？。！!]*$|^\s*.{1,30}(?:是什么|是什么意思|有什么作用|是做什么的|有何区别|有什么区别)[?？。！!]*$|^\s*(?:请问[,，：:\s]*)?(?:怎么(?:看|读|核对)|如何(?:看|读|核对))(?:农药|产品)?标签[?？。！!]*$|^\s*(?:怎么|如何)(?:拍清楚症状|拍摄症状照片)|^\s*需要拍哪些照片[?？。！!]*$/
  return overview.test(text) && !fieldDecision.test(text)
}
function reply(record: CaseRecord, text: string): Message {
  const general = isGeneralQuestion(text)
  const fieldQuestion =
    !general &&
    /发黄|黄化|白斑|黄斑|斑点|病斑|白粉|枯萎|腐烂|倒伏|长虫|虫卵|叶片有|叶子有|我家|我这|我种|这块田|这株|本次识别|这次照片/.test(
      text,
    )
  const declinedPhoto = /不拍|不上传|不提供照片|没有(?:照片|图片)|不方便拍|先不(?:拍|传)/.test(text)
  const photoQuestion = !declinedPhoto && /怎么拍|如何拍|拍清|拍摄方法|拍哪些|照片.*模糊/.test(text)
  // 明确提到另一作物时隔离旧记录资料，不能把小麦演示病名带到番茄回答中。
  const scope = mentionedCrops(text)
  const selected = scope.length ? scope : record.crop ? [record.crop] : []
  const scoped = previewCards.filter(
    (item) => !selected.length || selected.includes(item.crop as Crop) || item.crop === 'general',
  )
  let card = scoped.find((item) => item.id === record.disease_id)
  card =
    scoped.find(
      (item) =>
        item.title.includes(text) ||
        item.keywords.some((word) => word.length > 2 && text.includes(word)),
    ) || card
  if (declinedPhoto && card?.id === 'photo_guide') card = undefined
  if (photoQuestion) card = previewCards.find((item) => item.id === 'photo_guide')
  const medicine = /用药|药物|配方|剂量|用量|混配|农药|打药|喷什么|用什么药/.test(text)
  let answer: string
  if (general && medicine && text.includes('标签'))
    answer =
      '先找产品名称、登记证号和有效成分，再核对标签上的适用作物、防治对象和施用方法，最后看安全间隔期与防护要求。'
  else if (medicine && !general)
    answer =
      '目前还没有可核验的产品标签资料。请先核对产品名称、有效成分和含量、剂型、适用作物与防治对象，以及标签用法。\n\n准备好完整标签、生育期和近期施药记录后，再由农技人员确认用量与混配方案。你可以先查看这条记录里的田间检查建议。'
  else if (general && /生育期/.test(text))
    answer =
      '生育期是作物从萌发到成熟过程中所处的生长阶段。例如小麦有苗期、拔节孕穗期、抽穗扬花期和灌浆成熟期。同一种症状在不同阶段的含义可能不同，知道阶段有助于解释田间情况；不清楚也可以继续描述。'
  else if (general)
    answer = card
      ? card.summary +
        '\n\n' +
        card.actions
          .slice(0, 3)
          .map((action) => '• ' + action)
          .join('\n')
      : '现有预览资料暂未覆盖这个问题。可以补充想了解的术语、产品名称或标签文字。'
  else if (card)
    answer = `${record.is_demo ? '这是一条演示记录。' : '目前还没有自动识别结论。'}以下是「${card.title}」的资料参考：\n\n${card.summary}\n\n${card.actions
      .filter((action) => photoQuestion || !/补拍|拍清|拍摄/.test(action))
      .map((action) => '• ' + action)
      .join('\n')}`
  else
    answer =
      '先把田间情况记录清楚 🌱\n\n• 症状出现在叶片、果实还是茎部？\n• 大约出现了多久，是零星还是成片发生？\n• 近期是否施过药、灌过水或遇到连续降雨？\n\n以上是田间观察要点。离线预览只提供资料参考，不连接 AI 问答服务。'
  return {
    role: 'assistant',
    text: answer,
    created_at: stamp(),
    provider: 'preview',
    sources: medicine ? [] : card?.sources || [],
    products: [],
    // 离线演示也先给资料回答，建议只影响后续信息，不生成待回答任务。
    context_suggestion: fieldQuestion ? optionalContext(record) || undefined : undefined,
    photo_suggestion:
      fieldQuestion &&
      !declinedPhoto &&
      !record.images.length &&
      !record.messages.some((message) => message.photo_suggestion)
        ? { prompt: '如果方便，可添加症状近照和整株照片，帮助核对。', optional: true }
        : undefined,
  }
}
function optionalContext(record: CaseRecord): ContextSuggestion | null {
  const skipped = [
    ...(record.skipped_context_fields || []),
    ...record.messages.flatMap((message) =>
      message.context_suggestion ? [message.context_suggestion.field] : [],
    ),
  ]
  if (!record.crop && !skipped.includes('crop'))
    return {
      optional: true,
      field: 'crop',
      prompt: '补充作物，有助于说明具体情况',
      options: Object.entries(cropNames).map(([value, label]) => ({ value, label })),
    }
  if (record.crop && (!record.stage || record.stage === '不清楚') && !skipped.includes('stage'))
    return {
      optional: true,
      field: 'stage',
      prompt: '也可以补充目前的生育期',
      options: [
        ...stages[record.crop]
          .filter((stage) => !['不清楚', '暂不确定'].includes(stage))
          .map((stage) => ({ value: stage, label: stage })),
      ],
    }
  if (!record.location && !skipped.includes('location'))
    return {
      field: 'location',
      prompt: '补充大致地区，便于参考当地情况',
      options: [],
      optional: true,
    }
  return null
}
export async function previewRequest(
  path: string,
  method: string,
  raw?: unknown,
): Promise<unknown> {
  const data = (raw || {}) as Record<string, string>
  if (path === '/api/meta')
    return {
      version: fullVersion,
      models: Object.entries(cropNames).map(([crop, name]) => ({
        crop: crop as Crop,
        name,
        ready: false,
        labels: [],
        label_names: {},
        classes: 0,
        version: null,
      })),
      crop_recognition: { ready: false, version: null, labels: [], label_names: {} },
      knowledge_count: previewCards.length,
      product_count: 0,
      deepseek_configured: false,
    } satisfies Meta
  if (path === '/api/knowledge') return { items: previewCards }
  if (path === '/api/cases' && method === 'GET')
    return {
      items: previewUser
        ? clone(
            accountRecords.filter(
              (record) => record.images.length || record.messages.length || record.is_demo,
            ),
          )
        : [],
    }
  if (path === '/api/consultations' || /\/(messages|resume)$/.test(path)) requirePreviewAccount()
  if (path === '/api/consultations') {
    const record = create(data)
    record.crop = (data.crop as Crop) || null
    record.crop_name = record.crop ? cropNames[record.crop] : '作物待补充'
    record.title = (record.crop ? record.crop_name : '作物') + '种植问答'
    record.status = 'awaiting_image'
    record.documents = []
    return put(record)
  }
  if (path === '/api/cases/demo') return put(create(data, true))
  const cropCorrection = path.match(/^\/api\/cases\/([^/]+)\/images\/([^/]+)\/crop$/)
  if (cropCorrection && method === 'POST') {
    const record = get(cropCorrection[1])
    if (!record.images.some((image) => image.id === cropCorrection[2]))
      throw new Error('照片不存在')
    if (data.crop === 'other') {
      // “不确定/其他”与联网模式一致：不假定作物，清除之前的病害结论和已确认的作物。
      record.crop = null
      record.crop_name = '作物待补充'
      record.disease_id = null
      record.candidates = []
      record.status = 'needs_crop_confirmation'
      record.title = '暂不能确认作物，请从列表中选择照片中的作物'
      return put(record)
    }
    if (!Object.prototype.hasOwnProperty.call(cropNames, data.crop))
      throw new Error('该作物不在本版可核对范围内')
    record.crop = data.crop as Crop
    record.crop_name = cropNames[record.crop]
    record.status = 'needs_model'
    record.title = '作物已核对，当前演示模式尚无真实图像判断'
    return put(record)
  }
  const removePhoto = path.match(/^\/api\/cases\/([^/]+)\/images\/([^/]+)$/)
  if (removePhoto && method === 'DELETE') {
    const record = get(removePhoto[1])
    record.images = record.images.filter((image) => image.id !== removePhoto[2])
    return put(record)
  }
  const remove = path.match(/^\/api\/cases\/([^/]+)\/attachments\/([^/]+)$/)
  if (remove && method === 'DELETE') {
    const record = get(remove[1])
    record.documents = (record.documents || []).filter((file) => file.id !== remove[2])
    put(record)
    return { ok: true }
  }
  const match = path.match(/^\/api\/cases\/([^/]+)(?:\/(context|messages|resume))?$/)
  if (!match) throw new Error('当前服务暂不支持这个操作')
  const record = get(match[1])
  if (method === 'DELETE') {
    save(read().filter((item) => item.id !== record.id))
    return { ok: true }
  }
  if (match[2] === 'context') {
    const requestedSkip =
      (raw as { skip_context_fields?: ContextField[] })?.skip_context_fields || []
    const skipped = new Set(record.skipped_context_fields || [])
    for (const field of requestedSkip) skipped.add(field)
    for (const field of ['crop', 'stage', 'location'] as const)
      if (data[field]?.trim()) skipped.delete(field)
    record.skipped_context_fields = [...skipped]

    if (data.conversation_title !== undefined) {
      requirePreviewAccount()
      const title = data.conversation_title.trim().replace(/\s+/g, ' ')
      if (!title || Array.from(title).length > 50) throw new Error('请输入 1–50 字的对话名称')
      record.conversation_title = title
    }
    for (const key of ['stage', 'location', 'note', 'variety'] as const)
      if (data[key] !== undefined) record[key] = data[key]
    if (data.crop) {
      record.crop = data.crop as Crop
      record.crop_name = cropNames[record.crop]
      record.title = record.crop_name + '种植问答'
    }
  }
  if (match[2] === 'resume') {
    const completed = record.messages.find(
      (message) =>
        (message as unknown as { resolved_question_id?: string }).resolved_question_id ===
        data.question_id,
    )
    if (completed) return completed
    if (!record.pending_question || record.pending_question.id !== data.question_id)
      throw new Error('待回答问题已更新')
    const answer = reply(record, record.pending_question.text)
    Object.assign(answer, { resolved_question_id: record.pending_question.id })
    record.messages.push(answer)
    delete record.pending_question
    record.updated_at = stamp()
    put(record)
    return clone(answer)
  }
  if (match[2] === 'messages') {
    if (!data.text?.trim()) throw new Error('请输入问题')
    const general = isGeneralQuestion(data.text)
    if (!general && !record.crop) {
      const mentions = mentionedCrops(data.text)
      if (mentions.length === 1) {
        record.crop = mentions[0]
        record.crop_name = cropNames[record.crop]
        record.title = record.crop_name + '种植问答'
      }
    }
    if (!general && record.crop && (!record.stage || record.stage === '不清楚')) {
      const found = stages[record.crop].find(
        (stage) => stage !== '不清楚' && data.text.includes(stage),
      )
      if (found) record.stage = found
    }
    const rawOptions = (raw || {}) as { attachment_ids?: string[]; image_ids?: string[] }
    const files = (record.documents || [])
      .filter((file) => rawOptions.attachment_ids?.includes(file.id))
      .map((file) => ({ id: file.id, name: file.name, kind: 'document' as const }))
    const images = record.images
      .filter((image) => rawOptions.image_ids?.includes(image.id))
      .map((image) => ({ id: image.id, name: '症状照片', kind: 'image' as const }))
    const answer = reply(record, data.text)
    delete record.pending_question
    if (files.length)
      answer.text =
        '已记录附件名称。当前未连接资料解析服务，暂时无法读取文件正文。\n\n' + answer.text
    record.messages.push(
      {
        role: 'user',
        text: data.text,
        provider: 'user',
        created_at: stamp(),
        sources: [],
        products: [],
        attachments: [...files, ...images],
      },
      answer,
    )
  }
  if (method === 'POST') {
    record.updated_at = stamp()
    return put(record)
  }
  return record
}

async function localImage(path: string): Promise<string> {
  // #ifdef H5
  const response = await fetch(path)
  const blob = await response.blob()
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(blob.type))
    throw new Error('请选择 JPG、PNG 或 WebP 图片')
  return await new Promise((resolve, reject) => {
    const image = new Image()
    image.onload = () => {
      const scale = Math.min(1, 1280 / Math.max(image.width, image.height))
      const canvas = document.createElement('canvas')
      canvas.width = Math.round(image.width * scale)
      canvas.height = Math.round(image.height * scale)
      const context = canvas.getContext('2d')
      if (!context) {
        reject(new Error('此浏览器暂不支持图片处理'))
        return
      }
      context.fillStyle = '#ffffff'
      context.fillRect(0, 0, canvas.width, canvas.height)
      context.drawImage(image, 0, 0, canvas.width, canvas.height)
      resolve(canvas.toDataURL('image/jpeg', 0.78))
      URL.revokeObjectURL(image.src)
    }
    image.onerror = () => reject(new Error('图片无法读取，请重新选择'))
    image.src = URL.createObjectURL(blob)
  })
  // #endif
  // #ifndef H5
  // Preview records live only in RAM; keep the native temporary image path.
  // Encoding full photos here would duplicate large payloads in WeChat setData.
  return await new Promise((resolve, reject) =>
    uni.getImageInfo({
      src: path,
      success: () => resolve(path),
      fail: () => reject(new Error('图片读取失败，请重新选择')),
    }),
  )
  // #endif
}
export async function previewUpload(
  path: string,
  file: string,
  data: Record<string, string>,
): Promise<CaseRecord> {
  const record = path === '/api/cases' ? create(data) : get(path.split('/')[3])
  if (path.endsWith('/attachments')) {
    requirePreviewAccount()
    if ((record.documents || []).length >= 6) throw new Error('每条对话最多添加 6 份资料')
    const filename = data.filename || '资料文件'
    if (!/\.(txt|md|pdf|docx)$/i.test(filename)) throw new Error('支持 TXT、MD、PDF、DOCX 资料')
    let size = 0
    // #ifdef H5
    const blob = await (await fetch(file)).blob()
    size = blob.size
    if (size > 8 * 1024 * 1024) throw new Error('文件不能超过 8MB')
    // #endif
    record.documents = record.documents || []
    record.documents.push({
      id: makeId(),
      name: filename,
      size,
      characters: 0,
      kind: 'document',
      extraction: 'requires-backend',
      created_at: stamp(),
    })
    return put(record)
  }
  if (data.crop) {
    record.crop = data.crop as Crop
    record.crop_name = cropNames[record.crop]
  }
  if (data.stage) record.stage = data.stage
  if (data.variety) record.variety = data.variety
  if (record.is_demo) throw new Error('演示样例无法添加照片，请重新拍照识别')
  if (record.images.length >= 6) throw new Error('每条记录最多保存 6 张照片')
  const url = await localImage(file)
  record.images.push({
    id: makeId(),
    url,
    quality: { issues: [], width: 0, height: 0 },
    created_at: stamp(),
  })
  record.status = 'needs_model'
  record.title = '图片已保存，等待模型接入'
  record.updated_at = stamp()
  if (path === '/api/cases') {
    record.messages = [
      {
        role: 'user',
        text: '上传了一张' + record.crop_name + '照片',
        provider: 'photo',
        created_at: stamp(),
        sources: [],
        products: [],
        attachments: [{ id: record.images[0].id, name: '症状照片', kind: 'image' }],
      },
      {
        role: 'assistant',
        text: '### 图片处理\n\n照片已收到，当前识别服务暂不可用，尚未生成图像判断。可以继续描述症状查阅资料。',
        provider: 'recognition',
        created_at: stamp(),
        sources: [],
        products: [],
      },
    ]
  }
  return put(record)
}
export function previewImage(record: CaseRecord, id?: string) {
  return (
    record.images.find((image) => image.id === id)?.url ||
    record.images[record.images.length - 1]?.url ||
    asset(crops.find((crop) => crop.id === record.crop)?.illustration || 'icons/ui/leaf-light.png')
  )
}
