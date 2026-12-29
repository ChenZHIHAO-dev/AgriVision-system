import type { CaseRecord, Crop } from './api'

export const LEGACY_API_CONTRACT = 'crop-form-4982e612e6f32b600f08493f52529552ee8b478f'
export function usesLegacyPhotoContract(value: unknown) {
  return value === LEGACY_API_CONTRACT
}

/** Explicit build contract only: never infer it from errors or missing fields. */
export function createLegacyPhotoUpload(handlers: {
  context: () => string
  choose: (path: string, bound: Crop | null) => Promise<Crop | null>
  allowed: (crop: Crop) => boolean
  upload: (route: string, path: string, form: Record<string, string>) => Promise<CaseRecord>
  createConversation?: (crop: Crop) => Promise<{ id: string }>
  busy: (value: boolean) => void
  error: (value: unknown) => void
}) {
  let generation = 0
  let held: number | null = null
  function invalidate() {
    generation++
    if (held !== null) { held = null; handlers.busy(false) }
  }
  async function run(input: { path: string; route: string; bound: Crop | null; form?: Record<string, string>; newConversation?: boolean }) {
    const ticket = ++generation, context = handlers.context()
    const current = () => ticket === generation && context === handlers.context()
    const crop = await handlers.choose(input.path, input.bound)
    if (!current() || crop === null) return null
    if (!handlers.allowed(crop) || (input.bound !== null && crop !== input.bound)) {
      handlers.error(new Error('作物与本条记录不一致，或该专家尚未就绪；未上传照片'))
      return null
    }
    held = ticket
    handlers.busy(true)
    try {
      let route = input.route
      if (input.newConversation) {
        if (!handlers.createConversation) throw new Error('旧接口咨询入口未配置，未上传照片')
        const conversation = await handlers.createConversation(crop)
        if (!current()) return null
        route = `/api/cases/${encodeURIComponent(conversation.id)}/images`
      }
      const record = await handlers.upload(route, input.path, { ...input.form, crop })
      return current() ? { record, current } : null
    } catch (error) {
      if (current()) handlers.error(error)
      return null
    } finally {
      if (held === ticket) { held = null; handlers.busy(false) }
    }
  }
  return { run, invalidate }
}
