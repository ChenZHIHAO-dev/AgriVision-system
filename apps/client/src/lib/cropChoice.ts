import type { ImageEvidence, PhotoRouting } from './api'

export type CropOption = { id: string; name: string; aliases?: string[]; supported?: boolean }

const plain = (value: string) => value.replace(/\s+/g, '').toLowerCase()

/** Crops whose name, alias or id contains the query; an empty query lists every crop. */
export function filterCropOptions(options: readonly CropOption[], query: string): CropOption[] {
  const term = plain(query)
  if (!term) return [...options]
  return options.filter((option) =>
    [option.name, ...(option.aliases || []), option.id].some((value) =>
      plain(value).includes(term),
    ),
  )
}

/** The organ check did not verify a leaf, and no model decision says it is not one. */
export function leafConfirmationApplies(routing?: PhotoRouting | null) {
  return (
    !!routing &&
    routing.stop_reason === 'organ_not_model_certified' &&
    routing.crop_source !== 'user_manual_trial'
  )
}

/**
 * 这张照片停下来的原因。路由记录出现之前的旧记录没有停止原因，当时只有声明或
 * 识别为非叶片的照片才会停在这里，所以读作“不是叶片”，绝不读作“验证未开放”。
 */
export function leafStopReason(
  image: Pick<ImageEvidence, 'status'> & { stop_reason?: string | null },
) {
  if (image.status !== 'needs_leaf_photo') return null
  return image.stop_reason || 'organ_not_leaf'
}
