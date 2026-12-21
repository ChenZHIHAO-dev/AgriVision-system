import type { PhotoRouting } from './api'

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

/** A later crop request makes an earlier answer for the same record stale. */
export function cropRequestGuard() {
  let latest = 0
  return {
    begin: () => ++latest,
    isCurrent: (ticket: number) => ticket === latest,
  }
}
