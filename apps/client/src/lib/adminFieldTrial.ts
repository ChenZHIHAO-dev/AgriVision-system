import type { AdminTrialCrop, CaseRecord, ImageEvidence, Meta } from './api'

const SCOPE = 'authenticated-admin-field-trial'
/** A server capability list is not inferred from readiness or local-owner privileges. */
export function adminTrialCrops(meta: Meta | null, user: { id: string; role: string } | null,
  mode: string, legacy: boolean): AdminTrialCrop[] {
  const trial = meta?.admin_field_trial
  if (legacy || mode !== 'live' || !user?.id || user.role !== 'admin' ||
      trial?.schema_version !== 1 || trial.scope !== SCOPE || trial.enabled !== true ||
      trial.authorized !== true || trial.leaf_declaration_allowed !== true || !Array.isArray(trial.crops)) return []
  const counts = new Map<string, number>()
  for (const item of trial.crops) if (item && typeof item.crop === 'string')
    counts.set(item.crop, (counts.get(item.crop) || 0) + 1)
  return trial.crops.filter(item => item && counts.get(item.crop) === 1 &&
    typeof item.crop === 'string' && !!item.crop.trim() &&
    typeof item.name === 'string' && !!item.name.trim() &&
    typeof item.version === 'string' && !!item.version.trim() && item.organ === 'leaf' &&
    item.declaration_source === 'admin_declaration' && item.model_organ_verified === false)
}

/** Missing organ evidence may be declared; explicit hard stops cannot. */
export function adminLeafApplies(image?: ImageEvidence | null) {
  const route = image?.routing
  if (!image || !route || image.quality_issues?.length ||
      !['needs_leaf_photo', 'needs_crop_confirmation', 'awaiting_crop_confirmation'].includes(image.status)) return false
  if (image.organ && image.organ !== 'leaf' && ['model', 'user_confirmed'].includes(image.organ_source || '')) return false
  if (route.organ !== 'leaf' && route.organ_source === 'model' && route.organ_status === 'recognized') return false
  const reason = image.stop_reason || route.stop_reason
  if (image.rejection_reason && !['organ_unavailable', 'organ_uncertain', 'crop_uncertain', 'auto_routing_disabled'].includes(image.rejection_reason)) return false
  return ['organ_not_model_certified', 'crop_not_confirmed', 'awaiting_user_confirmation'].includes(reason || '')
}

export function latestImagePrediction(record: CaseRecord, imageId?: string) {
  return [...(record.versions || [])].reverse().find(item => item.image_id === imageId)
}

/** Only the current image/request and authorized expert identity can label a low-score reference. */
export function lowConfidenceReference(record: CaseRecord, imageId: string | undefined, crops: AdminTrialCrop[]) {
  const version = latestImagePrediction(record, imageId)
  const photo = record.images.find(item => item.id === imageId)
  if (!photo || photo.quality?.issues?.length || !version?.request_id ||
      version.status !== 'uncertain' || version.expert_called !== true ||
      version.rejection_reason !== 'low_confidence' || version.reference_only !== true ||
      version.disease_id !== null || version.experimental !== true || version.field_verified !== false ||
      version.validation_scope !== SCOPE ||
      !crops.some(item => item.crop === version.crop && item.version === version.model_version) ||
      (version.ood && (version.ood.status !== 'calibrated' || version.ood.rejected !== false)) ||
      (version.routing?.stop_reason && version.routing.stop_reason !== 'low_confidence') ||
      !Array.isArray(version.candidates) || !version.candidates.length ||
      version.candidates.some(item => typeof item.score !== 'number' || !Number.isFinite(item.score) || item.score < 0 || item.score > 1)) return null
  return version
}
