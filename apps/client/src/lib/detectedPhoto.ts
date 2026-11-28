import type { ImageEvidence, LesionDetection } from './api'

export interface PhotoSize {
  width: number
  height: number
}
export function aspectFitRect(frame: PhotoSize, image: PhotoSize) {
  if (
    ![frame.width, frame.height, image.width, image.height].every(
      (value) => Number.isFinite(value) && value > 0,
    )
  )
    return null
  const scale = Math.min(frame.width / image.width, frame.height / image.height)
  const width = image.width * scale
  const height = image.height * scale
  return { left: (frame.width - width) / 2, top: (frame.height - height) / 2, width, height }
}

export function detectionBoxes(frame: PhotoSize, evidence?: ImageEvidence) {
  if (evidence?.prediction_type !== 'lesion_detection' || evidence.box_format !== 'normalized_xyxy')
    return []
  const photo = aspectFitRect(frame, {
    width: evidence.image_width || 0,
    height: evidence.image_height || 0,
  })
  if (!photo) return []
  return (evidence.detections || [])
    .filter(
      (item: LesionDetection) =>
        item.box?.length === 4 &&
        item.box.every((value) => Number.isFinite(value) && value >= 0 && value <= 1) &&
        item.box[2] > item.box[0] &&
        item.box[3] > item.box[1],
    )
    .map((item: LesionDetection, index: number) => ({
      key: item.id + ':' + index,
      name: item.name,
      left: photo.left + item.box[0] * photo.width,
      top: photo.top + item.box[1] * photo.height,
      width: (item.box[2] - item.box[0]) * photo.width,
      height: (item.box[3] - item.box[1]) * photo.height,
    }))
}
