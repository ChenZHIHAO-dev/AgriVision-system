import catalog from '../../../../knowledge/crops.json'
import ambiguities from '../../../../knowledge/crop-ambiguities.json'

// 与 API 共用目录。新增作物只增加选择入口；模型就绪状态始终以 /api/meta 为准。
export type Crop = keyof typeof catalog
export const crops = Object.entries(catalog).map(([id, item]) => ({ id: id as Crop, ...item }))
export const cropNames = Object.fromEntries(crops.map((crop) => [crop.id, crop.name])) as Record<
  Crop,
  string
>
export const stages = Object.fromEntries(
  crops.map((crop) => [crop.id, ['不清楚', '暂不确定', ...crop.stages]]),
) as Record<Crop, string[]>
export const exampleIds = Object.fromEntries(
  crops.map((crop) => [crop.id, crop.demo_card]),
) as Record<Crop, string | null>

type DiseaseModelState = { crop: string; ready: boolean }

export function diseaseModelReady(
  models: readonly DiseaseModelState[],
  crop: string | null | undefined,
) {
  return !!crop && models.some((model) => model.crop === crop && model.ready)
}

const cropTerms = new Map<string, Crop[]>(
  crops.flatMap((crop) =>
    [crop.name, ...crop.aliases].map((term): [string, Crop[]] => [term, [crop.id]]),
  ),
)
for (const [term, ids] of Object.entries(ambiguities)) cropTerms.set(term, ids as Crop[])
const orderedTerms = [...cropTerms.keys()].sort((a, b) => b.length - a.length)

export function mentionedCrops(text: string): Crop[] {
  const compact = text.replace(/\s+/g, '')
  const found = new Set<Crop>()
  for (let index = 0; index < compact.length;) {
    const term = orderedTerms.find((candidate) => compact.startsWith(candidate, index))
    if (term) {
      for (const crop of cropTerms.get(term) || []) found.add(crop)
      index += term.length
    } else index++
  }
  return crops.filter((crop) => found.has(crop.id)).map((crop) => crop.id)
}
