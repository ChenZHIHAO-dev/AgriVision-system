import type { KnowledgeCard, Meta } from './api'
import { cropNames } from './crops'
const groupNames = {
  leaf: '叶片病害与症状',
  root: '根部病害与症状',
  stem: '茎部病害与症状',
  pest: '虫害',
  other: '其他部位与管理',
}
type KnowledgeGroup = keyof typeof groupNames
function groupId(card: KnowledgeCard): KnowledgeGroup {
  if (card.kind === 'pest' || card.category?.includes('虫害')) return 'pest'
  if (card.organ === 'leaf' || card.organ === 'root' || card.organ === 'stem') return card.organ
  if (card.category?.includes('根部')) return 'root'
  if (card.category?.includes('茎部')) return 'stem'
  if (card.category?.includes('叶部')) return 'leaf'
  return 'other'
}
export function knowledgeSections(cards: KnowledgeCard[]) {
  const crops = [...new Set(cards.map((card) => card.crop))].sort(
    (a, b) => Number(a === 'general') - Number(b === 'general'),
  )
  return crops.flatMap((crop) =>
    Object.entries(groupNames).flatMap(([id, title]) => {
      const items = cards.filter((card) => card.crop === crop && groupId(card) === id)
      return items.length
        ? [
            {
              id: crop + ':' + id,
              crop,
              cropName: crop === 'general' ? '通用指南' : cropNames[crop],
              title,
              cards: items,
            },
          ]
        : []
    }),
  )
}
export function knowledgeModelSupported(card: KnowledgeCard, models: Meta['models'] = []) {
  return models.some(
    (model) => model.crop === card.crop && model.ready && model.labels?.includes(card.id),
  )
}
