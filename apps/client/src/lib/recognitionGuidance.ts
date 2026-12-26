import type { ImageEvidence } from './api'

/** Display-only explanations: never changes routing, certification or consent. */
export function recognitionGuidance(image?: ImageEvidence | null) {
  if (!image || image.quality_issues?.length) return null
  const route = image.routing
  if (image.status === 'needs_leaf_photo') {
    if (route?.organ_source === 'model' && route.organ_status === 'uncertain') {
      return {
        state: '本图部位未判明',
        title: '本张照片的部位判断不够明确',
        summary: '可以补拍一张清晰的叶片近照，让叶片主体完整入镜。',
        actions: ['补拍清晰叶片，或保留本次观察并主动文字咨询。'],
        systemLimited: false,
      }
    }
    if (route?.organ_status === 'recognized' && route.organ !== 'leaf') {
      return {
        state: '仅支持叶片',
        title: '当前病害识别仅支持叶片',
        summary:
          '本图识别为' +
          (route.organ_name || '非叶片部位') +
          '。可保留观察并文字咨询；需要叶片病害识别时再补充叶片照片。',
        actions: ['保留观察，或主动描述该部位的症状。'],
        systemLimited: false,
      }
    }
    if (
      image.stop_reason === 'organ_not_model_certified' ||
      route?.stop_reason === 'organ_not_model_certified'
    ) {
      const confirmed =
        route?.crop_source === 'user_confirmed' || route?.crop_source === 'user_manual_trial'
      return {
        state: '暂不能核实部位',
        title: '系统暂不能核实照片部位',
        summary:
          (confirmed ? '已保留你确认的' + route.crop_name + '。' : '') +
          '当前部位核验能力尚未就绪，重拍不能解决这项系统限制。观察已保存，可返回或主动文字咨询。',
        actions: ['保留已确认作物和本次观察。', '可返回查看记录，或主动发起文字咨询。'],
        systemLimited: true,
      }
    }
  }
  const reason = image.stop_reason || route?.stop_reason || image.rejection_reason
  if (image.status === 'needs_model' && reason === 'crop_model_unavailable') {
    return {
      state: '作物识别未就绪',
      title: '作物识别模型尚未就绪',
      summary: '照片已保存，当前尚未形成作物判断。重拍不能解决这项系统限制，可返回或主动文字咨询。',
      actions: ['保留本次观察，或主动文字描述作物和症状。'],
      systemLimited: true,
    }
  }
  const expertReasons: Record<string, string> = {
    expert_not_found: '当前未提供该作物的病害专家。',
    expert_disabled: '当前该作物的病害专家已停用。',
    expert_not_permitted: '当前请求未获准使用该作物的病害专家，确认作物或重拍不能解除这项限制。',
    expert_unreadable: '当前该作物的病害专家无法读取。',
  }
  if (image.status === 'unsupported_crop_disease' && route?.crop_id && reason && expertReasons[reason]) {
    const restricted = reason === 'expert_not_permitted'
    return {
      state: restricted ? '病害识别暂未开放' : '病害专家未就绪',
      title: restricted ? '本次病害识别未获准' : '当前作物的病害专家尚不可用',
      summary: expertReasons[reason] + '观察已保存，可返回或主动文字咨询。',
      actions: ['保留本次观察，主动描述症状和发生过程。'],
      systemLimited: true,
    }
  }
  return null
}
