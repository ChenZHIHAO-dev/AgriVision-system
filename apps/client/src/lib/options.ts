export { crops, stages } from './crops'
export const regions: Record<string, Record<string, string[]>> = {
  河南省: {
    南阳市: [
      '暂不填写区县',
      '宛城区',
      '卧龙区',
      '邓州市',
      '唐河县',
      '方城县',
      '镇平县',
      '社旗县',
      '南召县',
      '内乡县',
      '淅川县',
      '新野县',
      '桐柏县',
      '西峡县',
    ],
    驻马店市: ['暂不填写区县'],
    信阳市: ['暂不填写区县'],
    洛阳市: ['暂不填写区县'],
    平顶山市: ['暂不填写区县'],
  },
  湖北省: { 襄阳市: ['暂不填写区县'], 十堰市: ['暂不填写区县'], 随州市: ['暂不填写区县'] },
  陕西省: { 商洛市: ['暂不填写区县'] },
}
export function dateLabel(value: string) {
  return new Date(value).toLocaleString('zh-CN', {
    timeZone: 'Asia/Shanghai',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
}
export function statusLabel(status: string, outcome?: string) {
  // 器官检查未经模型认证时，停下来的原因不是照片不合格，不提示重拍。
  if (status === 'needs_leaf_photo' && outcome === 'organ_not_verified') return '暂无法验证叶片'
  return (
    (
      {
        awaiting_image: '种植对话',
        demo: '演示样例',
        identified: '初步结果',
        uncertain: '待补充信息',
        needs_retake: '建议补拍',
        needs_model: '待模型识别',
        awaiting_crop_confirmation: '待确认作物',
        needs_crop_confirmation: '待选择作物',
        needs_leaf_photo: '请补充叶片近照',
        unsupported_crop_disease: '暂不支持',
        model_error: '识别待重试',
      } as Record<string, string>
    )[status] || '历史记录'
  )
}
