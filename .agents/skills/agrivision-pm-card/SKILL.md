---
name: agrivision-pm-card
description: 为AgriVision新增或升级作物填写精简需求与L1/L2/L3验收卡，明确范围、降级、提示和增量复验。
---

# 作物验收卡

公开执行规则见根`AGENTS.md`“研究、候选与发布分级”；逐作物卡在本机既有`docs/local/notes/requirements/parallel-plan.md`原位维护，不上传私有计划、不另建台账，不复制数值门槛。

每作物≤10行，必须有：crop_id/别名、task/organ/目标标签、已记录线上包与环境、L1缺件、L2同题收益及退化/CPU2证据、L3状态、降级、透明提示、下一最小交付与证据引用。未知写unknown，未测不能写零或通过。萝卜含白萝卜，carrot独立；物种/叶病/冠层/根表分开。

拍照前零选择：质量失败补拍，作物不确定拍后`confirm_crop`；仅匹配就绪获准包可`local_expert`，否则用户主动发送才走可用的`vlm_fallback`，不冒称确诊。

每轮只交：清除的阻塞、已满足L2的作物与证据、最多3个真正需owner选择的问题。云端/正式生产需owner确认；不派工，不将L1/L2授权扩大到L3或云端。卡模板与规范修改不授权读保护数据或训练。
