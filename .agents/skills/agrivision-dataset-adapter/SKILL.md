---
name: agrivision-dataset-adapter
description: 定义AgriVision新数据集的JSON适配配置、来源复用、身份去重及来源关联组隔离，避免修改主路由。
---

# 数据集JSON适配规范

以根`AGENTS.md`现行L1为准；本机逐作物卡仅作现有证据入口，私有计划不上传。复用既有catalog/manifest/freeze，新增来源/版本用配置表达；不复制原图树，不改历史冻结，不自动授权读取受限内容。

最小JSON契约（规范字段映射，非宣称现有加载器已支持）：
```json
{"dataset_id":"source_id","version":"v1","parent_ref":null,"task":"disease_classification","crop_id":"radish","organs":["leaf"],"source_ref":"existing/source","license_ref":"existing/evidence","allowed_uses":{"training":"unknown","evaluation":"unknown"},"members_ref":"existing/manifest","label_map_ref":"existing/labels","group_rule_ref":"existing/groups","protected_index_ref":"approved/index","split_ref":"existing/splits","preprocess_ref":"existing/recipe","output_ref":"data/datasets/task/radish/version"}
```
用途键映射现有schema全部用途，不将示例两键当完整权限；缺项unknown，evaluation不授予training。配置只引用凭据，不嵌密钥或私有标签。

逐成员沿现有schema绑定来源版本/归档成员、原SHA、父图/派生、原标签及标准标签、器官、来源/关联组、用途与曝光。镜像/增强/mask不计新实体。用已获准SHA/pHash索引防撞，先按父图/同株/连拍/近重复连通关系隔离再划分；pHash近似是待裁决关系，不是确认同叶。来源组不能跨train/dev/test泄漏；真实组unknown时保守隔离、保留限制，不能伪造独立株数。

只复核新增成员、变化许可与被新关系连到的旧组件；旧凭据身份/用途未变可复用。保护命中隔离，缺指纹记缺口，不绕过保护补算。L1采用可追溯作者标签，无额外双票8+8或风格阻断；健康/细病因不能凭物种类名或无框生成。

验收：配置字段/引用可解析；计数区分记录/字节/实体/组；保护/组交叉与用途冲突按现行门禁处置；输出绑定父版本、配置/输入摘要及限制。新增数据只走通用适配接口，不修改主路由；遇不支持格式明确报接口缺口，不偷偷改语义。

独立外域缺失与数据准入缺口分开：仅前者缺失、其余L1必需证据齐全时，PM可同版单签有限本机研究，明示缺失且不称五门全过/晋级；许可、作者标签、原父SHA、指纹/保护或角色未闭环不能借有限L1绕过。性能慢或未测不影响数据门禁，推理优化归owner；adapter的training_allowed=false及历史冻结不因政策或PM研究票被改写。
