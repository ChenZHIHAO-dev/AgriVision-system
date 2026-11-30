# 按任务与作物组织代码

继承根与 `ml/AGENTS.md`。本目录存任务/作物专属实现，算法共享以容易理解为前提。

- `crop_identification/` 识别作物种类；这里的标签是作物，不是病害。
- `disease/<crop>/` 保存该作物独有的来源解释、标签映射和处理逻辑。
- `disease/review.py` 是跨作物病害筛选；原名 `crop_review`，不属于作物种类识别。
- 解码、去重、分组、划分、表格、来源传输等真正共用能力仍在 `preprocessing/`。
- 通用分类训练/校准/推理仍用 `ml.agrivision_ml.train`、`calibrate`、`inference`；通过明确的 labels 配置和 manifest 区分作物或物种任务，不为每个作物复制训练器。
- 玉米等没有独有算法时使用共用入口及 `configs/labels/<crop>.json`，不为目录形式添加空训练实现。
- 原 `prepare_wheat_cn` 和 `preprocessing` 下已迁移适配器只保留兼容入口；新逻辑写入本目录的唯一实现，不能两边同时修改。
- 旧命令/导入继续可用；兼容入口必须指向同一模块对象，保留已有调用方的函数与配置替换行为。
- 新增独有数据来源时优先放进对应作物目录；只有多任务真实复用且职责清楚时再提取共用实现。
- `scripts/train_radish_pilot.py`、`scripts/carrot_disease/`、`scripts/crop_leaf_recognition/` 与 round2 冻结执行源码保持原路径，先按对应配方和哈希追溯；不要在目录整理中顺手移动或重写历史训练。
- 目录迁移核对相对导入、项目根定位、旧CLI和调用测试；不能仅凭新路径存在宣称迁移完成。
- 目录整理不执行采集、数据重建、训练、最终评估或模型发布。进展仅写 `docs/local/`。
