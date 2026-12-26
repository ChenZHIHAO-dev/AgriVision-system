# 数据与实验指南

本页记录公开脚本与配置契约，不包含数据集、成员清单、模型包、有效私有凭据或下载入口。整理不自动授权采集、训练、最终评估或发布。

## 清单与身份

分类清单至少表达路径、标签、SHA256、分组与划分。来源版本、作者标注、用途、父图/派生、重复关系及保护排除均须可追溯，不能由文件名或模板推断。
同一采集组、相同字节及确认的同叶/近重复关系不得跨划分。真实采集组未知时保留未知及限制，不把多个视图算成独立植株。
索引、清理、准入、训练和发布分开执行；具体模型与数据规模见[模型与数据现状](model-status.md)，字段约定见[数据规则](../data/AGENTS.md)。

```sh
python scripts/audit_dataset_layout.py --help
python scripts/inventory_training_data.py --help
python scripts/build_clean_manifest.py --help
python scripts/compare_clean_manifests.py --help
python scripts/audit_source_archive.py --help
python scripts/model_workspace.py --help
```

两项数据索引工具共享 prepared CSV、检测 JSON 和 3.0 JSONL 元数据发现范围。3.0 仅登记元数据，未执行物理路径及跨集隔离核查。
清理输出和报告由数据持有人保存在本地受控目录，不上传真实成员、标签台账或指纹。

## 数据适配器

数据适配器仅做 v1 元数据规范化，不签发训练或保护审核。示例配置位于 `configs/datasets/adapters/`；替换为已核作者标签映射，逐行明确 `source_release`、`organ` 和 `split`，不能把模型类名自动当作者真值。旧调用缺器官或依赖默认 `reference` 划分时须显式迁移，否则拒绝；未知组仍为 `unknown`，输入自称已核验/可训练/保护通过均不继承。父图、用途和保护证据仍须由正式准入流程绑定。

```powershell
.venv/Scripts/python.exe -m ml.agrivision_ml.dataset_adapter --adapter configs/datasets/adapters/cucumber.json --input <显式元数据.jsonl> --output <不存在的规范清单.jsonl>
.venv/Scripts/python.exe -m pytest tests/ml/test_dataset_adapter_guard.py tests/ml/test_dataset_adapter_cli.py -q
```

CSV、JSON 行数组及 JSONL 共用已有元数据读取器；不扫描图片、不改原件、不重划、不覆写已有输出。`training_allowed` 始终为 `false`，示例配置与规范化成功均不代表真实来源已获准。

### 配置接入示例：河南小麦叶片四标签

`configs/datasets/adapters/wheat-henan-leaf4.json` 通过现有接口声明来源记录 `zenodo:15621359`，按作者标签映射 Powdery Mildew→`wheat_powdery_mildew`、Leaf Rust→`wheat_leaf_rust`、Stripe Rust→`wheat_stripe_rust`、Wheat Leaf→`healthy`。最后一项仅为作者健康代理，不升级为病理阴性。

只增加配置即可复用核心函数和CLI，不新增小麦加载器或修改路由。实际行仍须显式给出匹配器官、合法划分、来源发布字符串及SHA；模板不代填器官，也不赋予训练许可。通用合成检查见 `tests/ml/test_dataset_adapter_sources.py`。

v1当前只检查行来源字符串非空且非占位，尚不将它与配置的来源记录逐项比对；配置也不绑定独立版本号、成员、许可或保护证据摘要。`id/task/crop` 等来源描述及回执要求是声明提示，不是核证。未知组仍为unknown，输出保持 `training_allowed=false` 和未准入。四标签归一化不证明来源已获授权或小麦八类可训，其余类别和全部准入条件仍需另核。

## 训练与冻结标签

共享训练器按配置冻结预期标签，在实际清理与过滤后检查train的正数支持集合。缺类、空集或意外类会在模型/GPU初始化或拟合前拒绝；验证集不能补训练支持，不自动缩类。
CV准备必须传冻结标签配置并绑定摘要。旧程序调用迁移为 `prepare(..., labels_file=...)` 与 `make_folds(..., expected_labels=...)`；缺少显式冻结坐标时拒绝，不从过滤后数据反推类别。已有旧计划须显式重新准备，不能篡改原记录。
缓存分片与局部编码不是完整训练集合，合法分片保持兼容；完整训练入口、每折和重放前仍独立核查。

```sh
python -m ml.agrivision_ml.train --help
python -m ml.agrivision_ml.cross_validation --help
python -m ml.agrivision_ml.calibrate --help
python -m ml.agrivision_ml.experiment_report --help
python -m ml.agrivision_ml.inference --help
```

## 受控对照与生产基线

[controlled_experiment.py](../ml/agrivision_ml/controlled_experiment.py)复用共享训练器，以 `configs/experiments/` 表达对照；默认只读计划，实际运行另需用途、输入、初始化及源码身份满足准入。
冻结构建与训练签发分开；研究产物不能靠改metadata变成发布包。方法或依赖改变后，旧批准不自动覆盖新源码。

```sh
python -m ml.agrivision_ml.controlled_experiment --help
python -m ml.agrivision_ml.dataset_admission --help
python scripts/production_baseline.py --help
```

生产基线分为plan、freeze、measure和report；必须使用合法访问范围、固定协议和可追溯证据。公开源码不附带可直接执行的真实保护输入或访问凭据。
新旧比较固定同题分母、标签、器官、曝光与统计口径，区分最佳/最终轮、同域、已见开发代理和真正独立外域；缺项记null，不能由0/0产生0误收。
CPU2单模型、条件链和完整用户路径分别计时，不能把分段P95相加；实际部署还需独立授权与共同回滚。

## 功能评估卡

EvalCard v2 只汇总功能证据，不给模型科学指标、L2/L3或田间质量背书。`configs/routing/eval_suite.json` 是明确标注的合成契约示例；`evidence_scope=synthetic-only` 的 PASS 仅表示调用者列出的合成检查通过。真实装载、API及视觉调用分别声明 `model-load`、`api-functional`、`vision` 类型，须在调用者本地套件中预先绑定相对 JSON 回执入口及 SHA256，并用 `--evidence-root` 显式限定根。装载另绑定 v2 描述符身份，API另绑定源码快照；缺回执、身份变化或类型降级均不产生真实操作 PASS。回执身份检查不能代替其出具者真实性审查，私有回执和绑定套件不入 Git，工具不启动这些操作。

```powershell
.venv/Scripts/python.exe -m ml.agrivision_ml.eval_card --suite configs/routing/eval_suite.json --observations <本次合成检查.json> --output <不存在的卡片.json>
.venv/Scripts/python.exe -m pytest tests/ml/test_eval_card_guard.py tests/ml/test_eval_card_cli.py -q
```

v1 无类型或仅凭 `passed` 的旧套件须显式迁移到 v2，不自动当成真实证据。卡片保留 `quality_gate_passed=false`、`field_verified=false`、`scientific_metrics=null`；功能失败写出 FAIL 卡片并以非零退出，已有输出不覆写。测试仅生成临时模拟回执，未请求真实服务、加载真实包或付费。
