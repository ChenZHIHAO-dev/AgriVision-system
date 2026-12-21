# AgriVision 协作约定

修改前核对 `git status --short`，保留无关改动；读取路径上的嵌套约定。范围、接口或验收含义不明时先核实，仍有歧义再问用户。

| 工作范围 | 必须读取 |
| --- | --- |
| 共享前端、Web、App、微信；`tests/frontend` | [apps/client/AGENTS.md](apps/client/AGENTS.md)，再按其路由读平台专项 |
| API、鉴权、在线推理；`tests/api` | [services/api/AGENTS.md](services/api/AGENTS.md) |
| 模型、训练、预处理；`tests/ml`、数据/标签配置 | [ml/AGENTS.md](ml/AGENTS.md) |
| 数据来源、审核、工作集与血缘 | [data/AGENTS.md](data/AGENTS.md)，处理脚本同时读模型约定 |
| 安装、构建、数据与实验脚本 | [scripts/AGENTS.md](scripts/AGENTS.md)，模型脚本同时读模型约定 |
| round2冻结源码 | [scripts/crop_expansion_round2/AGENTS.md](scripts/crop_expansion_round2/AGENTS.md) |

## 文件与事实

- 使用、构建、部署命令归 [README.md](README.md)，模型与数据事实归 [docs/model-status.md](docs/model-status.md)，系统架构归 [docs/architecture.md](docs/architecture.md)，修改原入口，不另建重复说明。
- 进展、聊天、过程截图、临时报告放被忽略的 `docs/local/`；可再生缓存放 `.cache/`。供 README 等对外说明使用、需要入库的展示图放 `docs/images/`，每张的来源须可核实、不含个人信息，并在引用它的说明里写明来源和日期依据。新增的普通笔记在 `docs/local/` 下按主题建目录，目录名不带日期，并在 `docs/local/INDEX.md` 登记。新增的正式数据审核裁决和冻结的清单提案，按 `data/AGENTS.md` 的“3.0 清理后的数据集”一节分别放入 `data/reviews/` 和 `data/datasets/`。既有的冻结资料，以及代码或配置固定引用的路径及其输出，保留原位；迁移前另行核对引用关系和源码、输入的身份。管理员本机试用的模型和运行目录是例外，代码要求它们位于 `docs/local/` 之内。历史查 `artifacts/history.zip`，不因目录缺失复用旧实验名；AGENTS只存规则。
- 保留许可、署名、`docs/`三个来源/机器JSON及仍有价值的原图、审核、清单、模型和历史证据；未跟踪或被忽略不是删除依据。
- 数据、权重、上传文件、数据库、真实`.env*`、`secrets/`、依赖及产物不入Git；不以`git add -f`绕过忽略规则，提交前检查候选文件。

## 分支

- 长期只保留`main`；模型试错也当天提交，结束工作前把所在的主题分支推送到GitHub，不长期留在本机。不直接向`main`推送。
- 一项任务一个短期分支，从最新`main`建立，按`model/<主题>`、`ui/<主题>`、`feat/<主题>`、`docs/<主题>`命名，不设个人分支或长期开发分支。
- 提交的贡献者只能是owner本人：作者使用仓库配置的owner身份，提交信息不加任何共同作者行。
- 合并一律走PR：推送主题分支后开PR，说明写清做了什么、没做什么、跑过哪些检查及结果，并说明README和`docs/`是否需要同步；由Repo Steward做结构与文档同步检查；内容先由GLM-5.4自查，再交GPT-6.3Astra-主agent校对；结构检查通过且GPT-6.3Astra-主agent同意后，才由PR-check-and-merge合并到`main`并删除远端和本地的主题分支；其他智能体不执行合并。审核期间追加了新提交的，结构检查和内容校对都要针对最新提交重新确认；任何一方不通过时，在同一分支修改后重审，无法达成一致时交owner裁决。

## 执行与交付

- 命令从仓库根执行，复用`.venv`及npm workspace；整理与采集/训练/重划/候选启用/发布分别执行，整理本身不授权后者。
- 按影响范围验证，分别报告源码检查、构建、接口联调、模拟器/真机、生产发布；不为整理启动训练、最终测试或付费调用。
- 分开核对驻留进程、磁盘源码、云端`build_commit`和模型版本，不能只凭目录名或HEAD声明上线。
- 服务器边界见README；归档前列明范围、检查服务/软链接/回滚引用。用途不明先问，不移动活动目录、配置或用户数据。
