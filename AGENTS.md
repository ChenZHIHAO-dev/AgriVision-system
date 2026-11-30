# AgriVision 协作约定

## 适用方式

- 本文件只放全局规则。进入子目录前读取路径上的嵌套 `AGENTS.md`；子目录规则补充上层，冲突时在其作用域内优先。
- 修改前核对 `git status --short`，保留与当前任务无关的未提交改动。遇到目录用途、删除范围、接口语义或验收标准不明确，先核实，仍有歧义就问用户。
- 整理与模型迭代分开：整理不附带重训、重划数据、启用候选模型或发布业务变更。

## 按任务读取

| 工作范围 | 专项约定 |
| --- | --- |
| 共享前端、Web、App、微信 | [apps/client/AGENTS.md](apps/client/AGENTS.md)，再按其路由读取平台专项 |
| API、鉴权、在线推理；`tests/api` | [services/api/AGENTS.md](services/api/AGENTS.md) |
| 模型、训练、预处理；`tests/ml`、`configs/datasets`、`configs/labels` | [ml/AGENTS.md](ml/AGENTS.md) |
| 数据来源、审核、工作集、数据清单与血缘 | [data/AGENTS.md](data/AGENTS.md)；处理脚本同时读取 |
| 安装、构建、数据与实验脚本 | [scripts/AGENTS.md](scripts/AGENTS.md)；模型脚本同时读 `ml/AGENTS.md` |
| round2 冻结执行源码 | [scripts/crop_expansion_round2/AGENTS.md](scripts/crop_expansion_round2/AGENTS.md) |

`tests/frontend` 及跨目录修改要显式读取对应实现的专项约定，不能因为测试放在另一目录而绕过边界。

## 文件与 Git 边界

- 使用、构建、部署命令统一维护在 [README.md](README.md)；模型与数据事实统一维护在 [docs/model-status.md](docs/model-status.md)。修改事实时更新原入口，不另起重复说明。
- 开发进展、聊天摘录、截图、临时检查报告放 `docs/local/`（Git 忽略）；可再生临时文件放 `.cache/`。本地历史归档在 `artifacts/history.zip`，先查归档再判断文件是否丢失或实验名是否可复用。
- `AGENTS.md` 是版本化协作规则，不放流水账、密钥、当前训练进度或大段实验结果。
- 必须保留许可/署名文件，以及 `docs/` 下的三个机器与素材来源 JSON；不能按扩展名批量删除说明文件。
- 数据、权重、上传文件、数据库、实际 `.env*`、`secrets/`、依赖和编译产物不入 Git。不要用 `git add -f` 绕过忽略规则；提交前核对候选文件。
- Git 忽略不等于无价值。不得因为文件未跟踪就删除原图、来源许可、固定清单、审核结果、现用模型或历史证据。

## 验证与交付

- 命令默认从仓库根执行。使用现有 `.venv` 和 npm workspace；按改动范围运行专项检查，不为整理文档启动训练、最终测试或付费接口调用。
- 分别报告源码检查、构建、接口联调、模拟器/真机、生产发布的结果；任何一层通过都不能替代另一层。
- 本机驻留进程、磁盘源码、云端 `build_commit` 与模型版本分别核对；不能仅凭目录名或 Git HEAD 宣称线上已更新。
- 服务器目录与发布边界见 README。归档服务器文件前列出确切范围，检查服务/软链接/回滚引用；用途不明先问，不移动活动目录、配置或用户数据。
