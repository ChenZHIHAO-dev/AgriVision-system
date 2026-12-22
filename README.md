# 宛田观叶 · AgriVision

日常维护只看三个入口：

- 本 README：使用、启动、构建、训练操作与部署指南。
- [模型与数据现状](docs/model-status.md)：当前病害诊断和作物分类使用的数据、处理、划分、训练、结果与已知限制。
- [系统架构](docs/architecture.md)：各部分的关系、识别流程的现状与待实现事项。

历史实验、非现用权重、冻结证据和旧文档集中保存在 `artifacts/history.zip`，内部按项目根相对路径保存。需要追溯时直接在 ZIP 中查阅；要恢复文件，先解到临时位置，核对后再使用，避免覆盖当前 README、模型或数据。旧结果不作为当前已上线能力。

## 代码与协作入口

```text
AGENTS.md                    全局协作与 Git 边界
apps/client/src/             Web、App、微信共享的 Uni-app 源码
apps/client/AGENTS.md         共享前端规则，按任务读取 platforms 下的三端专项
services/api/                Python API；专项规则见本目录 AGENTS.md
ml/                          模型、训练与预处理；专项规则见本目录 AGENTS.md
scripts/                     安装、构建与数据脚本；专项规则见本目录 AGENTS.md
configs/                     数据来源、采集目标、标签与模型开发配方
knowledge/                   产品使用的知识、作物与资料 JSON
tests/                       frontend / api / ml 检查与仓库卫生检查（hygiene）
docs/architecture.md         系统架构：各部分关系、识别流程的现状与待实现事项
```

三端共用源码以同步 UI；`apps/client/platforms/{web,app,wechat}` 只保存各平台专项约定，不是三套独立工程。共享改动同时核对三端，平台能力通过现有条件编译处理。根约定与路径上的嵌套约定共同生效；平台专项由客户端约定明确要求读取。

Git 保留源码、锁文件、必要配置、协作约定、模型现状和第三方许可/来源记录。开发进展、聊天摘录、截图、临时检查及服务器整理报告统一放本地 `docs/local/`，不提交 GitHub。`docs/` 的三个 JSON 有机器索引或素材署名用途，继续保留；数据、权重、数据库和实际环境配置沿用忽略规则。

## 1. 本机启动

在 Windows PowerShell 进入项目，复用现有 Python 3.12 `.venv` 和 Node.js 24 环境。

```powershell
Set-Location -LiteralPath 'F:\college\AgriVision'
.\scripts\Start.ps1
```

打开 `http://127.0.0.1:8000/?mode=live`，接口说明为 `http://127.0.0.1:8000/docs`。停止使用 `.\scripts\Stop.ps1`。启动脚本记录自己的进程与启动时间，不需要手工结束所有 Python 进程。

首次安装依赖才运行 `.\scripts\Setup.ps1`；需要本机 CUDA 训练时用 `.\scripts\Setup.ps1 -WithCuda`。已有环境不用重复安装。安装源码不会自动获得训练图片或模型权重。

`Start.ps1` 读取 `apps/client/dist/build/h5/index.html`。修改前端后运行 `npm run build` 再启动；修改后端后重启服务。热更新开发使用两个终端：

```powershell
# 终端一：仅启动 API
.\scripts\Start.ps1 -ApiOnly
```

```powershell
# 终端二：启动网页热更新
npm run dev
```

打开 `http://127.0.0.1:5173/?mode=live`；Vite 把 `/api` 代理到本机8000。已有端口被占用时先核对对应服务；不要终止不属于本项目的进程。API 启动脚本还支持 `-Port` 和 `-PythonPath`。

## 2. 模式、账户与设置

- `preview` 为离线演示；示例结果和模拟回复不代表真实模型识别。
- `live` 请求实际 API。公开资料、资讯和健康状态可匿名读取；照片识别、语音转写、AI 问答和个人记录需要登录。网页/App继续使用管理员账户，密码自助注册关闭；微信手机号登录为预留Demo能力，默认不启用。
- 本机 URL 的 `?mode=live` 会明确选择该本机地址的同源 API。若本地网页要测试云端模型，使用下节的 live 构建设置或在「我的 → 设置」选择实际 API 地址，不使用这个强制本机参数。
- 网页和 App 的已保存连接设置可能优先于构建默认值；微信包的模式与地址由打包配置确定。不能用旧 `preview` 包测试云端模型。
- 默认拍照和诊断入口直接接收照片，不要求先选作物或器官。后端先检查画质，再判断作物和部位；证据匹配且病害包就绪才继续诊断。候选确认、作物纠正与补拍提示放在结果之后。旧手选API保持兼容；缺已验收器官头时明确提示待判断。知识条目、训练标签与验收能力分别显示，包是否可调用以 `/api/meta` 的 `ready` 与标签为准。
- 普通农业问题可直接询问。地区、生育期和补图按需提供，保存选填资料不会自动请求 AI；语音确认后先进入可编辑草稿，发送消息才请求回答。

后端配置模板为项目根 `.env.example`，微信模板为 `.env.wechat.example`。实际 `.env`、`.env.wechat.local` 和 `secrets/` 不提交到 Git、不打包到前端。

| 配置名 | 用途 |
| --- | --- |
| `AGRIVISION_MODEL_DIR` | 模型根目录，默认 `artifacts/models`，其下按任务放完整模型包 |
| `AGRIVISION_RUNTIME_DIR` | SQLite、病例照片等持久化数据，默认 `runtime` |
| `AGRIVISION_DEVICE` | `auto`、`cpu` 或训练/推理使用的设备 |
| `AGRIVISION_ALLOW_EXPERIMENTAL_MODELS` | 默认 `0`；为 `1` 时允许加载标为开发就绪（`development_ready`）的内部预览包，已验收（`validated`）的包不受此开关影响；`development_only` 的包始终不加载 |
| `AGRIVISION_ALLOW_EXPERIMENTAL_LEAF_GATE` | 默认 `0`；为 `1` 时启用实验性的选择性叶片路由，须同时开启 `AGRIVISION_ALLOW_EXPERIMENTAL_MODELS`，并且 API 只接受本机回环连接；不是正式识别路径 |
| `AGRIVISION_ALLOW_OWNER_LOCAL_TRIAL` | 默认 `0`；为 `1` 时启用管理员本机试用入口，加载 `owner_local_trial` 试用包，只说明模型能否加载，不代表质量验收通过；要求微信登录关闭、模型目录和运行目录是 `docs/local` 内不含链接的绝对路径，并且只接受本机回环连接和管理员会话 |
| `AGRIVISION_ADMIN_PASSWORD_HASH` | 服务端管理员密码哈希；保留现有配置，不把明文写入文档 |
| `DEEPSEEK_API_KEY` | 放在服务端环境或 `secrets/deepseek.env`，只由后端使用 |
| `AGRIVISION_CORS_ORIGINS` | 允许访问 API 的网页来源；本地新增端口需要对应本地配置 |
| `AGRIVISION_REVIEWER_IDS` | 独立审核记录接受的审核者标识，逗号分隔，由 owner 设置；未设置或留空（包括全是空白、全是逗号）时只接受原来的 `independent_gpt_6_1_sol`，不能用空值禁用全部审核者。设置后整体替换列表：列表里没有 `independent_gpt_6_1_sol` 时，已导出的试用模型包在接口上也会校验失败，因为接口使用同一个列表。该配置不能证明审核者身份；API 从环境或 `.env` 读取，检查审核记录的脚本从进程环境读取 |
| `VITE_DATA_MODE`、`VITE_API_BASE_URL` | 前端构建默认模式与 API 地址，API 地址只填协议和域名，不追加 `/api` |
| `AGRIVISION_WECHAT_APP_ID` | 微信联网包所属小程序 AppID；不放 AppSecret |
| `AGRIVISION_WECHAT_LOGIN_ENABLED` | 后端微信成员登录开关，默认 `0`；当前测试阶段保持关闭 |
| `AGRIVISION_WECHAT_APP_SECRET` | 后端专用微信密钥，仅放受保护环境或 `secrets/wechat.env`，绝不进入客户端 |

需要维护管理员哈希时，在交互终端运行 `.\.venv\Scripts\python.exe scripts/hash_admin_password.py`，按隐藏输入提示操作。仅修改受保护的服务端配置；不要把密码、哈希、令牌或密钥写到普通日志。更改管理员哈希配置会使旧会话失效。

微信当前未开通手机号能力、未上线，离线包仍使用明确标记的演示账号。真实接口保持关闭，联网包提示未开放并保留维护人员入口，不模拟已取得手机号。后续由用户主动触发手机号授权；已绑定用户可用新的微信凭证回登，不重复索取手机号。成员用稳定内部ID关联 `(AppID, OpenID)`，不按手机号自动合并账号；手机号只保留身份摘要及脱敏展示。昵称/头像在“我的”选填，未填写时使用编号昵称和默认头像。

预留接口为 `GET /api/auth/wechat/status`、`POST /api/auth/wechat`，头像昵称接口只对成员本人开放；状态的 `ready` 仅表示服务端开关和配置齐全，不代表微信后台能力或真机验收已通过。新用户需要手机号授权码；首次微信凭证返回需授权提示后，在用户同意手机号时再取新的 `uni.login` 凭证。昵称更新提供 POST 兼容微信请求方法，服务端同时保留 PATCH。接入真实能力前另行完成微信后台配置与真机联调；不因构建或mock测试通过而启用。

## 3. 网页、小程序和 App 构建

所有命令均在项目根执行。

| 命令 | 标准产物目录 | 用途 |
| --- | --- | --- |
| `npm run build` | `apps/client/dist/build/h5` | 网页；`Start.ps1` 使用此目录 |
| `npm run build:wechat` | `apps/client/dist/wechat/preview` | 微信离线演示工程 |
| `npm run build:wechat -- --live` | `apps/client/dist/wechat/live` | 微信实际 API 工程 |
| `npm run build:app` | `apps/client/dist/build/app` | Uni-app 原生打包资源，不是签名安装包 |
| `npm run build:pages` | `apps/client/dist/pages` | GitHub Pages 子路径的离线预览 |

实际联网网页/ App 构建示例：

```powershell
$env:VITE_DATA_MODE = 'live'
$env:VITE_API_BASE_URL = 'https://agriapi.zchenh.xyz'
npm run build
npm run build:app
```

微信联网构建从 `.env.wechat.local` 读取自己的 `AGRIVISION_WECHAT_APP_ID` 与 `VITE_API_BASE_URL`。使用专用 `build:wechat` 命令，它先校验临时产物，再更新开发者工具已导入的工程。不要同时进行多份 Uni-app 构建。

在微信开发者工具导入对应的 `live` 或 `preview` 目录，重新编译后再扫码。真实联网需在微信后台登记 API 的 request、uploadFile、downloadFile 合法域名，保持域名校验开启。App 通过 HBuilderX 的原生运行/签名流程安装。构建成功不等于微信审核、正式发布或真机相机、麦克风、键盘已验收。

`live` 和 `preview` 都是由共享源码生成的微信工程，不在其中修改业务代码。改 `apps/client/src` 后重建目标模式，并核对开发者工具实际打开的完整目录；只更新 `live` 不会更新工具里已打开的 `preview`。首次安装脚本默认生成离线 `preview`；底层 `npm run build:mp` 仅供构建包装器使用，不作为开发者工具的标准导入入口。

按钮图标的源文件和编译资源保留在 `apps/client/src/art` 与 `apps/client/src/static`。只有修改图标源后才运行 `npm run icons`；重新生成后仍需构建客户端。

## 4. 数据、训练与结果怎么查

| 目录 | 保留内容 |
| --- | --- |
| `data/<作物>/sources` | 原始图片、作者标签、下载身份与许可 |
| `data/<作物>/review` | 筛图、近重复与采集组审核决定 |
| `data/<作物>/prepared` | 本轮固定清单与实际标签；不是每轮复制图片的目录 |
| `data/crop-identification` | 作物种类识别的清单、扩类及叶片输入资料 |
| `data/_downloads` | 3.0 清理后的只读归档 |
| `data/catalog` | 3.0 清理后的来源（`sources`）、分类（`taxonomy`）与素材（`assets`）目录 |
| `data/reviews/<作物>` | 3.0 清理后的逐票与裁决（JSONL） |
| `data/datasets/<任务>/<作物>/<版本>` | 3.0 清理后的 `manifest.jsonl`、`splits.json`、`stats.json`、`provenance.json`、`rescan.json`、`evaluation-list-map.jsonl`、`fingerprint-gap.jsonl` 和 `freeze.json`（仅正式构建写出）；跨作物用 `all` |
| `data/quarantine` | 3.0 清理后存疑样本的原因和引用 |
| `data/cache` | 3.0 清理后可重建的缓存 |
| `artifacts/models/<任务>` | 供 API 查找的模型包；本地与云端包的版本可能不同 |
| `artifacts/experiments` | 开发模型的配方、权重、校准和结果；是否现用由模型汇总与 API 状态确认 |
| `artifacts/pretrained` | 原始预训练权重；与训练导出的任务包分开 |
| `configs/models` | 任务路径登记、2.0分类开发配方与待审验收标准 |
| `runtime` | 用户记录及上传文件；不属于训练集 |

从[模型与数据现状](docs/model-status.md)确认对应任务的 `data_root`、`manifest.csv`、`labels.json` 和模型包。多数病害工作集以 `prepared/images` 为图片根；萝卜和部分物种扩类清单则以项目根为 `data_root`，不能只看文件夹名字猜路径。

`data/` 的原始图片、来源与许可、审核身份和固定清单继续保留，不因整理说明而移动或重划。`artifacts/models/` 的本机运行包与 `artifacts/experiments/crop-expansion/round2/internal-preview` 的现用16类预览包继续保留，不能用历史包替换；本地与云端实际版本以报告和 `/api/meta` 核对。机器索引 `data/INVENTORY.json` 可用 `.\.venv\Scripts\python.exe scripts/inventory_training_data.py` 再生，只作路径与身份索引，不再另外生成 `MODEL-MAP.md`。

数据集规则见 [data/AGENTS.md](data/AGENTS.md)：每个原始来源/版本保留一份身份，审核和处理结果用清单表达父子关系；新实验引用已有原图或唯一工作图，不复制整套图片。`data/` 仅这份协作规则入 Git。只读核对工作集引用、共享图片与跨工作集划分关系：

```powershell
.\.venv\Scripts\python.exe scripts/audit_dataset_layout.py
# 需要本地明细时才写报告
.\.venv\Scripts\python.exe scripts/audit_dataset_layout.py --report docs/local/dataset-layout-audit.json
# 当前候选使用配置驱动入口；只读输入、不计算指纹，正式输出仍不构成训练准入
.\.venv\Scripts\python.exe scripts/build_clean_manifest.py --crop maize --version vYYYYMMDD-NN
# 配置驱动入口；先只读报告各类别、来源及两条用途线的可用行数
.\.venv\Scripts\python.exe scripts/build_clean_manifest.py --crop maize --report-only
.\.venv\Scripts\python.exe scripts/build_clean_manifest.py --crop wheat --report-only
# 诊断副本不冻结，全部行不可训练；输入可来自另一检出，输出只能在输出根的 docs/local/ 下
.\.venv\Scripts\python.exe scripts/build_clean_manifest.py --crop wheat --root F:/college/AgriVision --out-root . --allow-invalid --version vYYYYMMDD-NN
# 玉米历史等价检查：legacy 仅限诊断对照，不能生成新规则的正式清单
.\.venv\Scripts\python.exe scripts/build_clean_manifest.py --crop maize --root F:/college/AgriVision --out-root . --allow-invalid --rights-rule legacy --version vYYYYMMDD-NN
.\.venv\Scripts\python.exe scripts/compare_clean_manifests.py --reference F:/college/AgriVision/data/datasets/disease/maize/v20261222-04 --candidate docs/local/clean-manifest-diagnostic/maize/vYYYYMMDD-NN
```

作物配置见 [玉米](configs/datasets/clean-manifest/maize.json) 和 [小麦](configs/datasets/clean-manifest/wheat.json)：声明来源表及列映射/关联表、标签表、作者标签映射、器官、审核策略、保护清单和指纹。使用权只读取来源表 `data/catalog/sources.jsonl` 的 `allowed_uses`，两入口共用 `ml/agrivision_ml/source_evidence.py` 的证据契约，构建用途策略见 `scripts/clean_manifest/rights.py`；缺证据按未知处理，不能从原有 `rights_status` 推断允许。`--purpose research` 要求训练权覆盖研究；`--purpose production_candidate` 要求训练、分发、部署三项均允许且覆盖生产，按实际阻断用途记录待核或拒绝原因。统计不构成签发或发布授权。默认规则 `allowed-uses-v1` 只作用于新构建；旧玉米入口供历史复现使用。

输入的 `sha256` 一律按文件实际字节计算；标签表和作物配置另记 `lf_content_sha256`（CRLF 转 LF 后的内容标识），标签映射版本引用该内容标识，避免检出换行影响对照，同时保留原字节审计。正式构建必须有绑定父清单的冻结查重提案，写出与玉米相同的八个版本文件，保持 `training_allowed=false`；有 `admission.jsonl` 的版本一律禁止重建。小麦未完成审核时只读取现有盘点、连通组和隔离候选生成诊断，并标记没有冻结提案，不能转为正式版本。

当前审核规则为 `independent-models-v1`：接受结论还须有至少两个不同模型的明确支持且无未决反对，轮次名和统一 reviewer 描述不能代替模型身份。逐图审核记录的 `vote_metadata` 按轮次保存 `model_id`（模型身份，不能用 worker/运行编号代替）、`model_version` 和 `label_hidden: true`；同模型多轮只计一个支持模型。正向质量证据放在同记录的 `quality`，须有 `value: passed`、该样本 `sha256`、非空 `ref`、`reviewer`、`reviewed_at`；裁剪样本还须有与所选裁框一致的 `crop_box` 坐标数组。证据缺失或质量 unknown 的行不能用于训练，也不能从自动解码成功推断质量通过。配置中的 `legacy_evidence` 只在通用入口显式 `--rights-rule legacy --allow-invalid` 时使用，供旧版等价对照；默认诊断和当前正式构建均执行新门槛。任何已有 `freeze.json` 的正式目录都禁止写入，`--force` 也不例外，须选择新版本。

既有正式目录内容和该版本的 `data/reviews/`、`data/quarantine/` 派生记录也不得被覆盖，即使缺少 provenance 或签发记录；发生碰撞须选新版本。小麦保留 `source_path`、`source_sha256`、`source_group`、`source_url`；出现派生原件字段时必须有显式 `source_root` 解释原件路径，缺失按未知处理，不回退工作图根。读入和写出使用同一校验：provenance 将缺失、null、unknown、空白根记为 null，有效显式值（包括表示仓库根的空串）原样保留，不能通过写出补成已知身份。工作图 SHA256 与父原件摘要分别记录，不把来源分组冒充独立组。

来源证据契约为 `agrivision-source-evidence/1`，结构见 [data/AGENTS.md](data/AGENTS.md)。每个配置来源须显式固定 `source_release`、`publication_id` 和 `catalog_record_sha256`，缺失时只统计待核，不能自动从当前来源表补齐。每用途路径支持 `evidence_file`、`evidence` 和旧 `evidence_path`；同时提供时规范化路径集合必须相同，重复或冲突拒绝。每用途 `evidence_sha256` 固定预期摘要，并须与已核对发布记录的该用途证据列表一致。版本、原件身份、预期摘要或发布身份错绑时整个来源按未知处理；脚本只读取元数据/证据文件，不为此读取图片、解压归档、生成授权或修补真实来源表。当前玉米和小麦配置尚无已核实的发布身份锚，不能凭现有许可字符串放行。

同一图片在不同清单中被引用不代表存了多份；跨任务的 train/test 复用须显式说明，不能称为新的端到端独立验收。审计不删除文件、不改划分，也不代替重新计算图片内容哈希。

新取得ZIP原包可直接在包内逐图检查CRC、解码、字节/EXIF-RGB像素重复与尺寸，不解压出第二套数据树；作者目录只作为待核标签，独立采集组仍需审核。输出为小型 `images.csv` 和 `summary.json`，拒绝覆盖非空报告目录。先读已有报告，来源或审核阶段改变时再使用明确的新报告位置：

```powershell
.\.venv\Scripts\python.exe scripts/audit_source_archive.py --help
# --archive 指向已下载完的原包；--output 指向该来源的新审核报告目录
```

2.0先整理原始数据：按作物列常见病害/症状与器官缺项，再收集全球对应来源，审核可用原图、类别、来源和采集组，最后决定增强与训练方案。地域作为来源属性记录，不按托管平台猜产地。公共数据集、农技/科普网页和博客照片可登记候选；逐图核原病名与来源，一篇文章不能自动作为统一标签。七种作物的采集目标分别在 `configs/datasets/targets-v2/<作物>.json`，包含主要病害、虫害及非病原鉴别，均为采集目标而非已训练类别；新来源队列在 `configs/datasets/v2-candidates.json`。登记/取得元数据不等于原图已取得或可用于训练。

`configs/models/workspaces.json` 登记八个任务的代码、数据根、真实标签、训练入口、配方及本机包位置。`model_workspace.py` 只读小型清单/元数据，按类别列出各划分的原图数和声明组数；不会打开图片、搬文件或训练。打印新分类开发命令时，还核对磁盘与历史ZIP中的实验名：

```powershell
.\.venv\Scripts\python.exe scripts/model_workspace.py --task disease/maize
# 仅生成参数清单，不执行训练；先完成原始数据与标签审核
.\.venv\Scripts\python.exe scripts/model_workspace.py --task disease/maize --plan v2-balanced-001
```

新通用分类对照的配置在 `configs/models/classification-v2.json`，输出按 `artifacts/experiments/<任务>/<作物>/<实验ID>` 保存；每次实际参数另写入输出包的 `metadata.json.training_config`。网络定义仍共用 `ml/agrivision_ml/model.py`，架构ID在同目录 `__init__.py`；换网络不需要复制一份小麦/玉米训练器。胡萝卜检测、萝卜旧冻结特征试验与作物保留蒸馏继续使用登记的专用入口，受冻结清单约束的源码保持原身份；已确认退役的工具从历史归档追溯。

同数据/336输入的萝卜冻结表征配对入口为 `python -m scripts.radish_representation`，默认只生成元数据计划；实际执行必须提供与当前源码、输入和预算完全匹配的独立审核记录，不复用失败实验目录。

模型代码按职责查找，入口约定见 [tasks/AGENTS.md](ml/agrivision_ml/tasks/AGENTS.md)：

| 任务或作物 | 唯一实现位置（相对 `ml/agrivision_ml`） |
| --- | --- |
| 作物种类审核 | `tasks/crop_identification/review.py` |
| 跨作物病害审核 | `tasks/disease/review.py`；原 `crop_review` 实际属于病害 |
| 小麦专属准备 | `tasks/disease/wheat/prepare.py` |
| 黄瓜、花生来源适配 | `tasks/disease/{cucumber,peanut}/sources.py` |
| 番茄来源与台湾外源审核 | `tasks/disease/tomato/{sources,taiwan}.py` |
| 真正共用的读图、分组、划分与来源传输 | `preprocessing/` |
| 通用分类训练、校准、推理 | `train.py`、`calibrate.py`、`inference.py`，以明确清单/标签区分任务与作物 |

旧模块路径保留兼容入口，实际实现只有一份。玉米等复用通用算法，通过作物配置区分，不另外复制训练器；萝卜、胡萝卜、叶片改进和 round2 的冻结执行源码保持身份，已退役辅助工具见卫生清单。审核命令可能写筛选表，即使参数名是 `--check` 也要先读帮助；无参数解析的花生来源和台湾审核入口不通过附加 `--help` 试探。

训练流程按以下顺序执行：

1. 核来源、许可、标签含义和重复图片；确定同一植株/叶片/拍摄批次的组身份，固定清单与哈希。
2. 先隔离最终测试，再在开发池中分训练与验证。训练集更新模型；验证集在训练过程中评估、选最佳轮/方案和校准；验证阶段不反向更新网络。最终测试不参与这些选择。
3. 原清单的 `split` 是实际身份。分组交叉验证的外层训练池另外分内层训练/验证，原最终测试不加入五折。
4. 每个开发轮次使用一个明确的新实验目录和一份配方。旧实验移入ZIP后，磁盘上路径不存在也不表示实验名没用过；先查ZIP，避免复用归档实验名。保留失败结果，不以覆盖旧结果、随机拆同叶连拍或重复查看最终集制造提升。
5. 选型和阈值固定后才做最终评估，分别报告总体/逐类指标、来源、组数、接受覆盖率与未知症状误收。已用于排错的最终图不能再次作为全新独立验收。

分类共用入口已核对存在：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.train --help
.\.venv\Scripts\python.exe -m ml.agrivision_ml.cross_validation --help
.\.venv\Scripts\python.exe -m ml.agrivision_ml.calibrate --help
.\.venv\Scripts\python.exe -m ml.agrivision_ml.experiment_report --help
.\.venv\Scripts\python.exe -m ml.agrivision_ml.inference --help
```

`train` 要求 `--data-root --manifest --labels --output`，具体架构、尺寸、补边、增强和优化参数使用该开发轮次配方。`calibrate` 只读 `val` 并更新包的校准信息；`experiment_report` 默认是 `val`，正式查看某个划分时显式写 `--split val` 或 `--split test`。`inference` 使用 `--bundle --image --device` 查看单张候选，不是新准确率测试。胡萝卜检测器、冻结特征试验与16类保留微调有各自的执行配方，不套用同一个分类命令；当前情况查[模型与数据现状](docs/model-status.md)，旧执行配方和冻结结果在 `artifacts/history.zip` 的原项目路径中追溯，不再另设分散的阅读入口。

新分类对照可显式使用 `--sampling class-group --class-weight-power 0 --augmentation field`：在训练中按类别、类内采集组均衡抽样，每次在线抽取轻度光照/模糊等变换，期望类别比例接近1:1；不保证每小批严格相等，也不增加独立原图/植株数。`class` 只按类别均衡；旧默认 `shuffle` 和原损失权重保留。验证/测试不重采样、不随机增强。训练日志分别记录抽取与参与前后向的类别次数，AMP成功更新次数另记；训练拒绝覆盖非空输出目录。

`configs/models/acceptance-v2.json` 集中记录拟议开发门槛、逐类/来源/器官/未知拒识和真实田间证据要求。它是待审项目标准，不会自动放宽旧冻结标准或将模型标为可发布；分类Macro-F1与检测AP分开验收。增强、伪标签或合成照片不能进入真实验证/最终验收集。

模型的数据准入、分组、增强和训练预算先由 owner 指定的独立审核者在无聊天上下文的情况下独立评审；审核者标识须在环境变量 `AGRIVISION_REVIEWER_IDS` 接受的列表内，未设置或留空时只接受原来的 `independent_gpt_6_1_sol`。此时仍接受原来的标识，已导出的试用模型包继续有效，因为接口校验试用包时不涉及这些源码文件的哈希；但脚本的审核记录绑定了源码哈希，此前按旧源码哈希签发的审核记录不能再用于脚本，需要按新的源码重新审核。启用新的审核者须由项目显式配置并整体替换列表，例如 `independent_gpt_6_3astra`、`independent_gemini_neon`，新审核者使用自己的标识；该配置由 owner 设置，只决定接受哪些标识，不能证明审核者的身份。评审流程与记录要求见 [ml/AGENTS.md](ml/AGENTS.md)。保存方案与输入/源码身份，再执行获准范围。当前入口及输出位置以 `configs/models/workspaces.json` 为准，主要命令如下：

| 用途 | 入口与配方 |
| --- | --- |
| 标签与可用数据目录 | `scripts/dataset_label_catalog.py`；区分作者标签、工作集、候选与服务支持 |
| 已见错例审核 | `scripts/review_prediction_cases.py`；固定审核范围后生成编号联系表 |
| 萝卜部分微调／已见病例比较 | `scripts/radish_development.py`、`scripts/radish_seen_case_evaluation.py`；`configs/experiments/radish-20261206.json` |
| 单叶受控阶梯／GPU互斥 | `scripts/classification_ladder.py`；`configs/experiments/leaf-ladder.json`；默认仅输出身份计划，实际执行需要匹配阶段审核收据 |
| 大Teacher离线特征／CPU头 | `ml/agrivision_ml/teacher_features.py`；`configs/experiments/radish-dinov2-large.json`、`radish-bioclip.json`、`radish-dino-normalized.json`；不扩充在线架构，原图只提一次特征，重拟合复用缓存 |
| CPU与可选INT8对照 | `ml/agrivision_ml/benchmark.py`；显式`--split train`或`val`、`--threads 2`及新`--output`，可选`--onnx-qdq`；校准只用train、质量只报val，ONNX图不包含OOD |
| 玉米田间适配／分组CV | `scripts/maize_field_development.py`、`scripts/classification_group_cv.py`；`configs/experiments/maize-field-20261206.json` |
| 作物扩类／保留旧头 | `scripts/crop20_development.py`、`scripts/crop20_launch.py`、`scripts/crop20_retained_head.py`；对应crop20配方 |
| 胡萝卜历史定位对照 | `scripts/carrot_disease/develop_optima.py`、`scripts/carrot_disease/slicing_diagnostic.py`、`scripts/carrot_disease/yolo_development.py` |
| 超大JPEG有界审核 | `scripts/review_large_jpegs.py`；使用来源的唯一审核缓存 |
| 保存预测诊断 | `scripts/model_iteration_diagnostics.py`；`configs/experiments/model-v3-diagnostics-20261212.json` |

再生标签目录仅读取元数据，报告写入本地忽略目录：

```powershell
.\.venv\Scripts\python.exe -m scripts.dataset_label_catalog --output docs/local/label-catalog.json
```

只生成分组CV元数据计划，不读取图片或启动训练：

```powershell
.\.venv\Scripts\python.exe -m scripts.classification_group_cv --stage plan --plan docs/local/my-cv-plan.json
```

复算固定保存预测，要求本机原有清单、产物和独立评审文件存在且SHA一致；输出使用新目录：

```powershell
.\.venv\Scripts\python.exe -m scripts.model_iteration_diagnostics --config configs/experiments/model-v3-diagnostics-20261212.json --output docs/local/my-model-diagnostics
```

上述历史入口绑定各自固定配方，不能直接换数据当通用训练器。实际执行参数、精确批准、资源边界及失败尝试记录随配方和本地执行证据保存；源码/输入变化后旧批准失效。GPU阶段串行，不重置已有实验或下载预算。诊断不构造编码器、不回放图像；无未知队列的任务保持未测，已见病例不恢复独立验收身份。

大Teacher入口用`--phase profile`、`extract`、`fit`分别生成精确身份；未加`--execute --approval <收据>`时只读取元数据与校验值。DINO-L使用本地timm权重，BioCLIP 2只加载视觉塔；两者不导出重复骨干。`fit`只在train拟合并由固定val选C，最终图像不参与。可选BioCLIP、ONNX依赖放隔离训练环境，普通API不依赖它们。前景掩码是单份可再生缓存；通用saliency不能直接当作已经验证的叶片分割或器官真值。

共享分类训练器可通过`--distillation`读取已审核的JSON配方，须同时使用`--development-only`。配方绑定训练清单、Teacher训练目标NPZ及元数据的SHA，并声明蒸馏温度与三项损失权重；可绑定原Teacher的来源均衡配方，沿用分来源验证选轮。Teacher不驻留GPU，训练投影单独保存，在线仍只加载标准Student的`weights.pt`和`metadata.json`。普通CE默认行为不变；实际训练仍须独立审核数据、配方和预算。

胡萝卜主线为清晰叶片近照分类，旧OPTIMA/YOLO俯拍区域定位另保留研究身份。叶片类别、健康参考、未知异常和采集组须先审核；模型与数据的实际进展见[模型现状](docs/model-status.md)。

已退役的一次性工具见 `configs/hygiene.json`；原字节与移除清单在 `artifacts/history.zip` 的 `_cleanup/hygiene-20261212.json`。旧土豆24图请求批次已经结束，失败结果及预算保留；后续采集使用新的有界方案，不恢复旧入口重置额度。历史执行前说明也在该批归档的 `before/README.md` 中，查阅时不覆盖现有文件。

现用包必须成对保留 `weights.pt` 与 `metadata.json`，并保留标签顺序、输入处理、温度、门槛和版本。`development_only=true` 包不供 API 正常调用；不要手工改状态字段来代替质量验收。内部高分、独立来源结果和田间验证分开解释。

胡萝卜新增开发入口 `scripts/carrot_disease/develop_optima.py`，配方为 `configs/experiments/carrot-lr-earlystop.json`。它仅使用固定 train/val，保留最终日期；先只读查看计划：

```powershell
.\.venv\Scripts\python.exe scripts/carrot_disease/develop_optima.py --stage plan --output artifacts/experiments/carrot-disease/my-new-experiment
```

实际开发按 `preflight → lock → train` 使用同一个新输出目录，实验名先查历史记录，不复用已开始/完成的目录。预检只用训练批次并丢弃权重；锁定输入、源码和配方后训练。当前候选在第4、8轮结束降低学习率，第12轮起才允许早停，最多20轮；记录四项检测损失、实际学习率及原图面积分桶验证指标。入口没有 final 阶段，输出始终隔离为开发候选，不新增健康或其他病种能力，也不自动发布。旧两份检测训练脚本保留原字节，继续用于追溯历史实验。

## 5. 语音输入

依赖和模型均已存在时直接复用。需要在新环境准备可选 ASR 时：

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-speech.txt
.\.venv\Scripts\python.exe scripts/prepare_speech_model.py
```

默认包在 `artifacts/models/speech/sensevoice-small-int8`，可用 `AGRIVISION_SPEECH_MODEL_DIR` 指定；`AGRIVISION_SPEECH_THREADS` 控制 CPU 线程。准备脚本验证官方包、权重和词表哈希，并保留模型来源与授权文本。

`GET /api/meta` 的 `speech.ready` 表示接口是否可用。`POST /api/speech/transcriptions` 需要登录，上传字段为 `file`；实际接收16位 PCM WAV、单/双声道、8–48kHz、0.3–60秒、最多8MiB。录音只用于本次转写，不写入病例或训练集；识别文字先留在可编辑草稿。网页麦克风需 HTTPS 或 localhost 及用户权限，微信/App 另需平台权限和真机验证。

## 6. 云端更新与模型接入

现用网页为 `https://agrivision.zchenh.xyz`，API为 `https://agriapi.zchenh.xyz`。本机 SSH 别名为 `2v4ali`。服务器采用单进程 CPU API；代码与环境在 `/opt/agrivision`、`/opt/agrivision/.venv`，服务为 `agrivision-api.service`，数据在 `/var/lib/agrivision`，受保护配置在 `/etc/agrivision/api.env`。

服务器家目录 `/home/admin/projects/` 只提供项目导航链接：`agrivision` 指向 `/opt/agrivision`，`paperloom` 指向独立的 `/opt/paperloom`。家目录 `README.md` 说明项目位置；实际部署目录不搬迁。Paperloom当前由 `/opt/paperloom/docker` 的Compose项目管理，容器 `paperloom-app-1` 发布8091端口，已核对running/healthy及`unless-stopped`重启策略；旧截图中的`paperloom.service`已不是当前管理入口。两项目共享Caddy的HTTPS入口；农业项目维护不修改Paperloom容器或重启共享代理。

更新顺序：本地检查并固定提交 → 上传/快进已确认源码 → 在隔离运行目录核对接口与模型状态 → 发布完整 H5 到 `/var/www/agrivision-releases/<提交号>` → 原子切换 `/var/www/agrivision` 软链接 → 重启并检查 API。保留上一版完整网页、源码和受限配置以便回退。网页目录不包含数据集、模型、源码、环境配置或密钥。

模型更新另外处理：在暂存位置校验完整包和 SHA，做 CPU 加载与必要兼容检查，通过独立质量验收后再替换任务目录。网页代码更新不会自动补齐模型；模型包与代码版本分别核对。云机使用 CPU 版框架，不安装训练用 CUDA 包；识别并发和 Torch 线程按已有资源配置，不靠增加 worker 重复加载网络。

每次部署检查两个域名的 `/api/health` 与 `/api/meta`：前者的 `build_commit` 是实际运行源码，后者是各模型真实版本、标签和ready状态。只改业务代码时保留现有模型、数据库、管理员配置与外部服务密钥。

服务器保留现用代码、模型、持久数据及必要回滚版本。每次农业部署使用独立暂存目录 `/tmp/agrivision-deploy-<发布号>/`，不要向 `/home/admin` 散放通用名称的包、脚本或计划文件。部署完成后，核对暂存范围、服务/软链接/回滚引用，再清理已使用完的传输副本；仍有独立追溯价值的内容才下载到本机被忽略的 `artifacts/`，核验完整性后处理远端原件，不为可再生副本重复建立归档。可复用的部署规则整理进源码仓库；历史包、配置备份和候选权重不直接上传 GitHub。清单与处理记录留在本机 `docs/local/`。

## 7. 日常检查与排障

仓库卫生检查不构建客户端、不训练或部署：

```powershell
npm run check:hygiene
npm run test:hygiene
# 每个新checkout启用本仓库提交卡点；已有自定义hook时保留并提示整合
npm run setup:hygiene
# 提交前核对暂存区的文件名和Markdown链接（读取索引版本）
npm run check:repository:staged
# Python死代码辅助报告，需核对兼容参数和测试替身
npm run audit:python
```

首次准备开发工具使用 `uv pip install --python .venv/Scripts/python.exe -r requirements-dev.txt` 及 `npm ci --ignore-scripts`；现有环境不用重复安装。`check:hygiene` 串行运行命名/链接/冻结身份校验、Knip产品入口分析和Ruff F401/F841；Ruff优先使用项目`.venv`，CI使用已配置的Python。Knip从`pages.json`读取实际页面，显式保留App、类型声明和音频worklet，不执行Uni-app的Vite插件。

新增/改名源码及测试禁止`_old`、`_bak`、`_copy`、`_v[0-9]`；原冻结清单及其25个逐项SHA验证通过的快照保留例外。`configs/hygiene.json`禁止退役源码回流；不更新旧冻结哈希来掩盖变化。Markdown普通/图片/引用式本地链接均检查，暂存模式以Git索引判断目标存在，代码块中的示例不当真链接。独立`hygiene.yml`在push/PR执行；Python冻结训练源码不自动格式化，公共兼容导出保持显式再导出。

Vulture是补充发现命令，未纳入硬性CI：现有图像接口的兼容查询参数和测试替身形参仍可能报告未使用，不能据此删接口参数或放宽测试。硬卡点由上述Ruff、Knip及卫生脚本承担。

```powershell
npm run typecheck
npm run test:frontend
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/verify_local_pipeline.py
```

`verify_local_pipeline.py` 默认只读健康信息并检查匿名访问边界；加 `--username admin` 会隐藏输入密码，创建并清理本次测试记录。只有显式加 `--exercise-provider` 或 `--web` 才请求外部问答服务并消耗用量。用 `--base` 可以指定本地或云端入口，不在命令中放密码。

遇到故障先按入口检查：

- 网页无法打开：检查 `runtime/server-error.log`、8000是否为本项目服务、H5标准产物是否存在。
- 资料空白或联网失败：检查preview/live、实际API地址、浏览器保存设置、CORS及微信合法域名；本地任意静态端口并不自动拥有云端CORS权限。
- 显示模型准备中：检查 `/api/meta`、模型根目录、包完整性及依赖；资料卡数量不代表训练类别数量。
- 401先重新登录；429等待额度/并发释放；语音503检查`speech.reason`。不要将登录或网络错误解释为模型预测结果。

本项目源码使用 [LICENSE](LICENSE) 与 [NOTICE](NOTICE) 声明的非商业许可。数据、图标、照片、预训练/派生权重分别遵守各自来源授权；保留 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、许可、作者署名和必要来源表，不能因整理文档一并删除。
