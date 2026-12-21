# 宛田观叶 · AgriVision

日常维护只看两个入口：

- 本 README：使用、启动、构建、训练操作与部署指南。
- [模型与数据现状](docs/model-status.md)：当前病害诊断和作物分类使用的数据、处理、划分、训练、结果与已知限制。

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
tests/                       frontend / api / ml 检查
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
- 中央拍照入口识别作物种类；诊断入口按确认的作物调用病害模型。知识条目、模型中的类别和已通过验收的能力分别显示。模型是否可调用以 `/api/meta` 的 `ready` 与标签为准。
- 普通农业问题可直接询问。地区、生育期和补图按需提供，保存选填资料不会自动请求 AI；语音确认后先进入可编辑草稿，发送消息才请求回答。

后端配置模板为项目根 `.env.example`，微信模板为 `.env.wechat.example`。实际 `.env`、`.env.wechat.local` 和 `secrets/` 不提交到 Git、不打包到前端。

| 配置名 | 用途 |
| --- | --- |
| `AGRIVISION_MODEL_DIR` | 模型根目录，默认 `artifacts/models`，其下按任务放完整模型包 |
| `AGRIVISION_RUNTIME_DIR` | SQLite、病例照片等持久化数据，默认 `runtime` |
| `AGRIVISION_DEVICE` | `auto`、`cpu` 或训练/推理使用的设备 |
| `AGRIVISION_ALLOW_EXPERIMENTAL_MODELS` | 是否允许已验收的内部预览包；不能绕过包本身的开发隔离标记 |
| `AGRIVISION_ADMIN_PASSWORD_HASH` | 服务端管理员密码哈希；保留现有配置，不把明文写入文档 |
| `DEEPSEEK_API_KEY` | 放在服务端环境或 `secrets/deepseek.env`，只由后端使用 |
| `AGRIVISION_CORS_ORIGINS` | 允许访问 API 的网页来源；本地新增端口需要对应本地配置 |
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
```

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

本轮模型迭代先把数据/处理方案交给无聊天上下文的GPT-6.1 Sol独立评审，保存方案、判决、源码与输入哈希，再核对实现条件。方法、数据准入或预算有实质变化时重新评审；不以执行者自行填写的通过字段代替判决。当前开发入口分工如下：

| 用途 | 代码与输出 |
| --- | --- |
| 标签与可用数据目录 | `scripts/dataset_label_catalog.py`；输出作者标签、固定清单、模型包和采集目标的分层JSON/CSV，不相加为服务支持类别 |
| 已见外域错例内容审核 | `scripts/review_prediction_cases.py`；先固定有限选样与最终集元数据核对，再生成只显示编号的联系表；不改标签、分组或训练准入 |
| 萝卜固定train/val部分微调 | `scripts/radish_development.py`；配方 `configs/experiments/radish-20261206.json`；输出 `artifacts/experiments/disease_classification/radish/` |
| 萝卜既训候选的已见病例比较 | `scripts/radish_seen_case_evaluation.py`；默认`plan`只读元数据，`execute --closure <独立许可>`受600秒父进程硬超时控制，不重训或修改候选包 |
| 玉米/花生冻结骨干分组嵌套CV | `scripts/classification_group_cv.py`；`plan → features → fit` 分阶段；输出 `artifacts/experiments/disease_classification/paired-cv/` |
| 玉米田间来源适配 | `scripts/maize_field_development.py`；固定配方 `configs/experiments/maize-field-20261206.json`，沿用历史train/val，按来源分报，不读取原final图像 |
| 作物身份16→20类开发对照 | `scripts/crop20_development.py`准备固定元数据，`scripts/crop20_launch.py`执行；配方 `configs/experiments/crop20-20261206.json`；`crop20_runtime.py`处理唯一特征缓存与固定头拟合，`crop20_metrics.py`分角色汇总 |
| 作物身份保留旧16头对照 | `scripts/crop20_retained_head.py`；配方 `configs/experiments/crop20-retained-head-20261206.json`；输出 `artifacts/experiments/crop-identification/crop20-retained-head-20261206-r3/`，当前仅有分类头、logits和账本，未生成完整推理包 |
| 胡萝卜作者框相对定位诊断 | `scripts/carrot_disease/slicing_diagnostic.py`；输出 `artifacts/experiments/carrot-disease/`，不重训检测器 |
| 胡萝卜YOLO开发对照 | `scripts/carrot_disease/yolo_development.py` / `yolo_worker.py`；固定配方 `configs/experiments/carrot-yolo-20261206-bf16-resume1.json`，独立运行库 `.cache/yolo-runtime`，候选不供正常API加载 |
| 六类蔬菜超大JPEG审核缓存 | `scripts/review_large_jpegs.py`；唯一缓存位于该来源的 `working/`，不能当新增原图 |

再生当前标签目录只读取元数据，不打开原图：

```powershell
.\.venv\Scripts\python.exe -m scripts.dataset_label_catalog --output docs/local/r07-2026-12-06/label-catalog.json
```

同目录生成简洁CSV；其中模型包标签包括旧教师和开发候选，作者标签包括尚未准入的数据，采集目标不是已训练类别。不要将各层记录相加。

例如只生成分组CV元数据计划，不读取图片或启动训练：

```powershell
.\.venv\Scripts\python.exe scripts/classification_group_cv.py --stage plan --plan docs/local/my-cv-plan.json
```

这些入口当前绑定2026-12-06评审过的数据、权重和配方，不是任意数据的一键训练器。真实执行还需要本机的独立评审记录、条件闭合记录与共享资源台账；GPU阶段串行、执行预算含失败与IO，CPU分类头拟合使用独立进程。缺少记录时先完成评审，不照抄通过字段启动。萝卜按类别及类内组抽样；嵌套CV在每个拟合分区内均衡类别/组权重，并将同一原图的两个视图权重平分，验证只用干净原图。二者都不生成增强图片目录。

萝卜真实执行条件还须带完整的 `execution_code_sha256` 与 `execution_inputs_sha256`：分别精确匹配当前preflight的 `code`（脚本、完整配方、增强及采样实现）和 `inputs`。当前身份只供独立审核，不会自动生成许可；缺失、增减或变化均在CUDA检查及输出创建前拒绝。旧条件记录仍作历史证据，不能用于变更后的再次执行。

萝卜两份本地候选可用共享推理入口查看分数。训练原始metadata保存在候选内的 `metadata.training.json`，完整预览metadata只补标签名称、版本等标准字段，保留父SHA与开发标记；权重未改。将自己的待查照片放到 `.cache/my-radish.jpg` 后，例如：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.inference --bundle artifacts/experiments/disease_classification/radish/v2-20261206-partial/convnext_small --image .cache/my-radish.jpg --device cpu
```

该命令输出本地候选分数，拒识仍未校准。CV目录保存的是20份折内分类头及OOF开发结果；单一产品包的refit、校准和接入需另有明确评审范围，不能把折内头直接当现用包。

萝卜已见病例比较的val校准另存实验目录，没有写回上述候选。比较包含完整逐图logits、原角色、门槛锁、逐组指标和历史配对变化；其结果见模型现状，不可把旧病例改善当新独立田间通过。

胡萝卜YOLO对照沿用固定291张train/197张val，不读取151张final。默认计划只读元数据：

```powershell
.\.venv\Scripts\python.exe -m scripts.carrot_disease.yolo_development plan
```

该对照使用锁定的Ultralytics 8.3.236及YOLO11m COCO预训练，运行库隔离于主`.venv`；依赖与权重身份在配方中，不运行自动安装/下载。正式执行需要独立方法/实现闭包，父进程硬超时包含预检和IO；预先审核过的合成资源条件由程序检查，通过后直接训练。已开始的实验目录不可复用，旧失败尝试继续计入累计预算。`best-ema-fp32.pt`是开发检查点，不能重命名为正常API模型包。当前结果与发布状态见模型现状。

玉米适配的默认入口同样只查看元数据计划：

```powershell
.\.venv\Scripts\python.exe -m scripts.maize_field_development
```

实际`--execute --approval <本机独立审批JSON>`要求源码、数据、预训练与审批身份完全一致。Windows父进程用JobObject绑定本次训练和数据加载后代，累计3600秒预算，硬超时使用扣除失败尝试后的剩余额度；原图字节核验在审批后进行并计入预算，图像解码只在合成资源条件通过后开始。固定四类，按类别→来源→声明组→图片抽样，头部预热后仅微调末阶段；田间val选轮，原来源val单列回归。输出始终为开发候选，不通过修改标记接入正常API。

作物身份扩类对照需要本机精确prepared目录，以及开跑前独立批准的execution/resource两份记录：

```powershell
.\.venv\Scripts\python.exe -m scripts.crop20_launch --prepared <固定元数据目录> --execution <独立执行批准JSON> --resource <独立资源条件JSON>
```

入口没有自动安装、下载、重试或发布语义。资源条件预先审核，程序检查通过后直接执行；使用已针对16类适配的编码器冻结特征，分别保留原16头、重拟合16头和20头对照。ZIP中的原图按成员读取，不解压成第二套数据；特征仅缓存一份并绑定权重、代码、角色清单与payload SHA。新类采后器官、旧类、混合/质量压力病例分别计分；未知种类与田间叶片没有证据时保留未测状态。模型包仍由共用`build_model`严格恢复，部署资格另按模型现状核对。

保留旧头的后续对照直接复用同一特征缓存，只在CPU训练新增四行分类头。入口 `python -m scripts.crop20_retained_head --approval <独立执行批准JSON>` 检查精确输入/源码身份及启动前内存；实验ID已用过时拒绝重跑。先保存 `head-state.pt`、`logits.pt`、抽样账本和开发指标，数值门槛及内存条件均满足才尝试生成完整模型包。当前R3因土豆召回未达门槛而跳过合包，`head-state.pt`不能当作共享推理入口需要的 `weights.pt`。失败的两次内存预检、预算和最终结果均留在本机记录中。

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
