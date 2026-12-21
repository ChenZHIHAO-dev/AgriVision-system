# 系统架构

最后更新：2026-12-22（依据 `main` 提交 `0675da6` 的源码与配置；第 5 节对照表的更新见变更记录末行）。

本文件说明 AgriVision 由哪些部分组成、它们如何连接，以及拍照识别从上传到出结果的实际流程。命令见根目录 [README.md](../README.md)，各模型的版本、指标与数据规模见[模型与数据现状](model-status.md)，这里不重复。每个阶段结束时更新本文件，并在末尾的“变更记录”加一行。

写法约定：

- “现状”只写从代码和配置中读到的内容。读不到或本次没有核对的，写“未核实”。
- “已决定、待实现”与“现状”分开写，不把决定写成已有能力。
- 本机磁盘上的模型包、云端实际运行的版本、驻留进程是三件事，分别核对，不能互相代替。

## 1. 系统概览

产品名“宛田观叶 · AgriVision”，版本号 `1.5.0-beta.8`（见 [package.json](../package.json) 与 [application.py](../services/api/app/application.py)）。用户拍下作物照片后得到逐张的识别回执，可以补充照片和种植信息，再用文字或语音向 AI 问答，并查阅病虫害知识和登记产品。

| 部分 | 位置 | 作用 |
| --- | --- | --- |
| 客户端 | [apps/client](../apps/client/AGENTS.md) | Web、App、微信小程序共用的 Uni-app、Vue、TypeScript 源码 |
| 服务端接口 | [services/api](../services/api/AGENTS.md) | FastAPI 应用，负责鉴权、额度、画质检查、调用模型、保存记录、问答和语音转写 |
| 模型库 | [ml/agrivision_ml](../ml/AGENTS.md) | 网络定义、预处理、训练、校准、未知拒识和单张推理；服务端直接复用其推理代码 |
| 数据 | [data](../data/AGENTS.md) | 原始来源、审核决定和固定清单；除 `AGENTS.md` 外不入 Git |
| 脚本 | [scripts](../scripts/AGENTS.md) | 安装、启动、构建、采集、审核和实验入口 |
| 配置 | [configs](../configs/models/workspaces.json) | 标签、数据来源、采集目标、实验配方和任务登记 |
| 知识 | [knowledge](../knowledge/cards.json) | 资料卡、作物目录、作物别名、资讯和登记产品 |
| 测试 | [tests](../tests/conftest.py) | `tests/api`（22 个文件）、`tests/ml`（93 个）、`tests/frontend`（21 个）、`tests/hygiene`（1 个） |

运行时数据与源码分开：

- 模型包默认放在 `artifacts/models/<任务>/`，由 `AGRIVISION_MODEL_DIR` 指定。
- 记录、对话、会话和病例照片放在 `runtime/`，由 `AGRIVISION_RUNTIME_DIR` 指定。数据库是一个 SQLite 文件 `agrivision.sqlite3`，照片按 `runtime/images/<记录ID>/<图片ID>.jpg` 保存（见 [store.py](../services/api/app/store.py) 与 [application.py](../services/api/app/application.py)）。
- 病例照片和对话属于运行数据，不进入训练集。

外部依赖只有一处：AI 问答调用 DeepSeek 接口（模型名 `deepseek-flash`、`deepseek-v4-pro`，见 [chat.py](../services/api/app/chat.py)）。语音转写用本机的 SenseVoice 模型，不调用外部服务。

## 2. 客户端

### 共享源码与三端的关系

- 三端共用 `apps/client/src/` 一份源码。`apps/client/platforms/web`、`app`、`wechat` 下各只有一份专项约定，没有独立的业务代码。
- 应用只有一个页面 `pages/index/index`（见 [pages.json](../apps/client/src/pages.json)），其余是 `src/components/` 下的组件和 `src/lib/` 下的函数库。
- 平台差异通过 `H5`、`APP-PLUS`、`MP-WEIXIN` 条件编译处理，例如会话存储和连接设置的读取（见 [transport.ts](../apps/client/src/lib/transport.ts)）。
- 客户端有两种模式：`preview` 是离线演示，`live` 请求真实接口。连接方式的优先顺序是：本机地址带 `?mode=live` 时强制使用同源接口，其次是已保存的设置，再次是构建时的默认值（见 [bootstrap.ts](../apps/client/src/lib/bootstrap.ts)）。微信包的模式和地址由构建固定，不能在界面里改。
- 每个请求带 `X-Client-ID` 和登录令牌。服务端会用登录身份覆盖 `X-Client-ID`，所以它只是请求标识（见 [access.py](../services/api/app/access.py)）。

### 拍照诊断入口的当前流程

1. 用户从拍照入口选图或拍照。`live` 模式下需要先登录。
2. 客户端把照片上传到 `POST /api/cases`，不带作物和部位（见 [index.vue](../apps/client/src/pages/index/index.vue) 的 `startCase`）。补充照片和对话内加照片同样不带作物。
3. 服务端返回整条记录，客户端在 [RecognitionResult.vue](../apps/client/src/components/RecognitionResult.vue) 显示结果，并按状态提供后续操作：
   - 作物可信、等待确认时，显示“确认某作物并识别”和“更换作物”。
   - 作物不可信时，直接显示两个模型候选、可搜索的作物列表和“不确定/其他”，不会自动提交排在前面的作物。
   - 真实照片（非演示）还提供“更换作物”或“识别错了？更正作物”，打开同一个可搜索列表；没有就绪病害模型的作物在列表中标为“暂不支持”。
   - 这些操作都调用 `POST /api/cases/{记录ID}/images/{图片ID}/crop`，服务端用已保存的照片重新识别，不需要再次上传。选择“不确定/其他”时不调用模型，也不认定作物，并清除这张照片和记录上已有的病害结论、叶片确认和管理员试用标记。提交后页面先隐藏旧结果并显示处理中；成功时对话里关联的旧识别回执被标为已被取代（保留作历史），失败时显示“未完成”并保留原结果，由用户决定是否重试。
   - 部位识别头（器官识别）未经模型认证时，普通用户确认作物后看到“已确认作物，当前暂无法验证叶片，病害识别暂不可用”，不提示重拍。本机管理员试用中会多一个默认不勾选的“我确认这是该作物的清晰叶片照片”。
4. 另有一个独立的“识别作物”入口（[CropIdentificationDialog.vue](../apps/client/src/components/CropIdentificationDialog.vue)），调用 `POST /api/crop-recognition`，只判断作物种类，用户确认后再进入诊断。

服务端仍支持上传时带 `crop` 和 `organ` 的旧接口，但当前客户端的三处上传都没有传这两个字段。

## 3. 服务端接口

### 主要接口

除标注“公开”的以外，所有 `/api/` 接口都需要登录。路由集中定义在 [application.py](../services/api/app/application.py)，账户和语音接口分别在 [account_routes.py](../services/api/app/account_routes.py) 与 [speech_routes.py](../services/api/app/speech_routes.py)。

| 类别 | 接口 | 说明 |
| --- | --- | --- |
| 状态 | `GET /api/health`（公开） | 应用名、版本、`build_commit` |
| 状态 | `GET /api/meta`（公开） | 各病害模型和作物模型的 `ready`、标签、版本，语音是否可用，知识条目数 |
| 知识 | `GET /api/knowledge`、`GET /api/knowledge/{id}`（公开） | 资料卡检索与详情 |
| 账户 | `POST /api/auth/login`（公开） | 管理员登录 |
| 账户 | `POST /api/auth/register`（公开） | 固定返回 403，不开放自助注册 |
| 账户 | `GET /api/auth/wechat/status`、`POST /api/auth/wechat`（公开） | 微信成员登录，默认未启用 |
| 账户 | `GET /api/auth/me`、`POST /api/auth/logout`、`POST /api/auth/guest/end` | 当前账户、退出、结束临时记录 |
| 账户 | `GET /api/admin/status` | 仅管理员可读的服务配置摘要 |
| 作物 | `POST /api/crop-recognition` | 单张照片的作物识别，不建立记录 |
| 记录 | `POST /api/cases`、`GET /api/cases`、`GET /api/cases/{id}`、`DELETE /api/cases/{id}` | 新建识别记录、列表、详情、删除 |
| 记录 | `POST /api/cases/{id}/context` | 补充地区、生育期、品种等选填信息 |
| 记录 | `POST /api/cases/{id}/images` | 追加照片，每条记录最多 6 张 |
| 记录 | `POST /api/cases/{id}/images/{image_id}/crop` | 确认或更正某张照片的作物并重新识别；`crop` 为 `other` 时只记录“不确定/其他”，`leaf_confirmed` 仅在本机管理员试用中生效，照片已有结果时必须带 `expected_request_id`，缺失或与当前结果不一致时返回 409，客户端读取最新记录后请用户再次确认，不自动重放 |
| 记录 | `DELETE /api/cases/{id}/images/{image_id}`、`GET /api/cases/{id}/images/{image_id}` | 删除未被对话使用的照片、读取照片 |
| 记录 | `POST /api/cases/{id}/retry`、`POST /api/cases/demo` | 重新识别已有照片、生成演示记录 |
| 对话 | `POST /api/consultations` | 新建一条只有文字的对话 |
| 对话 | `POST /api/cases/{id}/attachments` 及其删除接口 | 上传资料文件，每条对话最多 6 份 |
| 对话 | `POST /api/cases/{id}/messages`、`POST /api/cases/{id}/resume` | 发送问题、继续回答被暂停的问题 |
| 语音 | `POST /api/speech/transcriptions` | 上传录音，返回文字草稿 |

### 鉴权与额度

- 入口是 [access.py](../services/api/app/access.py) 的 `AccountScopeMiddleware`：先验证登录，再解析上传和执行推理。匿名访问业务接口返回 401。
- 网页和 App 只有一个管理员账户，用户名 `admin`。密码哈希由 `AGRIVISION_ADMIN_PASSWORD_HASH` 提供（PBKDF2-SHA256，60 万次迭代，可配置一个或两个哈希）。登录令牌有效期 8 小时，勾选保持登录为 7 天（见 [auth.py](../services/api/app/auth.py)）。
- 微信成员账户由 `AGRIVISION_WECHAT_LOGIN_ENABLED` 控制，默认 `0`。成员用独立账户，不回退成管理员。
- 照片读取使用绑定登录会话的单图签名，有效期 15 分钟，因为原生图片组件无法附加请求头。
- 默认额度（见 [config.py](../services/api/app/config.py) 与 [security.py](../services/api/app/security.py)）：登录每个地址 5 次每 5 分钟；识别类请求每个账户每分钟 30 次、同时 2 个；对话每小时 30 次、每天 100 次、同时 2 个；单个上传不超过 8MB。

### 管理员本机试用入口

这是一个默认关闭的本机功能试用入口，代码在 [owner_trial.py](../services/api/app/owner_trial.py)。它只说明模型能否加载，不代表质量验收通过。

- 开启方式是设置 `AGRIVISION_ALLOW_OWNER_LOCAL_TRIAL=1`。
- 开启后必须满足：模型目录和运行目录是不含链接的绝对路径，且都位于 `docs/local` 之内；微信登录保持关闭。
- 只接受本机回环连接。除公开接口外，其他请求都必须是管理员会话。
- 被加载的试用包必须附带导出报告、独立审核记录和已校准的未知拒识配置，服务端逐项核对文件哈希和审核绑定。
- 试用范围限于小麦、玉米、花生、番茄、黄瓜的叶片病害模型。管理员需要先确认“照片主体是叶片”，再选择作物。
- 上传照片不会自动走这条路径。只有管理员在结果页点击“手动试用叶病模型（实验）”后，才会调用试用包。
- 同一开关下，管理员在确认或更正作物时可以勾选“我确认这是该作物的清晰叶片照片”。服务端核对试用开关、管理员身份和回环连接，并且只在照片没有被模型明确判为非叶片时采用。这类结果标注 `organ_verified=false`、`organ_source=user_confirmed`、`experimental=true`，不计入自动覆盖率和器官验收。
- 这项确认只对发起请求的那张照片和那个作物有效。换照片或改作物后失效；同一张照片、同一作物重新识别时继续沿用。

### 模型包的加载条件和位置

- 位置：`AGRIVISION_MODEL_DIR`（默认 `artifacts/models`）下，每个作物一个目录，作物种类识别固定在 `crop-identification/`。每个目录必须有成对的 `weights.pt` 和 `metadata.json`。
- 普通接口加载一个包的条件（见 [models.py](../services/api/app/models.py) 的 `deployment_eligible`）：
  - `validated` 为 `true`；或者 `development_ready` 为 `true` 且开启了 `AGRIVISION_ALLOW_EXPERIMENTAL_MODELS=1`。
  - 并且 `development_only` 不为 `true`。
- 此外还校验：`crop` 字段与目录名一致，架构在当前环境可构建，标签不重复且属于该作物，`input_size` 在 64 到 1024 之间，`threshold` 和 `margin` 在有效范围内，本机装有 `torch`。
- 任何一项不满足，这个包就不加载，`/api/meta` 中显示 `ready: false`。
- 本机 `artifacts/models` 下六个图像包的 `validated` 都是 `false`、`development_ready` 都是 `true`，所以在本机需要开启实验模型开关才能加载。云端包的标记本次未核实。
- 语音模型默认在 `artifacts/models/speech/sensevoice-small-int8`，可用 `AGRIVISION_SPEECH_MODEL_DIR` 更换。

## 4. 识别流程（现状）

一张照片从上传到出结果依次经过以下步骤。

1. **鉴权与额度**。未登录的请求在这里结束，不会解码图片（[access.py](../services/api/app/access.py)）。
2. **画质检查**（[imaging.py](../services/api/app/imaging.py) 的 `prepare_image`）。
   - 只接受 JPEG、PNG、WebP，不超过 8MB，不超过 2400 万像素。
   - 按方向信息转正，转成 RGB。
   - 不合格的情况有三种：短边小于 160 像素；平均亮度低于 20 或高于 244；清晰度（256 像素灰度图的拉普拉斯方差）低于 8。
   - 不合格时返回 `needs_retake` 并提示补拍，不调用任何模型。这一步只检查清晰度、大小和亮度，不判断照片里是不是植物。
3. **决定走哪条路径**（[application.py](../services/api/app/application.py) 的 `classify_photo`）。
   - 请求带 `crop`：走旧的手选路径。声明的部位是果实、根或整株时直接返回“部位不符”，不调用病害模型；否则直接调用该作物的病害模型。
   - 请求不带 `crop`（当前客户端的做法）：先做作物识别，再做路由判断。作物、专家和部位检查都通过后，只有开启 `AGRIVISION_AUTO_ROUTING`（默认关闭）才自动调用病害模型；关闭时状态为 `awaiting_crop_confirmation`，等用户确认作物。
4. **作物识别**（[crop_recognition.py](../services/api/app/crop_recognition.py)）。一次前向同时得到作物候选、部位判断和未知作物证据。
   - 作物被接受的条件：第一名不是 `other` 或 `unknown`，分数不低于包内 `threshold`，并且比第二名高出不少于 `margin`。
   - 作物模型包配置了未知拒识时，证据必须是已校准的，且没有被判为未知。
   - 用户手动选择或更正作物后，不再做作物置信检查和作物未知检查。模型原来的作物预测和未知证据仍保留在路由记录里，并标记 `crop_ood_skipped`。
   - 作物模型不可用或出错时，返回 `needs_model` 或 `model_error`，照片仍然保存。
5. **路由判断**（[auto_routing.py](../services/api/app/auto_routing.py) 的 `routing_decision`）。按下面的顺序检查，命中任何一项就停止，不调用病害模型：

   | 顺序 | 条件 | 返回状态 | 给用户的提示 |
   | --- | --- | --- | --- |
   | 1 | 作物识别服务出错 | `model_error` | 作物识别暂时不可用 |
   | 2 | 作物模型未就绪 | `needs_model` | 作物识别模型尚未就绪 |
   | 3 | 未知作物校验未就绪 | `uncertain` | 未知校验尚未就绪 |
   | 4 | 照片被判为范围外（仅自动判断时） | `uncertain` | 可能不是本版支持的作物，或不是植物；请重拍或裁剪 |
   | 5 | 作物没有被接受 | `needs_crop_confirmation` | 请从列表中选择照片中的作物 |
   | 6 | 与同记录已有照片的作物不一致 | `needs_crop_confirmation` | 可能属于另一种作物 |
   | 7 | 作物没有可用的病害模型 | `unsupported_crop_disease` | 暂不支持该作物的病害识别 |
   | 8 | 部位被模型明确判为非叶片 | `needs_leaf_photo` | 请补拍或裁剪出症状叶片近照 |
   | 9 | 部位检查未通过认证，或部位无法判断 | `needs_leaf_photo` | 暂无法验证叶片，病害识别暂不可用 |
   | 10 | 以上都通过，但自动路由关闭 | `awaiting_crop_confirmation` | 已识别作物，确认后开始识别病害 |

      每个路由记录都带一个 `stop_reason`，写明停下来的原因，例如 `organ_not_model_certified`（器官未经模型认证）、`organ_not_leaf`、`crop_not_confirmed`、`awaiting_user_confirmation`；进入病害识别后为空。`organ_verified` 表示部位判断是否来自已认证的模型。第 7 行内部再分为 `expert_not_found`（没有对应的专家模型包）、`expert_disabled`（包未通过加载条件，例如未验收或已停用）、`expert_not_permitted`（试用包，当前调用方无权加载）和 `expert_unreadable`（元数据无法读取）；给用户的提示相同。

6. **部位判断**（[organ.py](../ml/agrivision_ml/organ.py)）。部位头是作物模型包里的可选部分，分叶片、果实或根、整株三类。
   - 只有部位头标注为已验收、不属于开发包，并且分数和分差达标时，才算“已识别”。
   - 其余情况按“部位无法验证”处理，流程停在上表第 9 行。用户手动确认作物不能跳过这一步。
   - 唯一的例外是上文的本机管理员试用：管理员勾选叶片确认后可以继续，结果按实验标注。模型已明确判为果实、根或整株的照片（第 8 行）不能这样继续。
7. **调用病害模型**（[models.py](../services/api/app/models.py)）。只调用路由到的那一个作物的模型，不会把所有病害模型都跑一遍再比较。前提是用户已确认作物，或者自动路由开关已开启。
   - 接受条件：第一名分数不低于 `threshold`，比第二名高出不少于 `margin`，第一名不是拒识标签（`<作物>_other`、`<作物>_unknown`）。
   - 模型包配置了未知拒识时，还要通过未知拒识检查。没有配置的包只依靠上面的分数和标签规则。
   - 被接受且结果为健康时，不给出病害名，提示“未见已支持病害的明显特征”。未被接受时返回 `uncertain`，不给出病害名。服务出错时返回 `model_error`。
8. **多张照片汇总**（[evidence.py](../services/api/app/evidence.py)）。每张照片单独给出结论，不对概率取平均，也不投票。不同照片的作物不同、模型版本不同或提示的病害不同时，整体状态为“待核对”，不自动合并成一个结论。
9. **生成回执**（[recognition.py](../services/api/app/recognition.py)）。回执说明每张照片的状态、原因和下一步建议，并随对话消息返回。上传照片本身不调用付费问答。

### 自动路由目前的状态

- 上传时不带作物，就会做作物识别和路由判断，并给出作物、部位的判断和分数。
- 自动把照片送给病害模型由 `AGRIVISION_AUTO_ROUTING` 控制，默认关闭。关闭时，检查都通过的照片停在“待确认作物”；用户确认或更正作物后，才会调用病害模型。
- 自动路由开启时，目前也不会把照片送到病害模型。原因是可加载的作物模型包没有已验收的部位头，流程停在上表第 9 行。独立评估也没有达到放行门槛（覆盖率 57.25%，低于 60%；未知作物误收 178/330，详见[模型与数据现状](model-status.md)）。
- 另有一个默认关闭的实验开关 `AGRIVISION_ALLOW_EXPERIMENTAL_LEAF_GATE`，只允许在本机回环连接下试用“选择性叶片路由”。它不是正式路径。
- 云端当前加载的作物模型包是否带部位头，本次未核实。

### 用户何时需要选择作物

- 作物没有被接受，或与同记录已有照片的作物不一致时，状态为“待选择作物”。此时不调用病害模型，客户端显示两个候选、可搜索的作物列表和“不确定/其他”。
- 作物可信但自动路由关闭时，状态为“待确认作物”，客户端显示“确认某作物并识别”和“更换作物”。
- 部位无法验证时，普通用户确认作物后停在部位检查，提示“病害识别暂不可用”，不要求重拍。模型明确判为非叶片时才提示补拍或裁剪。
- 作物没有可用的病害模型时，显示“暂不支持”，选择作物也无法继续识别病害。
- 重复提交与照片上已有的一致选择（同一作物、同样的叶片确认）时，不再调用模型，也不新增记录。照片已有结果时，请求必须带所基于的那次识别请求编号 `expected_request_id`；缺失或与当前结果不一致时返回 409，较早的纠正不会覆盖较新的结果。客户端遇到 409、超时或断网时只读取最新记录并提示用户再次确认，不自动重发。创建记录或补充照片时直接写明作物的旧路径，以及重新识别，同样经过这套服务端器官检查，客户端声明的作物或部位不能代替它。
- 每次确认、更正或“不确定/其他”都会生成一条待核实的反馈，保存在服务进程的内存里（[crop_feedback.py](../services/api/app/crop_feedback.py)），最多保留最近 500 条。反馈包含随机事件号、原请求和新请求的编号、时间、原来的作物预测和分数、原来的选择和新的选择、停止原因、模型与阈值版本、推理状态。它不包含照片、账户或记录编号，不写入任何训练清单，服务重启后清空。

## 5. 识别流程（已决定、待实现）

本节的依据是决策者 2026-12-22 对识别流程的裁定。仓库中没有这份裁定的书面记录，以下要点由本次建文档的任务说明转述。

### 决定的内容

1. **路由方式**：采用“作物识别，加逐作物专家模型”的软件路由。
2. **正式路径**：用户手动确认作物先作为正式路径。自动调用单独用一个开关控制，默认关闭。
3. **上传时不要求预先选择作物**。先检查图片是否可用、作物、器官和支持范围。
4. **自动调用关闭时**：
   - 结果可信时，显示“确认某作物并识别”和“更换作物”。
   - 不确定时，直接给出可搜索的作物列表以及“不确定/其他”，不默认提交排名第一的作物。
   - 图片模糊、不是植物、不是目标器官或多种作物混杂时，提示重拍或裁剪。
   - 没有对应的就绪专家时，显示暂不支持。
5. **手动选择只替代作物判断**，不绕过器官检查、图片质量、专家权限和病害拒识。
6. **自动调用的准入条件**：
   - 作物第一名的校准概率、前两名分差、未知作物拒识、器官适用性和专家就绪检查都要通过。
   - 自动送达的专家正确率、未知作物误送比例和联合覆盖率都有门槛。
   - 原有的项目门槛全部保留。
7. **用户纠正作物时**：服务端复用有效期内的原图发起新的推理，清除旧的病害结果。纠正记录只作为待核实的反馈保存，经审核和去重后才能进入训练数据。

### 与现状的对照

| 决定 | 现状 | 还需要做的 |
| --- | --- | --- |
| 上传时不预先选作物 | 已实现 | 无 |
| 画质不合格时提示重拍 | 已实现 | 无 |
| 作物不确定时不提交第一名，不调用病害模型 | 已实现 | 无 |
| 显示两个候选供确认 | 已实现 | 无 |
| 可搜索的作物列表和“不确定/其他” | 已实现。结果页可按名称和别名搜索，选“不确定/其他”只记录选择 | 无 |
| 不是植物时提示 | 部分。只在自动判断作物时依赖作物模型的未知拒识；用户手动选择作物后不再有这一项检查 | 需要独立于作物判断的“非植物”检查 |
| 多种作物混杂时提示 | 未实现。单张照片内的混杂无法识别；多条照片作物不同可以识别 | 增加单张照片的混杂判断 |
| 提示裁剪 | 部分。提示文字已包含“裁剪”，但没有裁剪工具，系统也不能判断照片是否需要裁剪 | 是否提供裁剪工具，由决策者确定 |
| 没有就绪专家时显示暂不支持 | 已实现 | 无 |
| 手动选择不绕过器官、画质、专家权限和病害拒识 | 已实现。明确的非叶片判断、画质、专家就绪和病害拒识各自独立生效 | 无 |
| 器官检查未通过认证时继续调用专家 | 仅本机管理员试用可用，结果标为实验 | 普通用户的正式行为待决策者裁定 |
| 纠正作物时复用原图重新识别 | 已实现。原图不可用时返回 410，要求重新上传 | 无 |
| 纠正后清除旧的病害结果 | 部分。记录的当前结果被整体替换，对话里关联的旧识别回执被标为“已被取代”并不再显示内容；旧结果仍保留在版本历史中 | 是否删除历史版本（本次有意延后） |
| 纠正记录作为待核实的反馈保存 | 部分实现。反馈只保存在服务进程内存中，没有读取接口 | 确定保存位置、读取与审核方式、去重流程 |
| 自动调用由开关控制，默认关闭 | 已实现（`AGRIVISION_AUTO_ROUTING`） | 无 |
| 自动调用的准入条件 | 未实现。路由判断只检查分数、分差、未知拒识和部位 | 按第 6 条补齐条件，并与验收配置对接 |

## 6. 模型

版本号、指标、数据规模和已知限制统一见[模型与数据现状](model-status.md)。下表只是概览，其中“线上”一列来自该文件 2026-12-12 的记录，本次没有重新核对云端。

| 任务 | 模型种类 | 输入尺寸 | 状态 |
| --- | --- | --- | --- |
| 小麦病害（8 类） | Swin-T，完整微调 | 224，等比补边 | 已接入内测 |
| 玉米病害（4 类） | ConvNeXt-Tiny，冻结特征加分类头 | 320，等比补边 | 已接入内测 |
| 花生病害（4 类） | ConvNeXt-Tiny，冻结特征加分类头 | 320，等比补边 | 已接入内测 |
| 番茄病害（10 类） | ConvNeXt-Tiny，冻结特征加分类头 | 320，等比补边 | 已接入内测 |
| 黄瓜病害（6 类） | ConvNeXt-Tiny，冻结特征加分类头 | 320，等比补边 | 已接入内测 |
| 作物种类识别 | DINOv2 ViT-B/14（带寄存器） | 224，等比补边 | 已接入 16 类内测 |
| 萝卜病害 | 开发候选 | 未核实 | 未启用 |
| 胡萝卜病斑检测 | Faster R-CNN、YOLO11 候选 | 检测网络内部缩放 | 未启用 |
| 语音转写 | SenseVoice-small（INT8） | 不适用 | 已接入 |

需要区分的事实：

- 本机 `artifacts/models/crop-identification` 是旧的 14 类包。云端 16 类包在本机的对应位置是 `artifacts/experiments/crop-expansion/round2/internal-preview`。
- 本机六个图像包都没有配置未知拒识，也没有部位头。
- 模型是否可调用以 `/api/meta` 的 `ready` 和标签为准。知识条目、采集目标或标签配置的数量不代表模型支持的类别。

## 7. 数据

规则以 [data/AGENTS.md](../data/AGENTS.md) 的“3.0 清理后的数据集”一节为准，这里只概括结构。

### 此前各作物目录的结构

每个作物一个目录，通常包含三部分：

| 子目录 | 内容 |
| --- | --- |
| `sources/<来源ID>/` | 原始图片、作者标签、下载身份和许可 |
| `review/` | 筛图、近重复和采集组审核决定 |
| `prepared/` | 固定清单（`manifest.csv`、`labels.json` 等）和实际使用的标签 |

实际情况与此略有出入：胡萝卜没有 `prepared/`，数据在 `optima-detection/`；作物种类识别另有 `expansion/`、`leaf-expansion/`、`leaf-routing/`、`organ/`；玉米、番茄、黄瓜、花生另有 `evaluation/` 等目录。这些目录保持原样，供现用模型和冻结实验引用。

### 清理后按清单管理的数据集结构

| 位置 | 内容 |
| --- | --- |
| `_downloads/` | 只读归档，附 `ARCHIVE_MANIFEST.json` |
| `catalog/` | `sources`、`taxonomy`、`assets` |
| `reviews/<作物ID>/` | 逐票与裁决（JSONL） |
| `datasets/<任务>/<作物ID>/<版本>/` | `manifest.jsonl`、`splits.json`、`stats.json`、`provenance.json`、`rescan.json`、`evaluation-list-map.jsonl`、`fingerprint-gap.jsonl` 和 `freeze.json`（仅正式构建写出）；跨作物用 `all` |
| `quarantine/` | 存疑样本的原因和引用 |
| `cache/` | 可重建的缓存 |

要点：

- 版本号写作 `vYYYYMMDD-NN`，新版本不覆盖已发布版本。
- 原文件不改名，也不复制第二套图片。原件以 SHA256 标识，清单记录来源、哈希、分组、标签、审核和划分。
- 可训练的样本需要同时满足状态、许可、任务与器官匹配、质量、去重分组和用途等条件。
- 先按父图、连拍、同株和近重复关系分组隔离，再划分。
- 数据审查采用多个不看来源标签的模型审核并投票：至少两票明确支持来源标签且没有未解决的反对，才保留该样本。有病症但病种未定、或类别疑似冲突的样本隔离，不自动改标。

本次核对的实际情况：主检出中 `data/_downloads/` 和归档清单已存在（13 个文件）；`catalog/`、`reviews/`、`datasets/`、`quarantine/`、`cache/` 尚不存在。它们是否在其他位置生成，未核实。

## 8. 训练与评估约定

规则见 [ml/AGENTS.md](../ml/AGENTS.md)，这里只说明三条常用约定。

### 划分方式

- 训练前按来源和采集组固定 `train`、`val`、`test`，写进清单的 `split` 字段，不以目录名代替。
- 同一采集组、相同字节的图片和人工确认的同叶或近重复图片不能跨划分。分组按固定种子一次完成，不每轮重新划分。
- 分组交叉验证只在原训练和验证组成的开发池内进行，不加入原最终测试及其关联组。

### 开发验证集与盲测的区别

| | 开发验证集（`val`） | 盲测集（`test`） |
| --- | --- | --- |
| 用途 | 比较方案、选择最佳轮、早停、校准温度和门槛 | 在方案和门槛锁定后做一次评价 |
| 是否影响选择 | 影响 | 不影响 |
| 读取时机 | 训练过程中反复读取 | 最后读取 |
| 用过之后 | 继续作为开发资料 | 一旦用于排错或选型，就按已见资料报告，不能重新声明为独立验收 |

补充两点：

- 内部测试的高分不等于田间效果。报告时分别给出总体、逐类、来源或组的指标，以及拒识覆盖率。
- 数据准入、分组、增强、模型选型和训练预算等方法决策，需要先经独立评审再执行。

### CPU 推理时延的测量口径

测量入口是 [benchmark.py](../ml/agrivision_ml/benchmark.py)，默认设置是 CPU、2 个线程、预热 8 次、重复 80 次。

- 计时范围：模型加载完成之后的串行推理，包括解码、预处理、网络前向、候选整理和包内配置的未知拒识计算。
- 不包括：HTTP 传输、模型加载、首次冷启动。
- 报告的是中位数（P50）和 95 分位（P95）。
- 这是在本机测得的推理成本，不是云端时延，也不是质量指标。[模型与数据现状](model-status.md) 中“含原图解码、预处理及实际 OOD 的 CPU 两线程”的数字采用同一口径。

## 9. 部署

### 本机启动

```powershell
.\scripts\Start.ps1
```

- 打开 `http://127.0.0.1:8000/?mode=live`，停止用 `.\scripts\Stop.ps1`。
- `Start.ps1` 用 `.venv` 启动单个 `uvicorn` 进程（`app.main:app`），监听 `127.0.0.1:8000`，并提供 `apps/client/dist/build/h5` 下的网页。
- 修改前端后需要先 `npm run build`；修改后端后需要重启服务。接口说明在 `/docs`。
- 本机启动脚本不设置 `AGRIVISION_BUILD_COMMIT`，所以本机 `/api/health` 的 `build_commit` 为空。

### 云端

以下来自 [README.md](../README.md) 第 6 节，本次没有连接服务器核对。

- 网页为 `https://agrivision.zchenh.xyz`，接口为 `https://agriapi.zchenh.xyz`。
- 服务器运行单进程的 CPU 接口。代码和环境在 `/opt/agrivision`，服务名为 `agrivision-api.service`，数据在 `/var/lib/agrivision`，受保护的配置在 `/etc/agrivision/api.env`。
- 更新顺序：本地检查并提交，上传源码，在隔离目录核对接口和模型状态，发布网页并切换链接，最后重启并检查接口。
- 模型更新单独进行：先在暂存位置校验完整包和哈希，做 CPU 加载检查，通过质量验收后再替换。

### 版本核对方式

每次部署后检查两个接口：

| 接口 | 核对内容 |
| --- | --- |
| `GET /api/health` | `build_commit` 是实际运行的源码提交 |
| `GET /api/meta` | 各模型的真实版本、标签和 `ready` 状态 |

网页代码更新不会自动更新模型，两者分别核对。只改业务代码时，保留现有模型、数据库、管理员配置和外部服务密钥。

### 目标服务器规模

- 1 到 2 个 CPU 核心，4GB 内存，纯 CPU，不使用 GPU。
- 单张照片的推理允许数秒到十秒左右。
- 并发和线程数按现有资源配置，不通过增加进程数来重复加载网络。

这组数字来自本次建文档的任务说明。仓库的 [README.md](../README.md) 只记录了“单进程 CPU 接口”和“云机使用 CPU 版框架”，没有记录核心数、内存和时延预算。

## 10. 仓库与分支约定

- 分支命名、合并流程，以及哪些内容不入 Git，以根目录 [AGENTS.md](../AGENTS.md) 的“分支”和“文件与事实”两节为准，本文件不再重复。
- 文档入口：使用和构建命令见 [README.md](../README.md)，模型与数据事实见[模型与数据现状](model-status.md)，系统结构见本文件。

## 11. 协作分工

以下分工来自本次建文档的任务说明。

| 角色 | 职责 |
| --- | --- |
| GLM-5.4 及其子智能体 | 执行开发任务，逐图判断；送审前先自查 PR 的内容 |
| Product & Research PM | 功能需求的拆解与验收标准 |
| Engineering Track | 按任务实现工程代码，走 PR 流程 |
| file-check | 文件层级与旧文档的只读检查 |
| GPT-6.3Astra-主agent | 顶层决策；校对 PR 的内容，同意后才合并 |
| gemini-Neon-辅助决策agent | 独立审计，提出新方案；按 owner 的指示调用，其意见不作为合并的前提 |
| Repo Steward | PR 的结构与文档同步检查，只读 |
| PR-check-and-merge | 结构检查通过、GPT-6.3Astra-主agent 同意后执行合并并删除主题分支，是唯一执行合并的角色 |

[ml/AGENTS.md](../ml/AGENTS.md) 和 [README.md](../README.md) 写明由“owner 指定的独立审核者”评审，不写具体名称。审核者标识由环境变量 `AGRIVISION_REVIEWER_IDS`（逗号分隔）决定，未设置或留空时只接受 `independent_gpt_6_1_sol`，设置后整体替换，新审核者须由项目显式配置并使用自己的标识，例如 `independent_gpt_6_3astra`、`independent_gemini_neon`。[owner_trial.py](../services/api/app/owner_trial.py) 等全部审核者标识校验点都通过 [review.py](../ml/agrivision_ml/review.py) 读取这份列表，该文件计入各执行入口的源码身份和源码快照；该配置由 owner 设置，只决定接受哪些标识，不证明审核者身份，评审规则见 [ml/AGENTS.md](../ml/AGENTS.md)。

## 变更记录

| 日期 | 内容 |
| --- | --- |
| 2026-12-22 | 建立本文件：依据 `main` 提交 `0675da6` 阅读源码和配置，写明系统概览、客户端、服务端接口、识别流程的现状与待实现事项、模型、数据、训练与评估约定、部署、分支约定和协作分工 |
| 2026-12-22 | 按只读检查结论同步文档：更新第 11 节关于审核者标识的说明 |
| 2026-12-22 | 第 10 节改为引用根目录 AGENTS.md 的分支规则和不入 Git 的规定，不再重复；第 11 节补充 PR 审核分工 |
| 2026-12-22 | 独立审核记录的审核者标识改由 `AGRIVISION_REVIEWER_IDS` 决定，未设置或留空时只接受原来的 `independent_gpt_6_1_sol`；校验集中到 `ml/agrivision_ml/review.py` |
| 2026-12-22 | 结构检查的执行者改为 Repo Steward；分工表补充 Product & Research PM、Engineering Track 和 file-check |
| 2026-12-22 | 两位内容审核者的名称更新为当前命名 |
| 2026-12-22 | 清理后的版本目录补充查重复扫记录、外部评估清单对应表、指纹缺口清单和冻结记录四种文件，冻结记录只在正式构建时写出 |
| 2026-12-22 | 合并流程改为：GLM-5.4 先自查内容，再由 GPT-6.3Astra-主agent 校对；gemini-Neon-辅助决策agent 的意见不再作为合并的前提 |
| 2026-12-22 | 合并由 PR-check-and-merge 执行 |
| 2026-12-22 | 手动确认作物流程：自动路由开关（默认关闭）、待确认作物状态、可搜索作物列表和“不确定/其他”、路由停止原因、管理员叶片确认（实验）、纠正反馈记录；同步更新第 2、3、4、5 节。第 5 节“决定的内容”第 2 条的“自动调用准入条件”仍未实现 |
| 2026-12-22 | 按两位内容审核者的意见修订：旧记录没有停止原因时安全读取；写明作物的上传和重新识别统一经过服务端器官检查；叶片确认与当前照片和所选作物绑定；提交纠正时隐藏旧结果、关联回执标为已被取代、失败时保留原结果；`expected_request_id` 必填且 409 或超时后不自动重放；混合照片按各自的停止原因显示；“不确定/其他”清除旧结论；叶片确认的权限检查提前；已认证的叶片不降级；区分“没有专家模型”和“专家已停用”。有意延后、尚未覆盖：同一张照片里多种作物的检测、独立于作物模型的非植物检查、裁剪工具、反馈的长期保存（代码注释中有标注）；自动路由保持关闭 |
