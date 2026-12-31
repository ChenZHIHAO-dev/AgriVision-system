# 使用与运行指南

产品与范围见[首页](../README.md)，接口关系见[系统架构](architecture.md)。本指南只使用公开相对入口，不包含实际部署地址、凭据或模型下载入口。

## 研究质量与战报核验

质量与性能按根[协作规则](../AGENTS.md)分列。慢或性能缺测不阻断L1/L2或质量排名；已有CPU2、2秒/3.3秒和3.4GiB记录只保留历史含义，推理优化归owner。许可、防泄漏、最弱类、OOD、实拍、权限隐私、可靠性、超时拒识和上线/回退保护仍适用。仅缺独立外域且其余L1证据齐全，可由PM按同版身份单签有限本机研究，不能冒称五门全过、质量晋级或允许部署。

受控对照保留`difference`和`regressed`接口；`regressed_scope`明确其为质量否决标记，兼容CPU键为false不表示没变慢。`quality_regressed`只含质量项，`performance_changes.cpu_p95_ms`单列`faster/slower/unchanged/unmeasured`、差值及两侧实际计时；缺测值为null，不当作零。旧报告不重写。新配方可省略`report.cpu_latency`或设null，不执行性能测量；既有计时配方及其历史身份不自动改写。资源不足不得自动减分辨率；等分辨率和等有效批量的微批调整仍如实记录，迫使降配前停止并生成`a100-compute-request.json`交owner，不自行租卡。

既有EvalCard v2功能模式保持原接口和功能/质量分离；研究模式只核授权执行者已生成的小型JSON回执，不运行GPU、媒体扫描、压测或公网调用：

```sh
python -m ml.agrivision_ml.eval_card --research-state <本地研究状态.json> --evidence-root <回执根> --output <不存在的检查卡.json>
```

研究输入为`schema_version:1,scope:research-checkpoint`，`checks`的六个键为`obsolete_optimization/training_recipe/execution_efficiency/role_boundary/reporting_scope/resource_downgrade`，各自引用`{file,sha256}`相对JSON回执。明确布尔事实由原执行者提供；红灯回执附`correction_owner/resume_condition`，未知不得判绿。GPU空闲须同时有就绪任务、无合理阻塞和连续15分钟证据；采样递增、间隔不超过60秒，单次或稀疏采样不证明持续空闲。记录低效瓶颈而不是用单线程配置本身推断瓶颈。

`preflight`分别绑定`e2e_progress/gpu/git_merge/public_service/master_manifest/independent_external`回执，内含`checked:true/observed_at/identity_sha256`。这是已有事实的读取身份，不强制发起新的实盘操作。`review_summary`绑定执行者、PM、Gemini三份回执摘要及四问答复（实拍、外域收益杠杆、解耦算力/拍前零选、效率与继续纠偏停机）、最多3项owner选择和唯一下一动作/负责人。Astra只做裁决。各原窗自行核验私有角色约束，私有回执/卡/配置不入Git。

`execution_identity`必须给出`dataset_sha256/roles_sha256/labels_sha256/recipe_sha256/code_sha256`五项当前身份；按排序键、无多余空白的JSON UTF-8计算摘要。`quality`回执的`execution_identity_sha256`须与之实际相等，缺失或错版不能形成建议。质量事实另含L1数据证据、安全检查、重大退化、外域状态、缺失项及请求层级；L2另核同题、最弱类、OOD及实拍。

仅外域为null且缺失清单只有`independent_external`，还须独立`pm_limited_l1_approval:{file,sha256}`回执，schema为`agrivision-limited-l1-approval/1`、`approved:true/signed_by_role:PM`，其`execution_identity_sha256`与当前摘要相等，且`sole_missing_evidence/limited_use/stop_condition`与质量事实一致。质量回执的`pm_approval_identity_sha256`须等于该授权文件的实际固定摘要，不以摘要格式代替同版比较。满足才返回`LIMITED_L1_LOCAL_RESEARCH_ONLY`建议；数据或其他必需证据缺口、另一版或缺失PM授权仍HOLD/UNKNOWN。输出不签发准入、不改冻结、不授权质量晋级或上线；回执绑定不能替代出具者真实性核验。

命中红灯只禁止相应违规动作，保留已完成成果、无关线和正常服务；资源迫降配必含《A100大算力申请卡》，由owner决定算力。缺证据、HOLD或红灯退出码为1，可用于原战报前拦截，不新增定时。战报≤15行；本轮08:30转收尾、08:55交证、09:00研发停止且不续排。

## 离线体验

Node.js 24 环境中，从仓库根执行：

```sh
npm ci
npm run dev
```

打开终端给出的本地地址，默认 `http://127.0.0.1:5173`。新会话默认 preview；若保存过 live 设置，在“我的 → 设置”切回 preview，使用演示账号。
preview 浏览公开资料并使用模拟记录与回复，不需要图像模型、Python或付费问答服务。不要把模拟结果当作真实推理。

## 后端与本机启动

后端使用 Python 3.12，首次安装先准备 uv 和 Node.js 24。Windows 可以使用已有包装器：

```powershell
.\scripts\Setup.ps1
.\scripts\Start.ps1
```

`Setup.ps1` 安装锁定依赖并构建 H5 和微信 preview，不下载本项目图像模型或训练数据。已有环境不必重复安装。
`Start.ps1` 默认只监听回环地址并使用 H5 构建；已有服务占用端口时先核实归属，不批量停止其他进程。

其他平台可手动准备环境，并以两个终端启动 API 与客户端：

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt
.venv/bin/python -m uvicorn app.main:app --app-dir services/api --host 127.0.0.1 --port 8000
```

另一终端执行 `npm run dev`；Windows 手动命令使用 `.venv/Scripts/python.exe`。开发页面的 `/api` 代理指向本机8000。
模型为空时 API 可报告未就绪，公共知识仍可读取，受保护的个人记录仍要求身份；不会凭空产生识别结果。
真实推理还需要使用者合法持有且通过相应准入的相容模型包，安装依赖不等于获得数据、权重或训练授权。

## 模式、账户与设置

- preview 是离线模拟，live 才访问实际 API；先核模式和请求目标，再判断错误。
- 网页/App保存的连接设置可覆盖构建默认；微信的模式和地址由构建固定。
- 本机 `?mode=live` 明确选择同源 API，不能用它声明连接到了其他服务。
- 公共资料可匿名浏览；识别、问答、语音和个人记录需要获准账户。真实自助注册和微信登录默认不开放。
- `VITE_DATA_MODE`、`VITE_API_BASE_URL` 是客户端构建默认值；API基址不追加 `/api`。
- 后端从[配置模板](../.env.example)读取配置；实际环境值、会话、管理员哈希及服务密钥只在受控环境保存。

常用后端字段包括 `AGRIVISION_MODEL_DIR`、`AGRIVISION_RUNTIME_DIR`、`AGRIVISION_DEVICE`。开发包、管理员本机试用、自动路由及外部视觉各有独立开关，不相互授予权限。
本机管理员试用还有路径、网络与包身份限制，见[对应架构说明](architecture.md#管理员本机试用入口)。
管理员密码哈希工具为 `scripts/hash_admin_password.py`；在维护者自己的交互终端隐藏输入，不把密码或哈希写进命令、文档或日志。

## 三端构建

从仓库根**顺序执行**，不要并发编译多份Uni-app目标：

```sh
npm run build
npm run build:wechat
npm run build:app
```

H5输出 `apps/client/dist/build/h5`；微信preview输出 `apps/client/dist/wechat/preview`；App输出 `apps/client/dist/build/app`。
微信导入具体工程目录，App还需HBuilderX运行、打包与签名；编译不代表真机和发布通过。
`npm run build:pages` 生成子路径离线展示产物，不能当成live API部署。
联网微信配置使用[公开模板](../.env.wechat.example)，维护者另填真实值；真实账号能力和域名须单独核验，不能关闭校验掩盖错误。

修改源码后重建实际目标；不要在生成JS、WXML或dist目录修业务代码。仅修改图标源时才执行 `npm run icons`，并继续保留适用署名。

## 语音与视觉辅助

语音的可选依赖见 `requirements-speech.txt`，权重另行取得合法版本，详细协议见[语音输入](speech-input.md)。
录音先转为可编辑草稿，用户主动发送后才提问；语音转写不等于模型确诊或说话人识别。
Web录音需要安全上下文及麦克风权限，App和微信还要对应平台真机验证。

视觉辅助接口已实现，默认关闭。只有满足本机管理员隔离试用权限、服务端显式开启且用户逐图同意外发及可能计费时才调用。
不从拒识自动转发，不自动重试计费；元数据移除不能清除像素中的人脸或标牌。更换图片、作物或撤回会使旧授权失效。
外部回答仅作参考，不覆盖本地结果或质量认证；不要在客户端放服务密钥。

## 部署与版本核对

本指南不包含真实服务器信息。部署必须另获授权，不因推送源码、构建成功或功能卡PASS自动发布。

1. 固定源码与客户端产物，先在独立运行目录验证依赖及必要配置。
2. 分别验证代码、相容模型包、标签、预处理、阈值与运行配置；不要迁移或覆盖活动数据。
3. 由维护者按环境更新完整前端和API，保留可共同回退的版本。
4. 用 `GET /api/health` 的 `build_commit` 与 `GET /api/meta` 的模型版本、标签和就绪状态核对实际运行实例。

单进程CPU与并发预算按目标环境实测，不通过额外worker盲目复制所有网络。云端、App签名和微信上线分别验收。

## 日常检查与排障

### 旧上传协议的专用客户端构建

默认不启用兼容分支；只有构建时显式设置 `VITE_API_CONTRACT=crop-form-4982e612e6f32b600f08493f52529552ee8b478f`，且客户端使用 live 模式才启用。
该合同绑定旧版“上传表单必须提供作物”的 API，不能按缺失字段、404 或 422 自动猜测和切换协议。
拍前不选作物，照片先留在本机；用户明确选择后，单次上传携带 `crop`，取消不上传，也不按失败自动重传。
已有作物的病例只能确认原作物，改作物须另建记录；旧接口不支持的逐图改选、撤回作物、独立纠错和外部视觉入口不展示。
旧病例照片删除和对话仍以服务端实际权限与冲突响应为准，不能删案重传模拟撤回，不能把本地选择称为器官或模型认证。
客户端模式不授予服务端权限，也不修改模型或拒识门槛。发布前必须核对配套旧 API 来源、鉴权、病例兼容及独立的完整 live 产物，并保留对应代码与静态整套回滚；不能把离线预览产物直接发布为联网客户端。

### 授权团队内测采集

此功能默认关闭。维护者在受保护配置中提供精确主机白名单、独立私有 runtime，
并通过 `AGRIVISION_FIELD_TRIAL_ACCOUNTS_FILE` 指定私有 JSON 权限文件。
文件结构为 `schema_version: 1` 和 `accounts` 数组；每项必须且仅含 `id`、`username`、`name`、`password_hash`、`enabled`。
密码摘要使用既有 `scripts/hash_admin_password.py` 生成的 PBKDF2 格式，摘要与账户文件不提交 Git、不放客户端或静态目录。
登录名为 3–24 位小写字母、数字、下划线或短横线且以字母开头；不能使用管理员保留身份。
已有真实账户的稳定 ID 可由维护者另列入 `AGRIVISION_FIELD_TRIAL_TESTER_IDS`，不能由浏览器自报加入。
反代部署、资格撤销、私有留存及回滚限制见[独立团队内测采集](architecture.md#独立团队内测采集)。

测试员拍前不选作物。每次上传先确认本张原图及预测留存用途，拍后逐张选择缩略图核对；点击大图另行放大。
“反馈识别错误 / 查看已保存纠错”允许选择正确作物、病名、健康、其他或不确定，备注可选。
保存后显示修订号；重新打开可核对并修订或明确撤回，切换照片会清除未提交草稿及授权。
无模型时仅采集照片和模型未就绪回执，不生成诊断；采集能力不代表专家已获准或正式质量验收。
外部视觉依旧需要独立权限、逐图同意及可能计费提示；留存同意不自动触发问答或外发。

```sh
npm run typecheck
npm run test:frontend
npm run check:hygiene
npm run test:hygiene
```

`check:hygiene` 检查命名、链接、冻结身份、产品入口及Python未用导入/变量；冻结源码不自动格式化。
Python测试按修改范围执行；`requirements-dev.txt` 为开发依赖，不为文档整理启动真实数据评估。

- 页面打不开：核端口是否属于本项目、依赖是否安装、实际H5构建是否存在。
- 资料空白或网络错误：核preview/live、保存的API基址、CORS和平台合法域名，不把网络失败解释成识别结果。
- 模型未就绪：核相容完整包、摘要、依赖和权限；知识条目数不等于模型支持数。
- 401重新登录；429等待额度/并发释放；语音503检查meta中的语音原因。
- 画质失败才改善拍摄；部位未认证或专家未启用时先按回执处理，不让用户反复重拍制造可用假象。

`scripts/verify_local_pipeline.py` 默认只读健康与匿名边界；启用其用户或外部服务参数前先核权限、写入及计费范围。完整选项用 `--help` 查看。

### 管理员逐图内测协议

这是与旧上传合同及本机 owner 试用分开的可选客户端协议，须配套兼容后端，默认不启用。
服务端配置、回退和可复现 API 回归见[管理员内测说明](admin-field-trial.md)。
仅 live 模式的已登录管理员且服务端 `admin_field_trial` 明示 schema_version=1、
`enabled`、`authorized`、`leaf_declaration_allowed` 为 true、scope 为
`authenticated-admin-field-trial` 时，才按独立 `crops` 列表显示人工叶片声明。
列表绑定作物及专家版本，不从 `models.ready` 或 `owner_local_trial` 推断资格。
每张照片上传前另行同意原图及预测留存；拍后核对 Top2 或更换作物，只对当前图提交
`crop`、最新 `expected_request_id` 与主动勾选的 `leaf_confirmed`，不发送 `manual_trial`。
该声明不构成器官模型认证；画质、明确非叶、未知、权限及包内拒识继续生效。
当前图最新请求若明确为低置信拒识，只展示原 Top3 分数作为疑似参考，保留原拒识，非确诊。
待确认或被拒识的照片不继承其他照片的病害说明、产品或来源；已识别图片按自身病名匹配资料。
纠错独立保存、可撤回和重新打开，绑定图像及预测版本，不覆盖原预测、不自动入训。
外部视觉仍默认关闭，需另行权限、逐图主动同意及可能计费说明，不自动发送照片。
客户端编译和合成契约检查不代表真包联调、资源达标或已部署；旧 API 必须继续使用匹配的旧合同构建。

## 独立推理节点与双模式网关

默认 `AGRIVISION_INFERENCE_MODE=local` 保留原业务与模型行为，不需要远端凭据。
以下是隔离部署的可选入口，不代表已经更新公网或授权向任意第三方发送图片。
先由部署者批准推理节点、图片处理用途及网络边界；原图留存同意与逐图 VLM 外发/计费仍分别授权。

节点使用已有 API 环境，从仓库根显式启动工厂（模型位置沿 `AGRIVISION_MODEL_DIR`）：
原生节点须以 `AGRIVISION_BUILD_COMMIT` 绑定实际受审构建的完整提交 SHA，缺失时拒绝启动。

```sh
uvicorn app.inference_node:create_inference_app --factory --app-dir services/api --host 127.0.0.1 --port 8100 --no-proxy-headers --ssl-keyfile /private/node.key --ssl-certfile /private/node.crt
```

独立私网节点按实际私网接口设置监听，网络 ACL 只允许网关，TLS 必须验证，不能信任伪造代理头。
节点及网关分别以受限文件配置 `AGRIVISION_INFERENCE_TOKEN_FILE`，只含独立服务令牌，
不使用用户登录令牌；POSIX 要求单硬链接、所属用户为当前服务身份或 root、权限不向组/其他开放。
Windows 必须由部署者设置等效 ACL；禁止把令牌、TLS 私钥、真实连接配置提交 Git 或写进客户端。
节点服务身份对模型目录只读，发布新包先停接单排空并重启到新修订，不原地改包。
服务令牌轮换使当前进程拒绝请求，须通过受控重启重新绑定；不能自动恢复已撤销身份。

先通过受认证健康端点核完整 `node_revision`，再为网关设置：

```dotenv
AGRIVISION_INFERENCE_MODE=remote
AGRIVISION_INFERENCE_REMOTE_ENABLED=1
AGRIVISION_INFERENCE_ENDPOINT=https://inference.example.invalid:8100
AGRIVISION_INFERENCE_ALLOWED_HOSTS=inference.example.invalid
AGRIVISION_INFERENCE_REVISION=<health中核准的64位摘要>
AGRIVISION_INFERENCE_TOKEN_FILE=<私有绝对文件路径>
AGRIVISION_INFERENCE_TIMEOUT_SECONDS=30
```

示例域名不可使用，需替换为获准私网节点。私有 CA 可通过 `AGRIVISION_INFERENCE_CA_FILE` 配置，
绝不关闭 TLS 校验、不跟随重定向、不继承机器 HTTP 代理；禁止在 URL 中放口令。
节点如获准接受人工叶片声明，另设 `AGRIVISION_INFERENCE_NODE_ALLOW_LEAF_DECLARATION=1`；
网关仍按原管理员 scope、当前图片及版本门控，不能借此开放旧 owner 或开发包资格。
未就绪专家保留不可用，不因 remote 虚报 ready；默认 local 与 remote 不混装模型缓存。

远端不可用时保留前端本地草稿，不自动重传或调用付费视觉；已保存记录可重新打开。
只有确已按同意留存原件时才提示“原图已保留”，否则区分记录已保存与本次未提交。
未知提交回执先读取当前记录，不能重新生成幂等 ID 强行重复提交。
切回 local 是显式配置与受审重启操作，不是网络故障时自动切换；保留病例、独立采集库、原图与纠错历史。

合成验证（不接生产、不传真实图、不加载权重）：

```sh
python -m pytest tests/api/test_inference_boundary.py tests/api/test_api.py tests/api/test_auto_routing.py -q -o tmp_path_retention_policy=all -o tmp_path_retention_count=1000000
npm run test:frontend
npm run typecheck
```

这些检查覆盖传输、绑定、拒识、失败提交和 local 兼容，不构成真实远端节点、GPU、外域质量、
生产纠错、真机或端到端性能验收；模型准入及上线仍需独立授权。
