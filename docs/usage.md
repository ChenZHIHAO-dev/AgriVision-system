# 使用与运行指南

产品与范围见[首页](../README.md)，接口关系见[系统架构](architecture.md)。本指南只使用公开相对入口，不包含实际部署地址、凭据或模型下载入口。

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
