# 宛田观叶 · AgriVision

<img src="apps/client/branding/wan-nong-logo-v1.png" alt="宛田观叶项目标志" width="128" />

宛田观叶（AgriVision）是一个作物照片识别与农业问答应用。拍摄或上传作物照片后，应用检查照片是否可用、识别照片中的作物，并在有可用模型时给出病害辅助识别结果。应用还提供作物资料库、文字和语音问答，以及个人识别记录。识别结果用来辅助田间观察，不是病原确诊，不能代替植保人员的判断。

产品名称和用途见 [App 配置](apps/client/src/manifest.json)。源码和接口的版本号是 `1.5.0-beta.8`（见 [package.json](package.json)）；App 安装包显示的版本是 `1.5.0`（版本号 156，见同一份 App 配置）。

## 能做什么

| 功能 | 做什么 | 是否需要登录 |
| --- | --- | --- |
| 拍照诊断 | 上传或拍摄照片，得到逐张的识别回执：画质是否合格、作物是什么、是否给出了病害判断，以及下一步建议 | 需要 |
| 作物资料库 | 按作物查阅病虫害、症状和拍摄方法的资料卡。资料库的收录范围和照片模型的支持范围在页面上分别标明 | 不需要 |
| AI 问答 | 用文字描述田间问题，可以附上照片或资料文件；回答由服务端调用 DeepSeek 接口生成 | 需要 |
| 语音输入 | 把录音转成文字，先放进可编辑的输入框，发送后才提问 | 需要 |
| 识别记录 | 保存照片和对话，可以补充地区、生育期等选填信息，之后查看历史记录 | 需要 |

下面两张图是历史界面示例（2026-12-01），当前能力与版本以说明为准。它们截取自当时的现网网页，属于历史生产环境的界面，只包含公开页面：第一张是作物资料库，第二张是管理员登录窗口。此后的界面和能力可能已有变化，这两张图不用来证明当前现网的状态，也不用来说明尚未上线的新流程。截取日期的依据是原始截图文件的修改时间，以及同一目录里网页发布记录和运行记录的时间。

![历史界面示例（2026-12-01）：作物资料库，当前能力与版本以说明为准](docs/images/web-knowledge-library.png)

![历史界面示例（2026-12-01）：管理员登录窗口，当前能力与版本以说明为准](docs/images/web-admin-login.png)

## 支持范围

作物种类识别和病害识别是两种不同的任务，由不同的模型完成。作物种类识别回答“照片里是哪种作物”，病害识别回答“这张照片上有没有本版支持的病害”。一种作物能被识别，不等于它的病害能被诊断：胡萝卜和萝卜在作物种类识别的范围内，但现网没有这两种作物的病害模型。

现网正在提供的模型、历史研究候选和本机隔离试用是不同的状态。下文分别说明；本机试用和候选评估不代表现网已更新，评估来源和结果见[模型与数据现状](docs/model-status.md)。

### 现网正在提供

下表来自[模型与数据现状](docs/model-status.md)第 1 节的模型表，列出的是生产环境已确认加载的模型，线上版本于 2026-12-12 复核。模型已加载不等于用户上传的照片一定能得到病害结果：这还取决于“判断照片部位”和“自动调用病害模型”两项，它们在生产环境中的状态未核实，见下文“看懂识别结果”。

| 能力 | 范围 |
| --- | --- |
| 作物种类识别 | 16 类：小麦、玉米、花生、水稻、大豆、红薯、甘蓝型油菜、芝麻、番茄、黄瓜、西瓜、辣椒、葡萄、桃、胡萝卜、萝卜（含白萝卜） |
| 小麦病害 | 8 类：条锈病、叶锈病、白粉病、赤霉病、颖枯病、黄矮病、壳针孢叶枯病、健康参考 |
| 玉米病害 | 4 类：大斑病、普通锈病、灰斑病、健康参考 |
| 花生病害 | 4 类：叶斑病类、锈病、链格孢叶斑病、健康参考 |
| 番茄病害 | 10 类：疮痂病、早疫病、晚疫病、叶霉病、斑枯病、二斑叶螨、靶斑病、黄化曲叶、花叶、健康参考 |
| 黄瓜病害 | 6 类：霜霉病、白粉病、炭疽病、蔓枯病、细菌性萎蔫、健康参考 |
| 语音转写 | 中文语音转成文字 |

现有的五个病害专家模型以叶片照片为对象。“健康参考”表示照片上没有发现本版所支持病害的明显特征，不表示植株没有任何病害。

### 开发中，尚未上线

| 作物或能力 | 当前进展 |
| --- | --- |
| 萝卜病害 | 已训练出包含花叶在内的 5 类新模型，只在开发评估中验证过，还缺独立叶片和未知症状的验收 |
| 胡萝卜病害 | 在整幅冠层照片上定位病斑的候选模型没有达到验收标准；针对手机拍摄的单张叶片的病害分类，还没有通过验收的模型 |
| 作物种类识别扩类 | 历史 20 类研究新增茄子、洋葱、土豆、秋葵；本机隔离试用已加载 24 类作物识别模型，另含苹果、香蕉、甘蓝、草莓，没有替换现网的 16 类模型。作物识别不等于具有对应病害专家 |
| 拍照后自动诊断 | 上传照片后由系统自动选定作物并调用病害模型，这条路径还没有放行，见下文“看懂识别结果” |
| 新的病害候选版本 | 玉米、番茄、黄瓜仍为开发候选，尚未通过完整独立田间验收，未替换现网模型。黄瓜已有锁定后 50 图、旧 619 图回归及未知拒识终评记录，未知安全放行仍未通过；本机管理员隔离试用保持实验标记 |

萝卜、胡萝卜和土豆的详细进度见下文“三种新增作物的进度”。

### 尚未支持

- 现网尚不提供 16 类以外的作物种类识别。历史 20 类研究和本机 24 类隔离试用的范围见上表，均未替换现网模型。
- 除小麦、玉米、花生、番茄、黄瓜以外任何作物的病害识别，包括胡萝卜、萝卜、水稻、大豆等能被识别种类的作物。
- 叶片以外器官的病害。当前发布的五个病害专家模型不支持；萝卜、胡萝卜、土豆三种新增作物各自适用的器官和任务范围，另行验证后再确定。
- 虫害识别。现网没有专门识别虫害的模型；番茄病害模型的一个类别是二斑叶螨危害，其余虫害只在资料库中提供资料。
- 配置文件和资料库中列出的其他病名。`configs/labels` 和资料库里的条目是开发计划和参考资料，不代表模型已经学会。

## 从哪里用

| 平台 | 入口 | 状态 |
| --- | --- | --- |
| 网页 | `https://agrivision.zchenh.xyz`，使用 `https://agriapi.zchenh.xyz` 的接口 | 现网运行中。资料库可以不登录浏览；拍照诊断、语音、问答和识别记录需要登录管理员账户。拍照诊断在生产环境中的现状见“看懂识别结果” |
| 本机 | 按下文第 1 节启动后，打开 `http://127.0.0.1:8000/?mode=live` | 需要先准备模型包，见“快速上手” |
| App | 用 `npm run build:app` 生成原生打包资源，再通过 HBuilderX 打包和签名 | 仓库没有记录已发布的安装包 |
| 微信小程序 | 按下文第 3 节构建离线演示工程或联网工程，再用微信开发者工具导入 | 尚未上线。离线演示工程使用演示账号；微信登录默认没有启用 |

网页、App 和微信小程序共用同一份源码，界面和功能保持一致；构建方法见下文第 3 节。

下图为手机宽度下的问答页面，是本机离线演示模式的界面示例，它不是生产环境的界面，也不用来说明尚未上线的新流程。截取日期是 2026-11-30，依据是原始截图文件的修改时间，以及同一目录里生成它的检查记录的时间。离线演示的示例结果和模拟回复不代表真实模型的识别结果。

![手机宽度下的问答页面，本机离线演示模式，2026-11-30 截取](docs/images/mobile-chat-preview.png)

## 快速上手

### 作为使用者

下面第 1 步说明现网资料浏览，第 2 步说明登录要求；第 3、4 步仅适用于已更新到本文所述识别流程的构建。现网请按实际页面提示操作，新版识别流程尚无已部署到现网的核实记录。

1. 用浏览器打开现网网页，在“作物资料库”里按作物查阅资料，这一步不需要登录。
2. 拍照诊断、语音输入、AI 问答和识别记录需要登录。当前是内测版本，只对管理员账户开放，不提供自助注册，账户由维护者提供。
3. 直接拍摄或上传照片，不用先选作物或部位。现有五个病害专家需要自然光下清晰的症状叶片近照；整株照片可作观察补充。照片太暗、太亮、太小或模糊时，应用会要求补拍，不会调用识别模型。
4. 按结果页确认或更正作物；也可以选择“不确定/其他”撤回选择。作物确认不能跳过逐图的质量、器官和病害模型检查；具体提示和后续操作见下表。
5. 看不懂结果、反复补拍仍无法判断或病害识别暂不可用时，可以直接用文字向 AI 描述症状，地区和生育期按需填写。上传照片本身不会自动请求 AI 问答。

### 看懂识别结果

按仓库中的源码，首次上传、补充照片和对话内加照片都不预选作物或部位。服务端先逐张检查画质，再识别作物和判断部位；自动调用病害模型默认关闭，正式路径由用户在结果页确认作物，且须通过调用权限、专家就绪、器官和拒识检查，才能得到病害结果。下表说明当前源码的提示，不表示新流程已部署到现网。

| 结果提示 | 含义 | 可以做什么 |
| --- | --- | --- |
| 疑似某种病害 | 照片通过了各项检查，病害模型给出了被接受的结果 | 结合资料卡和田间情况继续观察，必要时请植保人员确认 |
| 需要补充信息后再判断 | 照片可用，但模型的把握没有达到给出结果的标准 | 补拍更清晰的叶片近照，或用文字描述症状后提问 |
| 可能属于本版未覆盖的症状 | 照片通过了作物和部位检查，但病害模型认为症状不在它学过的范围内 | 查阅资料库或向 AI 描述症状 |
| 已识别为某作物，确认后开始识别病害（待确认作物） | 作物可信，专家和部位检查已通过，但尚未调用病害模型 | 点击“确认某作物并识别”，或“更换作物”；候选分数不代表实际正确率 |
| 暂不能确认作物／请核对照片中的作物 | 作物没有被确定地识别出来，或这张照片与同一记录里其他照片的作物不一致 | 从候选或可搜索列表中选择，或选“不确定/其他”；不会自动采用排在前面的作物。不同作物分别建立记录 |
| 识别到果实或根、整株，请补拍或裁剪出清晰的症状叶片近照 | 部位判断明确为非叶片，未调用现有五个叶片病害专家 | 补拍症状叶片近照；反复补拍仍无法判断时，改用文字描述症状后提问。手动选作物不能跳过非叶片检查 |
| 当前暂无法验证叶片，病害识别暂不可用 | 器官识别头未经模型认证，尚不能验证叶片；普通用户确认作物后仍不能调用病害模型 | 可以先确认或更正作物，继续用文字描述症状；这项限制不能靠重拍解除。本机管理员隔离试用可另行确认当前照片是所选作物的清晰叶片，结果标为实验 |
| 暂不支持某作物的病害识别／当前作物的病害模型尚未就绪 | 作物已确定，但没有就绪且允许调用的病害专家；作物种类识别不等于病害专家可用 | 查阅资料库或向 AI 描述症状 |
| 作物识别模型尚未就绪，或作物识别暂时不可用 | 识别服务没有加载模型，或暂时出错 | 稍后重试；本机运行时先确认模型包已就绪 |

确认后仍可通过“识别错了？更正作物”打开列表；选择“不确定/其他”会撤回当前照片的作物选择，清除其已有病害结论、叶片确认和管理员试用标记，并更新记录结果，不调用模型。确认或更正使用已保存的照片，不必重新上传。提交后先隐藏旧结果并显示处理中，成功后关联的旧识别回执保留为已被取代的历史；遇到结果已更新或提交结果不确定时，页面读取最新记录供核对，不自动重试。逐图提示见“图片识别结果”，一张照片通过检查不代表其他照片也通过。

下面两项决定一张照片能否走到病害模型。设计中的打算、开发中的进度和生产环境的实际状态是三件不同的事，分开列在下表；仓库里查不到生产环境的配置时写“未核实”。

| 事项 | 设计中的打算 | 开发中的进度 | 已核实的生产环境状态 |
| --- | --- | --- | --- |
| 判断照片部位（叶片、果实或根、整株） | 调用病害模型之前先检查照片拍的是哪个部位，现有五个病害专家模型只接受叶片；手动选作物不能跳过明确的非叶片判断 | 部位判断候选已导出，但器官认证未通过，不用于自动诊断。普通用户看到暂不可用；只有本机管理员隔离试用可以确认当前照片与作物的叶片声明，换照片或作物后失效，不能替代器官验收 | 未核实。生产环境加载的作物种类识别模型是否带有部位判断，仓库里没有记录 |
| 自动调用病害模型（拍照后不手动选择作物） | 用户手动确认作物是正式路径；自动调用由单独的开关控制，默认关闭，通过作物、未知作物、部位和模型就绪各项检查并达到门槛后才能打开 | 自动选择作物的代码已经写好，并经过多轮独立评估；评估中没有同时满足覆盖率和未知作物不被误送的要求，因此未获验收放行，目前由逐图的器官检查拦住 | 未核实。生产环境是否开启自动调用，仓库里没有记录，以实际的识别回执为准 |

设计见[系统架构](docs/architecture.md)第 5 节，开发评估的结果见[模型与数据现状](docs/model-status.md)，各环节的判定条件见[系统架构](docs/architecture.md)第 4 节。照片停在作物待确认、器官未认证或非叶片提示时，本次没有调用病害模型；反复补拍不一定能通过，可以改用文字描述症状后提问。

### 在本机运行

按下文第 1 节操作：第一次使用先运行安装脚本，然后启动服务并打开页面。修改前端后要重新构建，操作步骤都在第 1 节。

- 安装源码不会同时获得模型权重和训练图片。要让本机具备识别能力，需要另外准备模型包。
- 本机的图像模型包默认不加载，需要开启实验模型开关，具体条件见[系统架构](docs/architecture.md)“模型包的加载条件和位置”一节。
- 不连接模型时可以使用离线演示模式，用演示账号浏览界面和示例，但示例结果不代表真实模型的识别结果。

### 作为开发者

- 开发环境是 Python 3.12 和 Node.js 24，依赖安装和热更新开发的方法见下文第 1 节和第 7 节。
- 三个平台共用 `apps/client/src` 一份源码，修改共享代码后要核对三个平台；构建命令见下文第 3 节。
- 提交前运行下文第 7 节的仓库卫生检查。涉及数据和模型的工作先读[模型与数据现状](docs/model-status.md)，再按下文第 4 节操作。

## 现网模型

现网运行着五个作物病害专家模型和一个作物种类识别模型，另有语音转写模型。下表是总表；架构、数据、评估结果和已知限制统一维护在[模型与数据现状](docs/model-status.md)，那里更新后以那里为准。线上版本于 2026-12-12 复核。

| 任务 | 模型 | 识别范围 | 现网版本 |
| --- | --- | --- | --- |
| 作物种类识别 | 作物种类识别模型 | 16 种作物 | `crop-round2-dinov2-padded-retain-ft-internal-preview-20261128071519` |
| 病害识别 | 小麦病害专家模型 | 小麦，8 类 | `20261125-202036` |
| 病害识别 | 玉米病害专家模型 | 玉米，4 类 | `20261126-211334` |
| 病害识别 | 花生病害专家模型 | 花生，4 类 | `20261126-205154` |
| 病害识别 | 番茄病害专家模型 | 番茄，10 类 | `20261127-061900-internal-preview-20261127062702` |
| 病害识别 | 黄瓜病害专家模型 | 黄瓜，6 类 | `20261127-063437-internal-preview-20261127063835` |
| 语音转写 | 语音转写模型 | 中文 | `2024-07-17-int8` |

这些图像模型都处于内测阶段，尚未取得完整独立田间验收。病害模型在各自测试集上的准确率在 97.5% 到 98.9% 之间，但这些测试集和训练照片来自相同的公开数据来源；换到独立来源的照片上，玉米、花生和番茄模型的准确率明显下降。这些数字不能当作田间的识别准确率，各模型的评估口径见[模型与数据现状](docs/model-status.md)第 4 节。

要核对某个正在运行的服务加载了哪些模型包，查看它的 `GET /api/meta`。它用于核对模型包的就绪状态、标签与版本；还需要结合 `experimental` 字段、调用权限以及逐张图片的检查回执来判断，不能仅凭 `ready` 或 `labels` 就认为用户可以完成病害诊断。

## 三种新增作物的进度

萝卜、胡萝卜和土豆是正在推进的三种新增作物。它们的共同点是现网都还没有可用的病害诊断；各自的进展如下，依据均来自仓库内的文件。

| 作物 | 作物种类识别 | 病害识别 | 依据文件 |
| --- | --- | --- | --- |
| 萝卜（含白萝卜） | 现网支持，在 16 类之内 | 开发中，未上线。已训练包含花叶在内的 5 类新模型，只在开发评估中验证过；更早的 4 类候选模型没有达到验收标准 | [模型与数据现状](docs/model-status.md)第 1 节和“病害标签范围”一节；[模型工作区登记](configs/models/workspaces.json)的 `disease/radish`；[采集目标](configs/datasets/targets-v2/radish.json) |
| 胡萝卜 | 现网支持，在 16 类之内 | 开发中，未上线。整幅冠层照片上的病斑定位候选没有达到验收标准；单张叶片的病害分类还没有通过验收的模型，也没有新增的支持类别 | [模型与数据现状](docs/model-status.md)第 1 节和“胡萝卜是病斑检测”一节；[模型工作区登记](configs/models/workspaces.json)的 `disease/carrot`；[采集目标](configs/datasets/targets-v2/carrot.json) |
| 土豆 | 现网未支持；历史 20 类研究的四个新增类别之一，也包含在本机 24 类隔离试用作物识别模型中，未替换现网 16 类模型 | 尚未支持。仓库里没有土豆病害的模型、训练清单、采集目标或资料卡；作物种类识别不等于具有病害专家 | [模型与数据现状](docs/model-status.md)第 1 节的 24 类开发包、隔离试用记录及“16→20类冻结编码器对照”一节；[扩类实验配方](configs/experiments/crop20-retained-head-20261206.json) |

采集目标文件列出的是计划收集的病害和缺口，不是模型已经支持的类别。

## 日常维护入口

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

Git 保留源码、锁文件、必要配置、协作约定、模型现状和第三方许可/来源记录。开发进展、聊天摘录、过程截图、临时检查及服务器整理报告统一放本地 `docs/local/`，不提交 GitHub。供 README 等对外说明使用的展示图可以入库，放在 `docs/images/`，每张的来源须可核实、不含个人信息；两类图片的边界见 [AGENTS.md](AGENTS.md) 的“文件与事实”一节。`docs/` 的三个 JSON 有机器索引或素材署名用途，继续保留；数据、权重、数据库和实际环境配置沿用忽略规则。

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
- 默认拍照和诊断入口直接接收照片，不要求先选作物或器官。后端先检查画质，再判断作物和部位；作物、专家和部位检查通过时，结果页显示“确认某作物并识别”和“更换作物”，用户确认后才调用病害模型（`AGRIVISION_AUTO_ROUTING` 默认关闭）；作物不可信时给出可搜索的作物列表和“不确定/其他”，不自动采用排在前面的作物。确认后可以更正作物，或选“不确定/其他”撤回，清除该照片已有病害结论、叶片确认和管理员试用标记并更新记录结果。用户手动选择只替代作物判断，不跳过逐张图片的画质检查、明确的非叶片判断、专家就绪检查、调用权限和病害拒识。器官识别头未经模型认证时，普通用户确认作物后显示“病害识别暂不可用”，不要求重拍；只有本机管理员试用（`AGRIVISION_ALLOW_OWNER_LOCAL_TRIAL=1`）可以勾选当前照片与作物的叶片确认后调用专家，结果标为实验。创建记录或补充照片时写明作物的旧接口保持可用，但同样经过服务端的器官检查，客户端声明的作物或部位不能代替它；缺已验收器官头时明确提示暂无法验证叶片。知识条目、训练标签与验收能力分别显示。`/api/meta` 的 `ready` 与 `labels` 只表示模型包是否就绪以及它的标签；能否调用并完成病害识别，还受 `experimental` 字段、调用权限、逐张图片的质量和器官检查以及拒识机制的控制，见上文“现网模型”一节的说明。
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
| `AGRIVISION_AUTO_ROUTING` | 默认 `0`；为 `1` 时，作物、部位和专家检查都通过的照片会在用户确认前自动送给病害模型。关闭时手动确认作物是正式路径 |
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
| `data/datasets/<任务>/<作物>/<版本>` | 3.0 清理后的 `manifest.jsonl`、`splits.json`、`stats.json`、`provenance.json`、`rescan.json`、`evaluation-list-map.jsonl`、`fingerprint-gap.jsonl` 和 `freeze.json`（仅正式构建写出），以及签发训练准入后追加的 `admission.jsonl`；跨作物用 `all` |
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

`train` 另有两个默认关闭的参数：`--sampling-exposure <JSON>` 启用曝光上限采样，`--validation-sources` 让验证指标按来源分别报告。曝光上限的 JSON 须写明 `power`、`max_ratio`、`max_image_draws_per_epoch` 和 `max_group_draws_per_epoch`，并配合 `--sampling class-group --class-weight-power 0` 使用：每轮抽取次数在类别间平均分配，类内按各来源的保守组数分配，极小的来源没有保底；单张图片和单个组每轮的抽取次数不超过上限，超出部分分给同类其他组，分不出去的少抽并记录；一个组含有多个类别时，上限在该类别内计算。不传该参数时采样行为不变。

配置驱动的受控对照用 `ml.agrivision_ml.controlled_experiment`，每个对照一份配置，放在 `configs/experiments/`，同一条命令换配置即可运行：

运行前以配置的 `line` 或命令行 `--line research|production_candidate` 声明用途并绑定审批身份。研究线要求训练使用权覆盖研究用途，产物标记仅限研究、不得发布；发布候选线从训练起要求覆盖生产的训练、分发和部署使用权及初始化权重许可证据。缺少按用途核实的 `allowed_uses` 或证据时，只能诊断，不能导出、签发或执行；旧任务权重、教师模型和蒸馏特征不在本入口的范围内。

来源版本只通过 `configs/datasets/source-bindings.json` 的显式一对一映射与 `data/catalog/sources.jsonl` 关联，不猜测横线或下划线别名。映射格式是 `schema: agrivision-source-bindings/1`、`version`、`entries`；每项包含 `source_version`、`dataset_id`、`source_release`、`catalog_record_sha256`（来源表记录的 UTF-8 JSON，键排序、无额外空白、保留非 ASCII 字符后取 SHA256）和非空 `evidence`（每项 `path`、`sha256`）。缺失、歧义、版本或证据冲突时拒绝；文件由已核实的来源事实提供，本入口不代填许可或映射。

来源证据与通用清单入口共用 `agrivision-source-evidence/1` 契约，完整规则见 `data/AGENTS.md` 的 3.0 节。映射另须固定 `publication_id`，来源表记录的 `source_identity`、发布证据 JSON 和逐原件清单必须与预期版本及发布身份一致；原件与工作图身份分别保留。每用途采用公开 `evidence_file` / `evidence` 路径列表，兼容旧 `evidence_path`；多字段同时出现须为同一路径集合，每个用途的 `evidence_sha256` 和路径还须与该来源固定发布证据及映射相符。文件存在或当前字节可计算不构成预期摘要或许可核实，缺失、冲突和跨来源串用均拒绝。

只读诊断和正式入口共用逐行开发资格判断。隔离、待审、未决反对、缺少使用权或有效质量标签证据的行不参与选型；原清单及暴露历史保留。`development_eligibility` 列出每行样本ID、选入情况、排除原因、审核证据和分母哈希；这些内容绑定准入身份，空开发集或缺少任一目标类会阻断导出、签发和正式对照。玉米候选诊断排除 PlantWild、LeafNet2 和隔离开发行，PlantVillage仅在满足资格后用于评估。

报告版本为 `agrivision-controlled-report/2`：`conservative_groups` 及逐类/逐来源计数基于 `group_near`，表示保守近重复分组；真实独立采集身份未证实，`independent_capture_groups` 为 null，不把组数当独立采集数。报告分列原始开发行数、合格评分行数、排除数量和逐行原因。与基线比较须有相同且有效的开发分母哈希、选入样本ID和逐类分母；旧报告缺少身份、哈希错误或任一分母不同，只返回不可比较原因，不计算提升或回退数值。全体分母通过后，焦点召回还须类别、support及逐类记录一致；来源诊断子集另记录实际 `sources`、`selected_sample_ids`、`class_denominators` 和 `denominator_sha256`，绑定到合格开发身份，不能只按前缀或present判断。某项范围不同或旧报告缺少局部证据时，只省去该项差值与回退，在 `incomparable_metrics` 说明原因；整体Macro-F1继续比较，不用当前配置补旧报告证据。

```powershell
# 只做只读检查并打印每轮各类别的计划抽取次数、占比、短缺和训练准入状态；不创建实验目录，不使用显卡
.\.venv\Scripts\python.exe -m ml.agrivision_ml.controlled_experiment --config configs/experiments/maize-c0-clean-baseline.json --output artifacts/experiments/disease_classification/maize/<新实验名>
# 正式训练准入：只读导出待签发身份（C0 与 E1 可以一起导出），独立审核者签发凭据后追加准入记录
.\.venv\Scripts\python.exe -m ml.agrivision_ml.dataset_admission export --config configs/experiments/maize-c0-clean-baseline.json --config configs/experiments/maize-e1-resolution.json --out docs/local/<导出文件>.json
.\.venv\Scripts\python.exe -m ml.agrivision_ml.dataset_admission sign --export docs/local/<导出文件>.json --receipt docs/local/<签发凭据>.json
# 前置检查通过后训练并输出报告；--baseline 指向基线运行的 report.json 时附上与基线的差值
.\.venv\Scripts\python.exe -m ml.agrivision_ml.controlled_experiment --config configs/experiments/maize-e1-resolution.json --output artifacts/experiments/disease_classification/maize/<新实验名> --execute --baseline artifacts/experiments/disease_classification/maize/<基线实验名>/report.json
```

玉米首轮对照的配置是 `configs/experiments/maize-c0-clean-baseline.json`（C0 清洁基线，224 输入）和 `configs/experiments/maize-e1-resolution.json`（E1 分辨率对照，384 输入），两者只在输入分辨率、微批、累积步数和显存回退上不同。配置里曝光上限的数值（单图每轮最多 2 次、类别内单组每轮最多 54 次）已按裁定设定：普通锈病只有一组 54 张图片，每轮 54 张各抽一次；同一类别、同一组的图片先跨来源合并计算容量，再分到各来源。四个类别的目标抽取次数相同，受上限约束少抽的数量在报告里按类别列为短缺，不称为均衡。E1 显存不足时先减小微批并增加累积步数，仍不足则退到 320，每次尝试使用实验目录下的新子目录，有效批量和更新步数不变。入口在创建实验目录和加载显卡之前核对实验目录位于配置的 `output_root` 之内且是新的、清单已冻结且内容哈希一致、清单行的用途与审核状态相符、覆盖本次运行身份（配置、初始化权重、实际加载的源码、清单内容）的训练准入记录有效；任何一项不满足都拒绝运行并说明原因。执行身份按已加载模块的文件计算，这些文件必须就是仓库里已核验的那一份。配置中的清单路径是必填项，清单不存在或未冻结时不会回退到其他清单。实验目录须是 `artifacts/experiments/` 下的新目录，实验名先对照 `artifacts/history.zip` 确认没有用过。

训练和推理都直接从原图按配置的边长生成输入。选型按组隔离的开发集 Macro-F1，开发集不是盲测。实验目录下的 `report.json` 给出指定类别（玉米为普通锈病）的召回、最差类召回、各类 group_near 保守近重复组数、每轮各类别实际被抽到的次数与占比及短缺、PlantVillage 上的表现和 CPU 双线程的 P50/P95 时延，各项分母按实际清单计算。时延只用训练划分里每个类别按清单顺序最前的 2 张图片（共 8 张）测量，报告的 `cpu_latency` 一节写明了所用图片，它不代表整个划分的图片分布；开发集的指标按“全部合格开发验证行”和“其中经过盲审的合格开发行”分开列出，`development-predictions.json` 保存逐张预测结果供配对检验。因显存不足退到更低分辨率的结果在报告的 `resolution` 里单独列出，与基线比较时标明不是配置分辨率上的对照。优胜方案之后用三个配对的随机种子复核，这一步不在该入口内。清单目录下的 `freeze.json` 记录冻结状态和各文件哈希，`training_allowed` 固定为 false、`method_approval` 为空：构建脚本只冻结版本，不准入训练；这两个字段在签发后也不改写。训练准入是独立的一步：`ml.agrivision_ml/dataset_admission.py` 的 `export` 只读导出待签发的身份（清单绑定、各实验的配置、初始化权重、源码哈希和每轮各类别的抽取次数），独立审核者签发凭据后 `sign` 向清单目录的 `admission.jsonl` 追加一条记录，全部签发历史保留。签发凭据是 JSON 文件，包含四个字段：`decision`（`approved` 或 `conditionally_approved`）、`reviewer`（审核者标识，须在环境变量 `AGRIVISION_REVIEWER_IDS` 接受的名单内，见第 2 节的配置说明）、`conditions_satisfied`（须为 true）和 `identity`（须与导出文件里的 `identity` 完全相同）。`sign` 只把记录写进它实际核对过的清单目录，导出文件里的清单路径与该目录不一致时拒绝签发。这份训练准入只对受控对照入口 `ml.agrivision_ml.controlled_experiment` 有效；共享训练器 `ml.agrivision_ml.train` 不受这份准入限制。入口只执行被有效记录覆盖的运行，签发之后源码、配置、权重或清单内容有变化，旧记录即失效。字段名和清单行字段的对应关系只在 `ml/agrivision_ml/frozen_dataset.py` 里。入口按清单行的 `usage` 取训练行和开发行，要求用途为 train 的行审核状态为 `accepted_proxy` 或 `verified` 且各项可训练检查通过，采样和划分隔离使用查重合并后的组 `group_near`。当前清单 `v20261222-04` 尚未签发准入记录，入口因此拒绝执行训练。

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
| 配置驱动的受控对照／玉米首轮 C0 与 E1 | `ml/agrivision_ml/controlled_experiment.py`；`configs/experiments/maize-c0-clean-baseline.json`、`maize-e1-resolution.json`；默认只做只读检查并打印每轮各类别的抽取次数和准入状态，`--execute` 才训练，清单未冻结、内容不符或没有覆盖本次运行身份的准入记录时拒绝运行；`ml/agrivision_ml/dataset_admission.py` 负责导出和签发准入记录 |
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

现网版本的本机代理基线入口是 `scripts/production_baseline.py`，配置在 `configs/models/production-baseline.json`。真实输入访问与运行继续暂停，须由 owner/数据保管者另行明确输入、字段、用途和固定身份并审核。本机脚本不签发授权；配置、许可证字符串和收据里的署名文字都不证明真实批准。操作者须在配置之外显式提供已获独立批准的收据路径及固定 SHA256；`scripts/production_baseline_access.py` 在跟随任何配置、协议或输入路径之前，完整核对收据schema、允许决定、用途、版本、身份、路径及所有角色范围。配置一次读取，先与外部固定摘要比较，再从同一份字节解析；后续摘要与授权上下文复用该快照。代码只检查绑定和范围，不认证保管者本人，不能自行生成收据补齐准入。

plan/freeze缺少成对收据参数时，解析参数即拒绝；load_config缺少对应的合格收据也在任何read/hash/parse前拒绝。不因配置位于仓库或docs/local而先读配置再返回unknown。

输出父目录不授予协议读取权限。收据的 `protocol_access` 须明确 `purpose=current_baseline_protocol`、精确 `read_path`，以及允许创建时的精确 `new_directory`；两路径必须一致。只读准入时 `new_directory` 为 null，不能借此冻结。邻接历史目录和未明确列入的同名 protocol.json 在打开前拒绝，不先读取辨别schema。freeze只独占创建精确的新目录及文件，已有空目录也不认领；旧状态只由已有审计记录表达。

T 池在任何行选择、解析、原表摘要、许可、暴露或类别统计前分流，只引用已批准聚合收据中的池、版本、划分、批准总数、来源身份和既有收据摘要。缺失、重复、失配或用途不明时显示 unknown，完整协议阻断，不填0或回扫原表。A/B 及其 rights/strata/许可证据、模型包和训练血缘须先整体通过收据准入；混合或保护来源只能引用当前独立获准的开放投影，不能先读全表再筛。暴露表只允许 train-only 投影及明确声明的 train-only 来源物料，不自动寻找邻接 sources.csv。旧混合训练清单的血缘摘要只能引用既有批准身份，不重新计算原表摘要。输入/模型/图像访问均按角色检查固定身份，数据读取权限和逐行评估许可分别校验。

评估许可仍由 `evaluation_authorizations` 绑定来源、版本、证据和具体运行范围，并要求行状态明确允许；缺失、歧义、冲突或待核行不能送入模型，零授权在加载前停止。合格图的预处理、预热和正式调用复用同一份校验字节；保留完整原始向量，候选与 API 共用六位小数及稳定排序。病害标签不能用于作物种类评分，缺类/零样本指标写 NA，声明组数不作为独立采集数。协议版本1至4只保留历史审计，装载时先拒绝，不重开其配置或输入；版本5绑定外部访问收据，旧输出不补身份。真实合规版本5协议尚未交付；此前 j 是越界尝试审计，原位隔离保留，不能用于训练、选型或评估。脚本仅用于已授权本机 CPU 代理诊断，不训练、上传、部署或更改现用包，不作为线上实测、验收或发布依据。CPU intra-op 由配置固定，实际 intra-op/interop 写入摘要，interop 和 torchvision/timm 等版本纳入身份检查。

全协议的包身份仍完整校验：权重逐次请求64KiB有界流式摘要，元数据检查上限1MiB；身份缓存仅保留摘要、所需身份字段与血缘，不存整包。plan/freeze/load/report及批次父方不隐式捕获完整权重。显式单项和每个批次子进程传递活跃run，完成全协议校验及现场预检后才捕获当前模型的不可变metadata/weights快照，最多保留这一份；其他模型只有有界身份检查。构造仍从同一快照的BytesIO加载，不再传包路径二读；缺快照或错身份拒绝，不隐式回退读盘。普通Predictor入口和图片/完整向量/六位候选规则保持。

`peak_rss_bytes`仍是进程生命周期高水位，不是模型净内存或云端RSS。新增`before_package_snapshot`/`after_package_snapshot`记录当前包捕获前后，原`before_model_load`/`after_model_load`/`peak`保留；模型前点位已包含当前快照，前置协议/开放数据检查、库、流式缓冲、当前权重快照及反序列化等都可能贡献高水位，不能将两个峰值之差当成当前模型内存差。本次仅静态/假模型验证，不声称任何旧实际指标已错。

```powershell
# 以下仅说明获准后接口；当前真实命令暂停。收据和摘要须来自独立授权，不能从本配置生成。
.\.venv\Scripts\python.exe scripts/production_baseline.py plan --assets-root <获准输入检出> --access-approval <获准收据> --access-approval-sha256 <固定摘要>
# 固定协议到新目录；评分代码有未提交改动时拒绝
.\.venv\Scripts\python.exe scripts/production_baseline.py freeze --assets-root <同上> --access-approval <同上> --access-approval-sha256 <同上> --output artifacts/experiments/production-baseline/<新目录>
# 默认仅调度冻结授权计数大于0的A/B项；全零时只计数，不启动模型进程
.\.venv\Scripts\python.exe scripts/production_baseline.py measure --protocol artifacts/experiments/production-baseline/<目录>/protocol.json --access-approval <同上> --access-approval-sha256 <同上>
.\.venv\Scripts\python.exe scripts/production_baseline.py report --protocol artifacts/experiments/production-baseline/<目录>/protocol.json --access-approval <同上> --access-approval-sha256 <同上>
```

默认批次跳过零授权 A/B 项后继续调度有授权项，封存池始终只计数；显式 `--run` 的零授权项仍在加载模型前拒绝，实际执行也保留逐行权限检查。全零批次返回 `count_only`，不创建测量目录或执行记录。含有授权项的批次将状态记入绑定协议身份的 `execution-state.json`，已有记录不覆盖；报告据冻结协议展示零授权的具体原因，据匹配的批次记录区分未启动、失败与中断，没有记录时标为未知，不凭空目录推断。

独立 `measure --run <id>` 在现场预检后按 run 独占创建 `run-execution-<run ID 的 SHA256>.json`，与默认 `batch` 共用成功、失败、中断和输出哈希收尾。同一当前有效协议中，A 执行后可直接启动另一个未执行、未被批次占用的正授权 B，不需要再次 freeze；B 不回写 A 的记录或输出。注册时短暂互斥，防止单项与批次竞争领取；批次的全局 `execution-state.json` 和同 run 的已有记录/输出仍不接管。旧全局 standalone 记录只读保留，其中未归属的 not_started 占位不占用其他 run。报告只读汇总各自记录，不把占位当成真实执行归属。修源码后仍须另版固定协议，这与有效协议内连续启动不同 run 是两件事。

默认批次为子进程显式传入绑定协议路径/指纹、run 与父方归属的一次性 `--parent-token`；子进程只读父执行记录，排他领取后执行，不竞争写父记录。该标记不授予样本评估权限；领取文件保留以阻止重放。没有父标记的单项不会自动变成子进程。独立单项与批次均受同一结果完整性校验，模型前的零授权拒绝不生成执行记录或领取文件。

批次正常退出不等于结果已经核验。报告先采用匹配的失败、中断或运行中记录；双输出文件不能覆盖这些状态。只有执行记录绑定当前协议且正常退出、两份输出哈希与记录相符，且 run/评分提交/完整模型包/开放投影/样本选择身份与冻结开发分母一致，并逐行核对数量、权限与暴露状态、全类别向量、决策、分层指标及时延后，才显示“完成”。这些校验也受相同访问收据约束，不能借报告或摘要核验重开保护表。无匹配执行记录或缺字段的旧输出只作审计，不补写身份，也不只凭文件名或 summary 自述判完成。

大Teacher入口用`--phase profile`、`extract`、`fit`分别生成精确身份；未加`--execute --approval <收据>`时只读取元数据与校验值。DINO-L使用本地timm权重，BioCLIP 2只加载视觉塔；两者不导出重复骨干。`fit`只在train拟合并由固定val选C，最终图像不参与。可选BioCLIP、ONNX依赖放隔离训练环境，普通API不依赖它们。前景掩码是单份可再生缓存；通用saliency不能直接当作已经验证的叶片分割或器官真值。

共享分类训练器可通过`--distillation`读取已审核的JSON配方，须同时使用`--development-only`。配方绑定训练清单、Teacher训练目标NPZ及元数据的SHA，并声明蒸馏温度与三项损失权重；可绑定原Teacher的来源均衡配方，沿用分来源验证选轮。Teacher不驻留GPU，训练投影单独保存，在线仍只加载标准Student的`weights.pt`和`metadata.json`。普通CE默认行为不变；实际训练仍须独立审核数据、配方和预算。

既有胡萝卜研究探索包括清晰叶片近照分类，旧OPTIMA/YOLO俯拍区域定位另保留研究身份；本轮新增能力的器官、任务和支持范围另行验证确定，尚无可发布的单叶分类包。叶片类别、健康参考、未知异常和采集组须先审核；模型与数据的实际进展见[模型现状](docs/model-status.md)。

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

两项数据索引工具共享 prepared CSV、检测 JSON 和 3.0 JSONL 元数据发现范围。3.0 仅登记元数据，未执行物理路径及跨集隔离核查。

视觉辅助为单独的测试参考能力，默认关闭；仅在服务端显式设置`AGRIVISION_ALLOW_EXTERNAL_VISION=1`、处于现有管理员本机隔离试用范围且使用者逐张同意外发及可能计费后，才可向已有配置的视觉提供商发送当前照片。只发送缩放、去元数据的选中图片及本次问题和匹配知识资料；不发送账号、位置字段、私有笔记或其他图片，像素内敏感内容仍由使用者确认。失败不自动重试计费，回答标记“AI 视觉辅助参考，非确诊”，仅作为对话，不覆盖本地病害结果或质量验收状态；本机功能验证不代表云端发布。

ModelBundle v2 为可选模型描述格式：同目录的 `metadata.json` 仍优先；缺少它时读取 `bundle.json`，仅接受包内固定 `weights.pt` 并核对完整 SHA256，目录或文件的符号链接/junction、包外路径及哈希不符均拒绝。描述符外层字段不覆盖内嵌元数据的标签、预处理或准入/发布标记，原 API 发布检查仍执行；无效包保持未就绪/服务失败状态，不启用缓存旧结果或静默切换格式。元数据/状态读取 v2 包会校验权重摘要，实际大包开销本次未测；未迁移任何在用权重或服务。

v2 预测器缓存以已验证的完整权重 SHA256 和描述符内容/格式为身份，同大小同时间戳替换也必须失效；重载仅消费同次校验保留的不可变字节。重复状态查询及热预测仍逐次完整核权重摘要，不能以时间戳/大小替代完整性校验；legacy 路径不增加权重读取。

数据适配器仅做 v1 元数据规范化，不签发训练或保护审核。示例配置位于 `configs/datasets/adapters/`；替换为已核作者标签映射，逐行明确 `source_release`、`organ` 和 `split`，不能把模型类名自动当作者真值。旧调用缺器官或依赖默认 `reference` 划分时须显式迁移，否则拒绝；未知组仍为 `unknown`，输入自称已核验/可训练/保护通过均不继承。父图、用途和保护证据仍须由正式准入流程绑定。

```powershell
.venv/Scripts/python.exe -m ml.agrivision_ml.dataset_adapter --adapter configs/datasets/adapters/cucumber.json --input <显式元数据.jsonl> --output <不存在的规范清单.jsonl>
.venv/Scripts/python.exe -m pytest tests/ml/test_dataset_adapter_guard.py tests/ml/test_dataset_adapter_cli.py -q
```

CSV、JSON 行数组及 JSONL 共用已有元数据读取器；不扫描图片、不改原件、不重划、不覆写已有输出。`training_allowed` 始终为 `false`，示例配置与规范化成功均不代表真实来源已获准。


EvalCard v2 只汇总功能证据，不给模型科学指标、L2/L3或田间质量背书。`configs/routing/eval_suite.json` 是明确标注的合成契约示例；`evidence_scope=synthetic-only` 的 PASS 仅表示调用者列出的合成检查通过。真实装载、API及视觉调用分别声明 `model-load`、`api-functional`、`vision` 类型，须在调用者本地套件中预先绑定相对 JSON 回执入口及 SHA256，并用 `--evidence-root` 显式限定根。装载另绑定 v2 描述符身份，API另绑定源码快照；缺回执、身份变化或类型降级均不产生真实操作 PASS。回执身份检查不能代替其出具者真实性审查，私有回执和绑定套件不入 Git，工具不启动这些操作。

```powershell
.venv/Scripts/python.exe -m ml.agrivision_ml.eval_card --suite configs/routing/eval_suite.json --observations <本次合成检查.json> --output <不存在的卡片.json>
.venv/Scripts/python.exe -m pytest tests/ml/test_eval_card_guard.py tests/ml/test_eval_card_cli.py -q
```

v1 无类型或仅凭 `passed` 的旧套件须显式迁移到 v2，不自动当成真实证据。卡片保留 `quality_gate_passed=false`、`field_verified=false`、`scientific_metrics=null`；功能失败写出 FAIL 卡片并以非零退出，已有输出不覆写。测试仅生成临时模拟回执，未请求真实服务、加载真实包或付费。
