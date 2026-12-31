<p align="center">
  <img src="docs/images/agrivision-logo.png" alt="宛田观叶 · AgriVision 标志：取景框中的作物叶穗" width="144" height="144" />
</p>

<h1 align="center">宛田观叶 · AgriVision</h1>

<p align="center">把作物照片、观察记录和农业知识放在一起，从拍下一片叶子到知道下一步该做什么。</p>

<p align="center">
  <a href="#五分钟体验">开始体验</a> · <a href="#产品预览">看看界面</a> · <a href="#开发入口">开发指南</a>
</p>

[![License: PolyForm Noncommercial](https://img.shields.io/badge/License-PolyForm_Noncommercial-267a5d)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-267a5d)](requirements-lock.txt)
[![Vue 3](https://img.shields.io/badge/Vue-3-267a5d)](apps/client/package.json)
[![Uni-app](https://img.shields.io/badge/Client-Uni--app-267a5d)](apps/client/src/manifest.json)
[![Repository hygiene](https://github.com/ChenZHIHAO-dev/AgriVision-system/actions/workflows/hygiene.yml/badge.svg)](https://github.com/ChenZHIHAO-dev/AgriVision-system/actions/workflows/hygiene.yml)

**Web 内测 · App 打包资源 · 微信开发者工具工程**，共用一份客户端源码。
源码按非商业许可提供；模型、数据与正式发布分别管理。

[产品预览](#产品预览) · [能做什么](#能做什么) · [五分钟体验](#五分钟体验) · [开发入口](#开发入口) · [开源边界声明](#开源边界声明)

## 产品预览

首页标志沿用[项目既有品牌设计](apps/client/branding/wan-nong-logo-v1.png)，仅等比例缩小压缩。原品牌文件于 2026-11-26 首次入库（非设计创作日期）。

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/mobile-chat-preview.png" />
  <img src="docs/images/web-knowledge-library.png" alt="Web 产品界面：桌面为公共资料库，手机宽度为离线问答入口，均无用户病例" />
</picture>

宽屏显示公开 Web 资料库，窄屏显示手机宽度 Web 离线问答；都不是真机 App 或微信截图。
桌面截取日期未核；手机历史公开说明记为 2026-11-30，未重核原记录。图片中的旧支持标签不代表当前验收结果。

<details>
<summary>查看手机宽度的离线问答界面</summary>

<img src="docs/images/mobile-chat-preview.png" alt="手机宽度 Web 离线问答入口，空对话，无真实病例或诊断输出" width="390" />

这是手机宽度 **Web 离线演示**，不是 App 或微信真机截图。
历史公开说明记为 2026-11-30，本次未重新核实原始截取日期。
演示使用本地资料与模拟交互，不连接真实问答服务。

</details>

App 与微信暂无可核实的公开真机截图，保留文字说明，不以 Web 截图冒充。

## 能做什么

拍照前不用先选作物。应用逐张说明照片是否可用、识别到了什么，以及下一步可以做什么。
识别用于辅助观察，不替代病原确诊或植保人员判断。

| 能力 | 状态 | 真实范围与边界 |
| --- | --- | --- |
| 拍照、上传与逐图回执 | 框架支持 | 先检查画质，再判断作物与部位；质量不合格提示改善拍摄 |
| 作物确认与分作物专家 | 框架支持 | 拍后可确认、更正或撤回；只有就绪且获准的专家才可调用 |
| 未知拒识 | 框架支持 | 依包内阈值与 OOD 配置返回不确定；不保证拦下所有未知症状 |
| 资料库、文字问答与记录 | 框架支持 | 公共资料可浏览；真实问答与记录需要账户及服务端配置 |
| 语音转写 | 框架支持 | 另备语音权重后转为可编辑文字，用户发送后才提问 |
| 主动视觉辅助 | 开发中 | 接口已实现、默认关闭；仅合规本机管理员逐图同意外发及可能计费后使用，非确诊 |
| 部位认证与自动专家路由 | 开发中 | 自动路由默认关闭；未认证部位、无模型或权限不足时停止，不让确认操作绕过检查 |
| 新作物与病害版本 | 开发中 | 萝卜含白萝卜、胡萝卜和土豆分别验证；物种识别不等于病害支持 |
| 全部器官、全部病虫害通用诊断 | 未支持 | 不承诺根部内部病变、任意冠层或任意虫害识别 |

历史内测记录涵盖 16 类作物识别，以及小麦、玉米、花生、番茄、黄瓜五个病害专家。
这是已有包的记录，不代表干净检出附带模型，也不保证普通用户能完成诊断。
番茄标签含二斑叶螨危害，不等于具备通用虫害识别。
具体版本、开发指标与缺口见 [模型与数据现状](docs/model-status.md)。

### 拍照之后，保留你的判断

1. **拍照或上传**：先拍清楚当前观察部位，不必先猜作物或病名。
2. **确认作物**：按提示确认或更正；选“不确定/其他”可撤回，旧结论不继续沿用。
3. **理解结果**：匹配且获准的专家可给参考结果，也可能拒识或说明暂不可用。
4. **继续观察**：在同一记录补充照片与生育期等信息，结合资料继续提问，之后回看变化。

器官未认证时，应用明确说明当前无法验证拍摄部位，本地病害识别暂不可用。
这与照片模糊不同；重复确认作物不能让未认证能力通过。
“健康参考”只针对本版支持类别，不表示植株没有任何病害。

## 从哪里用

- **Web**：有历史网页内测记录；公共资料可匿名浏览，识别、问答、语音与记录需获准账户，自助注册未开放。本页不承诺实时公网可达。
- **App**：共享源码可生成原生打包资源，再由 HBuilderX 打包与签名；没有已发布安装包可供本页下载。
- **微信小程序**：提供开发者工具离线演示和联网构建；尚未上线，真实微信登录默认关闭。

构建通过不等于三端完成真机验收，也不代表新版流程已部署。

<a id="快速上手"></a>

## 五分钟体验

已有 Node.js 24 和 npm 时，可先体验不依赖 Python、模型或训练数据的前端。
首次安装耗时取决于网络与环境，“五分钟”描述体验路径，不是安装时长承诺。

```sh
git clone https://github.com/ChenZHIHAO-dev/AgriVision-system.git
cd AgriVision-system
npm ci
npm run dev
```

打开终端显示的本地地址（默认 `http://127.0.0.1:5173`）。
使用全新浏览器会话，或在“我的 → 设置”选择 **preview 离线演示**，再进入演示账号。
已保存的 live 设置可能覆盖构建默认值；无需为离线体验填写真实密码或 API 凭据。

可以体验资料浏览、示例记录和模拟交互；**没有真实图像推理、真实语音转写或真实 AI 回答**。
示例结果不代表识别效果。不要上传私人照片来验证演示准确率。
真实推理需要另备合法且相容的模型包；真实语音和外部问答也各有依赖。

<a id="1-本机启动"></a>

### 在本机运行

Windows 完整安装与本机启动入口如下；先安装 uv、Node.js 24，Python 环境由脚本准备为 3.12。
脚本安装依赖并构建客户端，**不提供模型或数据，也不启动训练**。

```powershell
.\scripts\Setup.ps1
.\scripts\Start.ps1
```

其他平台可分别启动前后端；配置、账户、端口与构建命令见 [使用与运行指南](docs/usage.md)。
已有环境不必重装；不要用本机启动脚本覆盖正在运行的服务。

## 数据如何流动

```mermaid
flowchart LR
  C["Client · Web / App / WeChat"] --> A[FastAPI]
  A --> Q["M1 · Quality"]
  Q --> R["M2 · Crop + Organ"]
  R -->|"必要时拍后确认"| E["M3 · Experts"]
  E --> O["M4 · OOD"]
  O -->|"参考结果或拒识"| C
  A -.->|"用户主动、逐图授权、可选"| V["M6 · VLM + RAG"]
  V -.-> A
  classDef check fill:#edf5f0,stroke:#267a5d,color:#183d2d;
  class Q,R,E,O check;
```

文字顺序：客户端 → API → 画质 → 作物与部位 → 专家 → 参考结果或拒识；视觉辅助另走主动授权支路。
这是框架调用关系，不是每张照片都能完成的成功路径。
画质、部位、专家就绪、权限或未知拒识任一步不满足都会停止。
语音独立转为可编辑草稿，主动发送后才进入问答，不依赖视觉识别成功。
更多接口与停止条件见 [系统架构](docs/architecture.md)。

## 隐私与使用提示

- 上传、问答与记录按账户权限处理；真实部署的数据保存策略由服务维护者明确，不承诺端到端加密或自动匿名。
- 地区、生育期等信息按需填写，保存选填信息本身不会自动请求 AI。
- 视觉辅助默认关闭。合规本机试用须逐图明确同意外发与可能计费；更换图片、作物或撤回后授权失效。
- 外发前会缩放并移除图片元数据；像素中的人脸、标牌等内容仍需用户自行确认。
- 不外发账号、位置字段或私有笔记；失败不自动重试计费，回答标为“AI 视觉辅助参考，非确诊”。
- 拒识不会自动转发图片给视觉模型，也不会自动开启付费问答。不要在提问中发送密码或密钥。

<a id="代码与协作入口"></a>

## 开发入口

推理解耦的默认 local / 显式 remote 配置、独立节点和验证命令见[双模式网关说明](docs/usage.md#独立推理节点与双模式网关)，协议与权限边界见[系统架构](docs/architecture.md#版本化推理边界)。这些源码入口不代表公网已迁移或授权外传图片。

客户端为 [Uni-app / Vue / TypeScript](apps/client)，API 为 [FastAPI](services/api)，训练与推理共用 [Python 模型库](ml)。

- [使用与运行指南](docs/usage.md)：模式、账户、构建、语音、部署与故障排查。
- [系统架构](docs/architecture.md)：接口、权限、路由、模型包与兼容边界。
- [模型与数据现状](docs/model-status.md)：来源、科学指标、任务覆盖与未测限制。
- [数据与实验指南](docs/data-workflow.md)：清单、冻结、受控对照与生产基线入口。
- [语音输入](docs/speech-input.md)：录音、转写和平台权限。
- [协作约定](AGENTS.md)：分支、审核、非源码资产及验证要求。

<details>
<summary>常用源码检查（不训练、不部署、不调用付费服务）</summary>

```sh
npm run typecheck
npm run test:frontend
npm run check:hygiene
```

Python 检查需先准备相应依赖；按影响范围选测试，不为文档调整跑真实数据评估。
冻结源码不自动格式化，前端三端构建、真机检查与生产发布分别报告。

</details>

### 数据适配器

新增来源优先配置 [configs/datasets/adapters](configs/datasets/adapters)，复用同一适配器。
每行必须显式给出匹配的器官、来源与划分；归一化不授予训练许可，不从模板推断照片真值。
数据身份、父图/组、权利与保护证据仍由准入流程核实，详见 [数据与实验指南](docs/data-workflow.md#数据适配器)。

### ModelBundle v2

ModelBundle v2 可选读取包内描述符，保留 legacy 元数据优先规则。
拒绝包外路径、链接逃逸及哈希不匹配；同大小同时间戳替换也会使缓存失效。
热查询仍完整校验 v2 权重摘要，不能把它当作已完成性能优化，见 [模型包装载](docs/architecture.md#模型包的加载条件和位置)。

### 功能评估卡

EvalCard v2 的功能 PASS 与模型科学质量分开。
合成检查不能成为真实操作证据，私有回执由调用者显式相对入口及摘要绑定；缺项不能真实 PASS。
卡片不授予 L2/L3、田间认证或部署，详见 [功能评估卡](docs/data-workflow.md#功能评估卡)。

## 开源边界声明

本仓库仅开源应用源码、接口框架、训练/评测脚本与配置契约；不分发训练数据集、预训练/微调模型权重、生产凭据或用户上传数据。

模型包、特征、原始/处理数据、标注与成员清单不随项目提供；不要把它们加入提交、PR 正文或附件。
少量既有图鉴与病害展示素材有独立来源和授权，其中部分源自公开数据集；不声称仓库“零图片”或“零数据集来源图片”。
它们不构成可直接使用的训练数据集，不因项目许可而被重新授权。
逐图归属保留在 [图鉴来源](docs/crop-photo-sources.json) 与 [病害示例来源](docs/disease-example-sources.json)，参见 [第三方资源说明](THIRD_PARTY_NOTICES.md)。

项目自有源码与未另行声明的文档依 **PolyForm Noncommercial 1.0.0** 使用，不是任意商用或 OSI 许可承诺。
第三方内容依各自原授权；分发须保留 [NOTICE](NOTICE) 及适用署名。
完整许可：[LICENSE](LICENSE)。
