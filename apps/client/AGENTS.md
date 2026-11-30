# 共享客户端约定

继承根约定。命令从仓库根执行，操作说明统一维护在根 `README.md`。

## 源码与平台规范

- Web、App、微信小程序共用 `apps/client/src/` 的 Uni-app、Vue、TypeScript 源码。
- `platforms/web`、`platforms/app`、`platforms/wechat` 仅存平台规范，不是三份独立业务源码。
- 平台专项 `AGENTS.md` 位于 `src` 的兄弟目录，不会自动作用到 `src`；按下表显式读取。

| 修改范围 | 必须读取 |
| --- | --- |
| Web 的 H5 条件分支、浏览器连接或网页构建 | [platforms/web/AGENTS.md](platforms/web/AGENTS.md) |
| App 的 APP-PLUS 条件分支、原生权限或打包 | [platforms/app/AGENTS.md](platforms/app/AGENTS.md) |
| 微信 MP-WEIXIN 条件分支、工程或联网包 | [platforms/wechat/AGENTS.md](platforms/wechat/AGENTS.md) |
| 共享组件、页面、样式、请求/状态、manifest、pages 或构建链 | 上述三份平台约定 |

## 三端同步

- 共享交互、文案、图标与视觉修改以同一份源码实现；同步核对三端效果。
- 平台差异通过 `H5`、`APP-PLUS`、`MP-WEIXIN` 条件编译或既有平台适配实现，避免复制页面维护。
- DOM、浏览器媒体与存储 API 放在 H5 分支；微信与 App 使用对应平台支持的接口。
- 同步目标是信息、操作与状态一致；胶囊、安全区、键盘、相机和录音保留平台适配。
- `src/art` 和 `src/static` 是素材源码边界；保留配套来源与署名，修改图标源后才再生图标。
- 修改共享规则时同时检查 `tests/frontend`，测试目录外的实现也受本约定约束。

## 模式与产物

- `preview` 为离线演示，`live` 为真实 API；示例结果与真实模型结果分别标明。
- Web/App 的保存设置可能覆盖构建默认；微信模式与地址由专用构建固定。
- `src/lib/transport.ts`、`bootstrap.ts` 的模式、地址与会话边界应保持一致。
- `dist/` 是构建产物，不在其中开发、放协作规则或手工修补问题；从源码重建。
- 真实 `.env*`、AppID、服务密钥、微信 private config 和构建产物不提交 Git。
- 客户端只接收公开连接配置，外部服务密钥留在后端。

## 验证与交付

- 先运行 `npm run typecheck` 和相关前端测试；共享行为改动运行 `npm run test:frontend`。
- 需要验证构建时，按受影响平台顺序执行 H5、微信、App 命令；同一工作区不并行跑多份 Uni-app 构建。
- 三端共享 UI 或构建配置改动应覆盖三端构建；单端分支修改覆盖该端，并检查共享源码是否受影响。
- 常规微信验证用 `npm run build:wechat`；需要验证真实联网包时再按微信专项使用 `-- --live`。
- 构建会更新本机产物；先核对正在导入的微信工程，保留明确的 live/preview 用途。
- 对照实际产物目录检查结果，不能根据旧目录存在就认定本次已构建。
- 分别报告类型/测试、构建、接口联调、模拟器/真机和发布状态；未执行的层次明确说明。
- 相机、麦克风、键盘、安全区及权限拒绝/取消路径需要对应平台验证；编译通过不能代替这些验收。
- 共享修改尚未在某端验证时，记录具体端与未验项目，不宣称三端已同步验收。
- 发布、签名、微信审核和生产服务更新按任务授权执行，不由本机构建隐式触发。
