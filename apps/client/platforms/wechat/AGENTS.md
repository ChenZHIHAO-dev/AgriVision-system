# 微信小程序约定

本目录仅存平台规范。修改共享源码的微信行为时，由 `../../AGENTS.md` 显式路由读取；本文件不会自动作用到兄弟 `src`。

## 源码、模式与工程

- 业务源码为 `apps/client/src/`，微信差异使用 `MP-WEIXIN` 条件分支。
- `npm run build:wechat` 生成离线工程 `apps/client/dist/wechat/preview`。
- `npm run build:wechat -- --live` 生成实际 API 工程 `apps/client/dist/wechat/live`。
- `live` 与 `preview` 都是编译产物，不是两套源码；禁止在生成 JS/WXML/WXSS 中开发。
- 微信开发者工具导入具体工程目录，重新编译后验证；先核实当前打开的是哪一份。
- 不能根据目录存在、工具窗口名称或以前的截图推断当前工程与模式。
- 小程序模式/API 地址由打包固定，不通过保存的 Web/App 设置切换。
- 联网包从 `.env.wechat.local` 读取 AppID 和 HTTPS API 域名；实际值不写入仓库或日志。
- 合法域名需在微信后台配置 request、uploadFile、downloadFile，保留 `urlCheck=true`。

## 构建包装边界

- 专用入口为 `scripts/build-wechat.mjs`；底层 `build:mp` 供包装脚本调用，不作为常规导入工程。
- 先隔离编译并完整校验，再更新工具正在读取的工程；失败时保留旧可用包。
- 同步时保留工程目录、入口和本地 private config；不能改成先删除整份已导入工程。
- `compileHotReLoad=false`、`ignoreDevUnusedFiles=false` 与现有包装校验保持一致。
- 保留模式/API 地址、入口、包文件及 WXSS 校验；相机权限在实际调用时申请。
- 与 H5/App 顺序构建，不同时启动多份 Uni-app 编译。
- 不提交 dist、private config、真实 AppID 或服务凭据；不得通过关域名校验掩盖联网故障。

## 验证与交付

- 修改后运行 `npm run typecheck` 及相关前端测试；共享行为修改运行完整前端测试。
- 包装脚本变更核对 `tests/frontend/wechat-build.test.mjs` 的成功同步与失败保留行为。
- 常规编译验证用 preview；需要验证真实 API 时使用已配置的 live 包，并核对实际请求目标。
- 检查 WXSS、胶囊避让、安全区、原生键盘、相机、录音和权限取消/拒绝路径。
- 开发者工具编译、扫码真机、微信审核和正式发布分别报告；构建通过不代替其余验收。
