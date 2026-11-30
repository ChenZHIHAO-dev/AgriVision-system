# Web 平台约定

本目录仅存平台规范。修改共享源码的 H5 行为时，由 `../../AGENTS.md` 显式路由读取；本文件不会自动作用到兄弟 `src`。

## 源码与构建

- 唯一业务源码为 `apps/client/src/`；浏览器差异使用 `H5` 条件分支。
- `npm run dev` 提供 `http://127.0.0.1:5173` 热更新，Vite 将 `/api` 代理至本机8000。
- `npm run build` 输出 `apps/client/dist/build/h5`，本地 `scripts/Start.ps1` 使用这份产物。
- `npm run build:pages` 输出 `apps/client/dist/pages`，用于 GitHub Pages 子路径的离线预览。
- Pages 包不代表云端 live 网页或 API 已发布；不手工编辑任一 `dist` 目录。
- H5 与其他 Uni-app 平台构建顺序执行，不并行覆盖工具链状态。

## 连接与交互

- `VITE_DATA_MODE`、`VITE_API_BASE_URL` 提供构建默认；保存的连接设置可能优先。
- 本机 `?mode=live` 明确选择本机同源 API；验证云端时按 README 设置实际地址。
- API 地址填写协议和域名，不额外追加 `/api`；核对 CORS 与真实请求目标。
- 浏览器专用 DOM、媒体流、焦点及存储处理保留 H5 条件编译。
- 相机与录音需 localhost 或 HTTPS 及用户权限；退出、取消、拒绝和延迟回调应释放资源。
- 桌面、窄屏、键盘操作和焦点恢复均需检查；交互与其他平台保持同一信息和状态。

## 验证与交付

- 修改后运行 `npm run typecheck` 及相关 `tests/frontend`；共享行为变更运行完整前端测试。
- 影响编译或资源路径时运行 `npm run build`，Pages 路径变更另验 `build:pages`。
- 页面验证区分 dev 热更新、本地 H5 产物和云端网页；记录实际模式、地址和验证入口。
- 构建完成后检查页面与网络状态，登录/联网失败不能作为识别结果展示。
- 本地构建、浏览器验收与生产发布分别报告；生产更新还需核对实际服务版本。
