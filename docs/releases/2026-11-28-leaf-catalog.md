# 萝卜资料与叶片识别改进验收

2026-11-28，云端网页/API源提交 `97e055dbde0fb4f83e07307b2fa37452b13af288` 已发布，前版为 `e95f98bdea63cf6d9645bfa82e50be94d559cf5c`。网页入口SHA256 `d218771a0c56f5ae00403f03b09c6d6fe4f44c840b41c81a90e784dedfa0c64b`，线上健康检查与公开资料接口通过。旧网页release保留，脚本具备API/source/env及网页原子切换回退。

## 本次可用修改

- 萝卜（含白萝卜）资料从4条补到14条：8病害、2症状参考、4虫害；在资料库及诊断范围页按叶部6、根部4、虫害4显示。
- 每条资料含真实来源、易混淆情况和拍照要点；旧症状ID保留，不升格为某个病原的照片确诊。
- 叶片、整株与果实均可提交物种识别；拍摄指引要求完整主体及每图一种作物。叶片识别的覆盖和效果仍有限，不凭叶片承诺白皮/红皮根品种。
- 页面分别展示资料收录和服务端实际ready/exact label模型范围，避免把14张知识卡当14个训练类别。

## 模型实际状态

生产公开接口知识总数50，物种模型仍为16类，版本 `crop-round2-dinov2-padded-retain-ft-internal-preview-20261128071519`。现用五种病害模型、物种与语音包所有文件SHA与发布前相同；管理员及其他环境配置内容保持。

本轮H叶片候选实际训练及唯一冻结最终评估完成，旧779准确率94.74%→93.71%、旧16类915图93.77%→93.11%，未通过替换标准。台湾番茄叶313图从65.18%→78.27%，但固定阈值接受准确率94.39%仍未达到95%；独立萝卜各叶域数量少且表现不足。**未注册或启用候选，不称萝卜叶片识别改进已完成。** 完整结果见 `docs/crop-leaf-recognition.md` 与 `scripts/crop_leaf_recognition/recorded/RESULTS.md`。

萝卜及胡萝卜的自动病害诊断仍为ready=false。新增知识不能补出缺失的病害模型；病害候选的既有失败证据见 `docs/root-crop-diagnosis-status.md`。

## 验证与产物

- 本地API371项、前端110项及类型检查通过；叶片来源/冻结/蒸馏/分域专项12项通过。云端新源码在独立runtime中核对14条资料及真实模型状态后再发布，未写生产病例。
- 生产真实Chrome只读检查1440/390深浅色：萝卜分组6/4/4、14条资料与0个病害模型标签区分、黑腐详情两新段均正确；无横向溢出，console/page错误为零。只发GET请求，未登录、上传或创建病例。记录 `output/playwright/leaf-production-verification.json` 及8张截图；自用浏览器与预览服务已关闭。
- H5 live `.cache/leaf-release-h5` 已发布；微信live `apps/client/dist/wechat/live` 已重新构建，主包1.910261 MiB；App `.cache/leaf-release-app` 为资源项目，非已签名安装包。微信上传发布、真机相机/麦克风与App原生安装不在本次构建结论内。
- 本地原始照片、冻结清单及权重保留在按作物/任务划分的数据目录，`data/INVENTORY.json`、`data/MODEL-MAP.md` 已重生。Git保留代码、来源规则及汇总证据，不包含训练照片或模型权重。
- 发布回执 `.cache/leaf-release/catalog-deploy-report.json`；包身份及文件SHA `.cache/leaf-release/plan.json`；三端构建检查 `.cache/leaf-client-build-report.json`。
- 三端构建时客户端新改动尚未提交，报告中的旧HEAD仅表示当时提交指针；其后无客户端源码变动，H5无内嵌Git stamp。与发布提交的输入对应记录为 `.cache/leaf-release/client-source-binding.json`。
