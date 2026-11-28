# 作物扩类第二轮：实际运行代码归档

这是2026-11-28已完成实验的逐字节代码快照；权重、图片、逐图预测和大日志仍在忽略的artifacts/data中。本次归档不重构、重训、重新选型或重跑最终集。`source-manifest.json`记录每份原运行文件的SHA256，A/B与C训练脚本的SHA与实际execution-recipe完全一致。`recorded-protocol.json`保存实际teacher/初始化权重、数据清单、split、seed、输入尺寸、优化器、选型、温度和门限协议与运行回执。

`.gitattributes` 对 `snapshot/` 关闭换行转换，保留实际运行文件的原始字节与SHA；其余项目源码沿用原换行规范。

## 实际三组

- A：现用14类DINOv2 ViT-B/14-reg4扩16类，224/batch8，1轮头热身后全骨干，最多12轮/早停4；实际12轮、best9。
- B：已有14类ConvNeXt-Tiny扩16类，320/batch12，同一DINO teacher，最多16轮/早停4；实际11轮、best7。它是完整方法对照，初始化、输入和学习率也有差异，不能将结果只归因于架构。
- C：A的验证结果引导的保留策略消融。除实验名称/记录字段外，唯一训练因素是旧类样本的KL：teacher14概率补两列0，约束student完整16类softmax；A/B只约束归一化旧14内部。新类样本不施加teacher蒸馏。其余seed42、数据、采样、0.5系数、T2、LR、warmup、最多12轮/早停4与A相同。实际7轮、best3。差异见`c-retention-ablation.diff`。它不是未看验证集的预注册确认实验。

按class→source→group→image等质量采样，每轮3416次有放回抽样，不叠加逆频率loss。训练仅train，验证仅val。原teacher fold旧14为2753/734/900；新增后为3416train/749val/915已观察开发test，另保留原779不参与选参。所有已看过的112根、183摘叶、310根等外源进入开发训练，其后fit不称新外测。

## 选型、校准、最终验收

先用749 val的完整16类Macro-F1确定A/B/C和epoch，锁定所有权重SHA及C胜者，再用同749 val按原calibrate.py的51温度网格和98%接受精度/至少30接受规则选置信度门限。三组最终前向各只跑一次旧779和新来源，保存raw logits/targets。旧frozen16只在全新801/82根/400未知类上作source-only描述基线，不作为第四候选、不重跑其779、不重校准。旧14的present-class Macro-F1不替代16类验收Macro-F1。

真正导出通过的是显式多cohort审计：原旧14的779回归 + 新类真实可见根82（54胡萝卜、28白浅萝卜，61作者组），完整16×16混淆矩阵及全部16类支持。actual5080 train/val/devtest角色没有改写。数值gate仍accuracy与full16 Macro-F1>=.90、每类>=20、逐类recall>=.6，另核原14正确数不少于734。仅导出新管理员预览副本，不修改active14；validated与field_verified保持false。

实际C旧779为738/779（整体比734多4），但soybean与grape各少1正确，不能称逐类零回退。根v2为80/82，接受55/82且55/55正确；791株体/叶部来源仅482/791（60.94%），745为作者GT框ROI，不是自动检测/完整手机图E2E。官方1024是真照片缩放版，原图SHA1仅来源元数据未验。400未知类为同背景4批次，误接受1/400不代表开放世界已验证。相对旧frozen16，新真根78→80/82，但801整体670→491/801，不能声称所有新来源泛化改善。河南田间、任意摘叶、品种、根菜病害均未验证；5种病害catalog没有扩为根菜病害模型。

## 在新工作区复核或复现

当前artifacts已包含冻结结果，训练器与最终报告器拒绝覆盖。不要在这里通过反复查看779或root-v2调参。复现应在干净checkout/工作区，用原许可数据和初始化模型恢复`recorded-protocol.json`列出的相对路径与SHA，并保持已有共享ml实现和锁定环境（本机torch2.7.1+cu126、torchvision0.22.1+cu126、timm1.0.31、RTX3060 Laptop 6GB/BF16）。GPU非确定性可能使重训权重字节变化，原结果的真实性由原始权重/数据/代码SHA与回执确认，不承诺重训字节相同。

运行`python scripts/crop_expansion_round2/stage_runtime.py --check-inputs`会将相同字节的运行脚本/输入协议放回它们原本依赖的artifacts/experiments/crop-expansion/round2目录，并检查所有外部输入；已有不同文件一律拒绝覆盖。然后按原train_queue.py顺序A/B，再train_padded_after_ab.py的C执行；完成后prepare_final.py锁选型并校准，final_queue.py统一最后报告。具体实际命令也保存在原queue-execution/padded-queue-execution/final-queue-execution回执。

`compose_preview_audit.py`是本次已验证缓存的离线导出事务，包含本次观测结果的明确limitations文字，默认不由stage脚本安排重放；不能当作更换数据/权重后的通用自动发布器。手动检查脚本以check_开头避免自动CI收集，它们需要对应原数据/源模型。benchmark_cpu.py使用Windows工作集计数，结果仅本机2线程、非云2vCPU或HTTP性能；顺序allocator复用的RSS不作独立架构内存峰值对照。
