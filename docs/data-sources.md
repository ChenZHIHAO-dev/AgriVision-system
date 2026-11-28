# 数据来源、类别与预处理

更新于 2026-11-28。本文记录当前实际使用的数据、暂缓原因和来源依据；运行命令与实验结果统一放在[训练清单](recognition-training-checklist.md)。历史 5,566 张国内基线、11 类混合表不再作为当前工作集描述，旧结果可从 Git 历史及[小麦 V1 模型卡](model-card-wheat-v1.md)查阅。

## 当前工作集与目录

| 任务 | 唯一工作集 | 图片 / 分组 | 范围 |
| --- | --- | --- | --- |
| 小麦病害 | `data/wheat/prepared` | 6,455 / 1,290 | 7 种病害与健康参考，叶片和麦穗 |
| 玉米病害 | `data/maize/prepared` | 3,704 / 3,655 | 大斑、普通锈、灰斑、健康叶片 |
| 花生病害 | `data/peanut/prepared` | 1,600 / 1,291 | 叶斑病类、链格孢叶斑、锈病、健康叶片 |
| 作物种类 | `data/crop-identification/prepared` | 5,166 / 2,503 | 14 种作物、蔬菜和水果，独立于病害任务 |

每个作物的 `sources` 保存原始发布包、原图、来源与许可元数据；`review` 保存审核决定；`prepared` 保存唯一工作图和清单；`evaluation` 保存外部来源的评估清单。实验引用同一批照片，输出放 `artifacts/experiments/<任务>/<方法>/fold-N`，不复制出 dataset01/02。

小麦 `reference` 仍被筛选表引用，不能作为无用副本删除；`archive` 是已有历史结果，不参与当前训练。下一次改数据时先停止读取它的实验，更新同一筛选表，再明确替换同一 `prepared`。训练中的清单、图片和代码保持冻结。

统计分清四个量：原包文件数、精确去重图数、入选工作图数、独立观察/近重复组数。增强视图不算新增真实样本；近重复组数也不等于已确认独立植株数。

## 小麦：叶片与麦穗

当前入口 `data/wheat/review/leaf-spike-review.csv`，工作图 6,455 张：叶片 3,886、麦穗 2,547、两者同框 22。训练 4,621、验证 981、最终测试 853。当前八类并非小麦全部病害；根部、茎基部、虫体和泛标签候选没有强行塞进这八类。

| 来源 | 原包 / 当前入选 | 地区与使用记录 |
| --- | ---: | --- |
| [河南原阳 GDFC-YOLO](https://zenodo.org/records/15621359) | 4,156 / 3,922 | 河南原阳，CC BY 4.0。照片与 YOLO 标注对应；已发现的第三方水印组排除或暂缓 |
| [MSWDD2022](https://github.com/YcZhangSing/Dataset-of-DAE-Mask) | 2,236 / 1,536 | 陕西田间，公开研究原图。产品用途许可仍需作者确认；不能把公开下载当作任意用途授权 |
| [JIC](https://zenodo.org/records/7307816) | 999 / 997 | 英国，CC BY 4.0。Septoria 按[原始论文](https://doi.org/10.1111/ppa.13684)映射壳针孢叶枯病 |
| [Kaggle Wheat Plant Diseases v6](https://www.kaggle.com/datasets/kushagra3204/wheat-plant-diseases) | 14,154 / 0 | 11,143 张字节去重候选在 `data/wheat/review/photos`；存在水印、拼图、寄主和泛标签问题，当前工作集不纳入 |

河南、陕西、JIC 和部分 Kaggle 候选此前完成 8,341 张 OCR 检查，并对命中及高风险图抽查。OCR 会漏掉浅色、旋转水印，**没有逐张人工审核全部图片**；已知坏图 drop、存疑图 hold。其余工作图以原作者标签和已完成检查用于内部实验。

| 类别 / ID | 工作图 | 训练 | 验证 | 最终测试 |
| --- | ---: | ---: | ---: | ---: |
| 小麦条锈病 `wheat_stripe_rust` | 1,042 | 727 | 217 | 98 |
| 小麦叶锈病 `wheat_leaf_rust` | 746 | 539 | 127 | 80 |
| 小麦白粉病 `wheat_powdery_mildew` | 798 | 530 | 147 | 121 |
| 小麦赤霉病 `wheat_head_blight` | 1,605 | 1,159 | 232 | 214 |
| 小麦颖枯病 `wheat_glume_blotch` | 407 | 307 | 42 | 58 |
| 小麦黄矮病 `wheat_barley_yellow_dwarf` | 408 | 300 | 52 | 56 |
| 未发现已支持病害的明显特征 `healthy` | 1,101 | 815 | 112 | 174 |
| 小麦壳针孢叶枯病 `wheat_septoria_leaf_blotch` | 348 | 244 | 52 | 52 |

### 病名与未覆盖类别

- `Yellow/Stripe Rust` 对应条锈，`Brown/Leaf Rust` 对应叶锈，`Black/Stem Rust` 对应秆锈，三者不能混成一个标签。
- `Scab/Fusarium Head Blight` 对应赤霉，当前主要拍麦穗；`Glume Blotch` 保留原始颖枯标签。泛称 `Leaf Blight/Septoria/Smut` 必须回查原来源、病原和器官，不能仅按相似英文合并。
- 健康参考表示来源标注健康、未发现本模型覆盖病害的明显特征，不证明照片中不存在其他病害。
- 黄斑叶枯、秆锈、散黑穗仍缺通过质量核验的工作图；茎基腐、纹枯、根腐、麦蚜和麦蜘蛛保留资料条目，当前不输出对应预测。没有真实图片的类别不生成空标签或虚构 other 样本。

[黄斑原始田间研究](https://doi.org/10.1016/j.compag.2017.04.013)、[WFD](https://wfd.sysbio.ru/index.html)、[PlantSeg](https://zenodo.org/records/17719108)作为补图线索。WFD 需申请；PlantSeg 当前只取得许可元数据和部分索引，未将未到手原图计入训练。

## 玉米和花生

来源配置及未解决缺口在 `configs/datasets/maize-peanut.json`；逐图审核表在 `data/<crop>/review/source-audit.csv`。`hold` 是暂缓，`review` 是待筛，均不代表人工通过。

| 来源 | 已取得图像数 | 当前用途与限制 |
| --- | ---: | --- |
| [PlantVillage 彩色玉米图](https://github.com/spMohanty/PlantVillage-Dataset) | 3,852 | 美国受控背景，CC BY-SA 3.0。148 张跨标签近重复冲突暂缓，3,704 张用于四类内部实验；不重复下载灰度/去背景副本 |
| [花生 x6x5jkk873 v2](https://data.mendeley.com/datasets/x6x5jkk873/2) | 1,720 | 印度西孟加拉，CC BY 4.0。1,620 张四类候选去重至 1,600；Rosette 100 张暂缓 |
| [花生 22p2vcbxfk v3](https://data.mendeley.com/datasets/22p2vcbxfk/3) | 10,361 处理图；另补 3,058 原图 | 印度 Karnataka，CC BY 4.0。原处理包缺增强母图关系、健康/缺素有精确重复，继续 hold；同 DOI 的 AgML 原图镜像已核验，单独做外域开发检查，不加入当前工作集 |
| [玉米 w56xxnykcc v1](https://data.mendeley.com/datasets/w56xxnykcc/1) | 1,079 | 厄瓜多尔，CC BY 4.0。小斑 220、健康 232 可映射，其余 627 有标签问题；目录普通锈与表中南方锈冲突不猜测重标 |
| [玉米 49dd6srhm6 v1](https://data.mendeley.com/datasets/49dd6srhm6/1) | 3,214 | 地区未知，CC BY 4.0。只有 Corn 目录及生成描述，无可靠病害标签，hold |
| [玉米虫损 xwnvpkpkxk v2](https://data.mendeley.com/datasets/xwnvpkpkxk/2) | 1,249 | CC BY 4.0，地点未知，作者单位不能当采集地。V4/V6/V8 与虫损等级不是病类；135 个重复条目、24 组跨等级同图冲突，hold |
| [Pretoria 玉米田间](https://doi.org/10.25403/UPresearchdata.20237613.v1) | 2,355 | 南非，CC BY 4.0。已完整下载、官方 MD5/CRC/解码通过，现用于外部来源开发诊断 |
| [Cornell 手持 NLB](https://osf.io/p67rz/) | 1,787 | 美国纽约 Musgrave 农场，CC0。只下载手持原包与专家标注；完整校验通过，未下载无人机/高杆图，未加入当前工作集 |
| [PLANTHEAD 花生](https://zenodo.org/records/17053222) | 630 | 肯尼亚，CC BY 4.0。6 类共抽查 48 张，均类发现 PDPs 水印，整来源 hold，不用于训练/正式外测，不做去水印 |

原有五个来源的 20,226 张（不含本轮补取原图）均完成解码检查，168 张抽样未见明显水印/拼图，仍非全量人工确认。新增虫损来源 24 张抽样未见明显水印，但标签任务不同且分辨率与类别混杂，暂不纳入病害训练。

### 玉米工作集

| 类别 / ID | 工作图 | 训练 | 验证 | 最终测试 |
| --- | ---: | ---: | ---: | ---: |
| 玉米大斑病 `maize_northern_blight` | 973 | 682 | 146 | 145 |
| 玉米普通锈病 `maize_common_rust` | 1,082 | 757 | 161 | 164 |
| 未发现已支持病害的明显特征 `healthy` | 1,149 | 797 | 172 | 180 |
| 玉米灰斑病 `maize_gray_leaf_spot` | 500 | 351 | 74 | 75 |

PlantVillage 原论文记录同叶多视角，但公开 `leaf-map.json` 未包含玉米条目。本轮只能按可检出的近重复分组，不能声称跨植株验证。厄瓜多尔的小斑/健康与 PlantVillage 病类不完整对应，也没有为凑第五类直接拼入不同背景来源。[原作者论文](https://arxiv.org/abs/1511.08060)

Pretoria 保留完整多标签：891 张多标签图（含 17 条无症状与其他标签冲突）不压成单标签。精确查重发现 27 个重复条目、10 个标签冲突组；排除冲突后，当前四类可用外测清单 **1,090 张**：灰斑 618、无叶部症状 225、大斑 140、普通锈 107。入口 `data/maize/evaluation/pretoria-field-single-supported.csv`，图像路径相对仓库根，评估 data-root 用 `.`。该子集只代表来源中干净单标签部分，不代表整个复杂田间集。

70 张分层抽样未见明显数字水印或拼图，有手套、背景板、采样笔迹；没有全量人工审核。308 个文件名带 Cedara 地点提示，其余站点未知，没有真实同株/同叶 ID。该来源已用于外域误差分析及田间开发对照，现按外部来源开发集管理；不再作为未触碰的最终验收集。原包及固定清单保留，最终验收另留独立来源或采集批次。

### Cornell 手持玉米原图与 Purdue 待确认来源

[Wiesner-Hanks 等的原始论文](https://link.springer.com/article/10.1186/s13104-018-3548-6)及 [OSF 原库](https://osf.io/p67rz/)对应美国纽约 Aurora 的 Musgrave Research Farm，2015 年手持拍摄；试验有人工接种条件，不能视为全国自然田间随机采样。本轮仅取得 `images_handheld.tar.gz` 与 `annotations_handheld.csv`，不混入高杆/无人机图，保存于 `data/maize/sources/cornell-nlb-handheld-osf-p67rz`。

原包 **10,200,974,706 字节**，发布方 MD5 `67262d2eb434798b777d919a273f3787` 通过；SHA-256 为 `9bf7a09592a9f26a10486594256d3b30bafc51e75320d6fb7e9b1574df14808e`。流式核对得到 **1,787 张、1,787 个独立文件哈希**，全部对应专家标注、无图像头部错误；只保留原包一份，未再复制解压图库。与当前玉米 3,704 张工作集的原始文件 SHA-256 交集为 0，尚未据此保证所有衍生图互不重复。

当前专家 CSV 有 **7,699 行**，原文报告 7,669 行，保留 30 行差异。1,019 张图含非零 NLB 病斑线；另 768 张坐标全零，表示未标出可见 NLB 病斑，**不等同于健康，也不排除其他病害**。6,931 条非零线段不直接等于病斑数，弯曲病斑可能用多段描述。图片尺寸为 6000×4000（1,618 张）、5184×3456（165 张）、3456×5184（4 张）。EXIF 方向为 1（1,591 张）、缺失（169 张）、8（12 张）、3（5 张）、6（10 张），共 **27 张非默认方向**；后续评估须明确方向处理，当前未改原图或训练核心。

逐图文件哈希、标注数量、尺寸、方向和核验边界保存在同目录 `source.json`。本轮没有运行模型、依据预测择样、指定正式测试角色或完成全库人工画面审核。数据采用 CC0；论文正文采用 CC BY 4.0，两者区分记录。

[Purdue CD&S 论文](https://arxiv.org/abs/2110.12084)与 [OSF 清单](https://osf.io/s6ru5/)本轮仅核验元数据。公开 `Dataset_Original` 实际列出 1,571 张（GLS 523、NLB 497、NLS 551），与论文 1,597 张存在差异；未用换背景增强图补足。公开节点没有明确数据许可，本轮未下载其图片。清单、哈希与许可缺口在 `data/maize/sources/purdue-cds-osf-s6ru5/source.json`，不把论文许可直接移用到数据。

### 花生工作集

| 类别 / ID | 工作图 | 训练 | 验证 | 最终测试 |
| --- | ---: | ---: | ---: | ---: |
| 花生叶斑病类 `peanut_leaf_spot` | 432 | 306 | 61 | 65 |
| 花生锈病 `peanut_rust` | 120 | 85 | 16 | 19 |
| 未发现已支持病害的明显特征 `healthy` | 600 | 422 | 90 | 88 |
| 花生链格孢叶斑病（Alternaria leaf spot） `peanut_alternaria_leaf_spot` | 448 | 310 | 70 | 68 |

早期/晚期叶斑在印度原始标签中合并，保持 `peanut_leaf_spot`；不能反向凭文件名拆病种。锈病 120 张明显偏少，损失加权可改善训练关注度，但不能补足田间变化。

### 花生原图外域检查：同 DOI 的 AgML 镜像

原作者 Aishwarya Manvikar（Aishwarya M. P.）与 A. Padmanabha Reddy 的[数据论文](https://doi.org/10.1016/j.dib.2023.109185)说明：田间采集 3,059 张 1200×800 原图，裁取兴趣区域并增强为 10,361 张 256×256 处理图。此前下载的 `Groundnut_Leaf_dataset.zip` 只有处理图，没有遗漏未解压的 `Raw_Data` 目录。本轮从 [Project-AgML 官方镜像](https://huggingface.co/datasets/Project-AgML/groundnut_leaf_disease_classification_2)补取 **3,058 张、5 类原图**；该数量和类别分布与[后续原研究](https://arccjournals.com/journal/legume-research-an-international-journal/LRF-814)一致，保留与原论文相差 1 张的事实，不补造图片。

图像仍位于同来源的 `data/peanut/sources/mendeley-22p2vcbxfk-v3/raw-agml/images`。镜像 revision 为 `bc2dda7f693d784900d73bba4a1bf8c4cad868fd`，两份 parquet 的发布方 SHA-256 均通过；逐图 JPEG 字节原样解出，全部 1200×800，EXIF 方向字段均缺失，无解码错误。全部原文件名、作者标签、字节/像素哈希保存在 `images.csv`，来源与许可在 `source.json`；复核提取后哈希后删除本轮 parquet 副本，只保留一套 JPEG。原 10,361 张处理包仍隔离，不与原图叠加训练。

| 作者类别 | 原图 | 本轮外域清单 | 映射 |
| --- | ---: | ---: | --- |
| early_leaf_spot | 885 | 877 | `peanut_leaf_spot` |
| late leaf spot | 689 | 689 | `peanut_leaf_spot` |
| rust | 226 | 225 | `peanut_rust` |
| healthy leaf | 929 | 921 | `healthy` |
| nutrition deficiency | 329 | 0 | 模型不支持，单独保留，不当作健康或具体病原 |

固定入口 `data/peanut/evaluation/agml-leaf-supported.csv`，图像路径相对 **`data/peanut`**，共 **2,712 张**：叶斑病类 1,566、健康参考 921、锈病 225。清单 SHA-256 为 `180548b96faf0334e8f58c535800872b2c33637f9a966e4e475d84e79942bba3`。没有链格孢叶斑真实样本，评估必须声明类别子集，并保留模型全部四类输出。

模型推理前已确定筛选规则：营养缺乏 329 张不纳入；`IMG_8863.JPG`（行 1134）主要展示根/植株基部，标为 hold；人工对照确认的同叶/同场景连拍按文件 SHA-256 字典序每组保留一张，去除组内多余 16 张。`review.csv` 保存决定，`review-group-links.csv` 保存 18 条视觉确认边，其中包括哈希未连通的 2251↔2354；12 个视觉推断组各留一张，另外 **2,700 张采集身份未知**，不能称为独立植株。原图和原作者标签均保留，当前 `prepared` 及其训练/验证/测试不变。

每类均匀抽查 12 张，共 60 张，未见明显机构/文字叠加水印；另查看了全部 17 对源内哈希候选。这不是全库逐图病名审核。部分 rust 图同时呈现斑块等现象，仍保留作者标签，不依据缩略图重诊断。与当前 1,600 张花生工作集原图的字节、解码像素完全重复及本轮 dHash64 汉明距离≤6 跨来源候选均为 0；这些检查不能排除所有裁剪、旋转等衍生重复。地点为印度 Karnataka 两处农田，资料只支持外域开发诊断，不代表国内田间验收。

本轮外域报告已只读核对全部 2,712 行：图片路径、原作者标签、early/late 合并映射、模型标签顺序、预测分数的最大值与混淆矩阵一致，清单、权重、metadata 哈希与报告记录一致，未发现路径或类别索引错配。按作者细标签，晚期叶斑正确 **118/689**（552 张预测为锈病），早期叶斑正确 **394/877**（321 张预测为健康），锈病正确 **141/225**，健康参考正确 **640/921**。完整指标统一见[训练清单](recognition-training-checklist.md)第 10.7 节。

对每个作者类别的 3 张最高置信错误图做画面复核后，发现参考标签本身也有边界：例如 healthy 行 340 的同框其他叶片可见斑点，部分 rust 图同时有明显斑块；早期叶斑样例有轻微或不清楚的表现。另一些晚斑图暗色斑点清晰，模型仍以很高分数预测锈病。**指标衡量与作者标签的一致性，作者标签未经本项目逐图确诊，不能视为人工确诊金标准，也不能把所有差异单独归因模型。** 这些错例只用于分析，没有修改原图、标签、清单或阈值。来源/取景变化、轻症与混合症状边界、冻结通用特征的适应程度都是待区分因素；当前温度 0.6 会使分数更尖锐，但不会改变最大分数对应类别。审计及拼图留在 `.cache/vision-review/peanut-agml-evaluation-audit.json` 和 `peanut-agml-high-confidence-errors.jpg`。

国内花生线索包括[华南农业大学研究](https://www.mdpi.com/2076-3417/11/4/1950)和[河南采集研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC10248705/)，未找到公开完整原图库，不把论文插图或报告数量算作已下载数据。国内名称参考[玉米病名资料](https://www.chinaagrisci.com/CN/10.3864/j.issn.0578-1752.2020.02.006)和[花生叶斑资料](https://www.agri.cn/sc/zxjc/zwbch/202311/t20231129_8129154.htm)，采集地点仍如实标印度等原信息。

### 补源优先级：数量不足与拍摄场景差异分开处理

现有数据并非全部太少：玉米 3,704 张工作图主要来自 PlantVillage 的受控背景，换到南非田间后表现明显下降；花生既有 1,600 张工作图，也已有另一个来源的 3,058 张原图。当前完整微调开发折模型在 Pretoria 的 1,090 张上准确率为 **53.30%**，在花生 AgML 支持类别的 2,712 张上为 **54.31%**，仍未达到田间使用要求。具体模型、类别覆盖和指标见[训练清单](recognition-training-checklist.md)，不能与不同模型的内部测试分数直接相减解释因果。

需要同时解决两件事：花生锈病仅 120 张工作图，确实缺真实样本；另外，各来源的背景、光照、拍摄距离、病情阶段和标签边界不同，单纯复制增强已有照片不能补齐这些变化。优先补**不同田块、不同植株、不同拍摄批次的同一病类**，同时补该场景下的健康参考。作者标签有轻症、混合症状和病名泛化等边界，分来源错例复核与数据补充一起做，不能把全部误差都归因模型或总数量。

### 新核验的国内原图线索（2026-11-27）

下表是**新增候选，尚未入库**；与上面的已取得来源分开计数。本轮核验原始论文、发布库或 DOI 元数据，没有逐张检查新库图片；“公开许可”不代表“已确认无水印”。申请型来源尚未联系作者，论文开放许可也不自动等于整套未发布照片获准使用。

| 来源与地区 | 原图/类别口径 | 许可与取得状态 | 后续动作 |
| --- | --- | --- | --- |
| [IDADP 玉米图像描述库](https://doi.org/10.57760/sciencedb.21290)，中国，2018—2025 年采集/整理 | 发布说明为 600 张、约 40 MB，JPG 与 JSON 描述；大斑、小斑、普通锈、南方锈、穗腐、健康 6 类 | DOI 注册元数据为 CC BY 4.0；已核验元数据，本轮未取得原图包 | 优先核实文件下载入口并抽查机构水印、照片来源及病名；不是看到机构名称就断言此库有水印，也不能默认它与其他 IDADP 包互不重复 |
| [YOLO-PLNet 花生](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1707501/full)，河南郑州 20 余田块，2024 年 6—9 月 | 2,132 张筛选后原图；早/晚叶斑、早/晚锈、缺素、健康 6 标签。7,363 是增强后的数量 | 未找到完整原图公开下载与独立数据许可；原文允许向通讯作者进一步询问 | 优先申请原图、检测标注、田块/日期/植株分组及训练使用许可；保留原细标签，不能只拿增强包随机分折 |
| [YOLO-SDA 花生](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2026.1780712/full)，辽宁沈阳农大试验基地 | 自采 472 张，另有 1,000 张网络收集图；合计 1,472 张分 6 标签，再增强至 7,360 | 未找到完整原图公开下载与独立数据许可；原文指向通讯作者 | 优先申请自采 472 张及原分组。网络图需逐图来源/许可，不能将 1,472 或 7,360 都称为国内自采原图 |
| [SCFM-DETR 玉米](https://link.springer.com/article/10.1186/s13007-026-01507-8)，安徽合肥农大园区 | 按原文表 1 合计：自采 2,759 张 + IDADP 350 张 = 3,109；增强后 9,327。8 标签含叶枯/灰斑/普通锈/霜霉/穗腐/小斑/褐斑/健康 | 数据声明为向通讯作者合理申请；未确认完整图库许可 | 申请自采原图与部位/病名定义；350 张 IDADP 与前一库需查重，不能计作另一独立来源；不把泛称 leaf blight 直接重标成大斑 |

[IDADP 数据论文](https://doi.org/10.11922/11-6035.csd.2025.0021.zh)与 [DOI 许可元数据](https://api.datacite.org/dois/10.57760/sciencedb.21290)分别用于核对内容和授权。[东北农大 DSTANet](https://www.mdpi.com/1424-8220/25/16/4954)也是国内补源线索，但其 9,000 张混合哈尔滨农场、PlantVillage 和 PlantDoc，尚不清楚国内自采分量及完整图库许可；先索取来源索引，不把 9,000 全部算作新增国内原图。

### 其他公开田间候选与重复资源判断

| 来源 | 数量、地区、许可 | 获取状态与适用范围 |
| --- | --- | --- |
| [TOM2024](https://data.mendeley.com/datasets/3d4yg89rtr/1) · [原始数据论文](https://ppedmas.org/resources/TOM2024.pdf) | 布基纳法索，CC BY 4.0；三个作物合计 25,844 原图。玉米 Category A 为 4,734 张裁剪标注图、10 标签，含健康、条纹、锈、叶斑、虫体/虫损等 | 新来源候选；本轮 Mendeley 根目录文件 API 返回空列表，未验证完整下载链。优先原图 Category C，避免增强 Category B；A 与 C 保留母图关系、不叠加计独立照片。Rust/Helminthosporiosis 等泛标签必须先核对，不能直接填进现有四病类 |
| [Tanzania Maize Imagery](https://data.mendeley.com/datasets/fkw49mz3xs/1) · [原始论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10998077/) | 坦桑尼亚，CC BY 4.0；论文报告 9,356 张，健康、MLN、MSV 三类 | 官方文件清单确认 3 个 ZIP，共约 7.49 GB；本轮未下载。病类不对应当前大斑/普通锈/灰斑，放后续扩展，不为凑数量现在混入 |

已有 Cornell 手持玉米 1,787 张应先完成画面与标注适用性审核，直接复用现有原包，优先研究其 NLB 真实病斑；它不是本轮新找到或需要再下载的 10 GB 图库。花生 AgML 的 3,058 原图也只是既有 DOI 的原图版本，不是第三个独立采集来源。

以下大包暂不提高“新增原图”计数：[PD40 作者仓库](https://github.com/wfcyliyuheng-dev/PD40-Dataset)虽列 80,369 图/40 类，但尚未明确逐图来源、原图与增强母图关系及数据许可；[15 Crop/45 Disease 汇编](https://data.mendeley.com/datasets/8fr7grr73p/1)明确合并多库，需先做来源与重复审计；[Zenodo 17170314](https://zenodo.org/records/17170314)本轮官方文件清单仅有清单表和 PDF，没有原始照片包。不能因标题写 dataset 就算已经拿到新训练图。

实际补图顺序：先审核本地 Cornell 和花生原图的缺口，再核验小体量国内 IDADP；国内花生优先保留郑州/沈阳申请线索。每个新来源取得后只进 `data/<crop>/sources/<source-id>`，先核对授权、器官、病名、水印/拼图，再在同一 `review` 表记录决定。确认母图、采集组与跨来源近重复后划分开发/最终测试，最后才在训练读取时增强；不按某模型错例删掉困难样本，也不新建编号工作图副本。

## 作物种类候选

GBIF 与 iNaturalist 原图及许可已完成本轮采集，另补花生、水稻、大豆、黄瓜的栽培观察。统一筛选表 `data/crop-identification/review/species-review.csv`，5,184 张候选进入预处理，精确去重后 **5,166 张、14 类、2,503 组**，最终测试 779 张不参加开发折选型。

| 类别 / ID | 工作图 | 训练 | 验证 | 最终测试 |
| --- | ---: | ---: | ---: | ---: |
| 小麦 `wheat` | 394 | 272 | 58 | 64 |
| 玉米 `maize` | 277 | 191 | 41 | 45 |
| 花生 `peanut` | 305 | 215 | 40 | 50 |
| 水稻 `rice` | 406 | 281 | 64 | 61 |
| 大豆 `soybean` | 456 | 319 | 72 | 65 |
| 红薯 `sweet_potato` | 274 | 194 | 38 | 42 |
| 甘蓝型油菜 `rapeseed` | 399 | 284 | 62 | 53 |
| 芝麻 `sesame` | 399 | 270 | 66 | 63 |
| 番茄 `tomato` | 401 | 274 | 75 | 52 |
| 黄瓜 `cucumber` | 409 | 287 | 65 | 57 |
| 西瓜 `watermelon` | 400 | 277 | 57 | 66 |
| 辣椒 `pepper` | 400 | 285 | 53 | 62 |
| 葡萄 `grape` | 398 | 286 | 48 | 64 |
| 桃 `peach` | 248 | 177 | 36 | 35 |

保留逐图物种学名、作者、许可、观察链接、国家、quality_grade、captive。只收本轮允许的 CC0/CC BY/CC BY-SA 图像许可；观察记录许可与照片许可分开。栽培补充含 casual/needs_id，标签按来源用于内部实验，不冒称专家逐张鉴定或国内田间数据。发现野大豆、非目标番薯属和斯佩耳特小麦记录时排除，不并入栽培大豆/红薯/普通小麦。

同一 iNaturalist 照片不同尺寸 URL 归一为照片 ID，同观察归同组；再做像素/近重复检查。本轮 84 张分层联系表及先前 48 次抽样检查（可能重叠）发现的水印、主体遮挡、混杂及极远景共 9 张人工 drop，另 73 张物种范围排除；不是全库人工审核。原图保留，决定写入筛选表，不靠模型预测替换真值。

当前数据有整株、叶、花、果实混合取景，后续错误分析按器官、来源和地区记录。照片只露出无法区分的局部时，应返回候选并让用户确认；没有病害模型的作物仍可显示作物候选，不强行路由到小麦。

### 常见作物、水果的补图入口

当前 14 类已经包含西瓜、葡萄、桃。下一步扩展苹果、香蕉、柑橘等，应补“是什么作物/水果”的证据；水果好坏标签、杂草分割标签不能直接当作病害确诊标签。下列也是新增候选，未写入现有 5,166 张工作集。

| 来源 | 数量、地区与许可 | 获取状态与能补的内容 |
| --- | --- | --- |
| [作者 Peanut-dataset](https://github.com/ptdkhoa/Peanut-dataset) | 越南岘港附近，400 张 720×960 RGB，CC BY-SA 4.0；花生/杂草/背景分割 | GitHub 明确提供 images/labels，可按文件取得。适合补真实田间花生主体识别，不提供病害标签；同图裁剪仍归母图同组，待抽查水印与主体清晰度 |
| [FruitNet v2](https://data.mendeley.com/datasets/b6fftwbr2v/2) | 印度，14,700+ 处理图，苹果、香蕉、番石榴、青柠、橙、石榴 6 种；CC BY 4.0 | 官方文件清单确认 ZIP 约 3.25 GB，另有近似大小 RAR；只选一套再审计，不能双算。已发布的是处理图，不声称全分辨率原图；主要补采后水果外观，不能代表在田整株；好/坏/混合质量不转换成具体病名 |
| [MinneApple 官方实验室](https://rsn.umn.edu/MinneApple) · [数据 DOI](https://doi.org/10.13020/8ecp-3r13) | 美国果园，1,000 张场景图、4 万余目标实例；数据 CC BY-NC-SA 3.0 US | 官方大学仓库提供下载入口；补树上苹果、遮挡与多果场景，仅一个水果种类。按视频/采集序列分组，实例数不是独立照片数；作者代码 MIT 与数据许可分开记录 |

已有 GBIF/iNaturalist 继续按物种学名、观察 ID、**照片自身许可**与地点补充，优先国内栽培观察和可辨识器官。先统计每类整株/叶/花/果实及来源缺口再定采集量，避免某水果全是货架近照、另一作物全是田间远景。仅有背景、混杂主体或无法区分的局部留待审核，不通过增强制造确定类别。新增可下载候选尚未完成图像审核；本轮只核验入口与元数据，没有自动联系作者或下载重复巨包。

## 黄瓜叶片数据（2026-11-27 已准备）

固定路径为 `data/cucumber/sources`（原包/原图）、`data/cucumber/review`（审计/筛选表）、`data/cucumber/prepared`（唯一工作集）。已下载并完整解码 **5,043 张**，未发现坏文件；不下载作者另发的 6,400 张增强包。原图仍留在来源目录，图谱 PPT 仅作病名/器官参考，不视作图片训练授权。

| 来源与原始许可 | 实际取得 | 本轮处理 |
| --- | --- | --- |
| [Cucumber Disease Recognition Dataset v1](https://data.mendeley.com/datasets/y6d3z6f8z9/1)，CC BY 4.0；[原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10338290/) | 孟加拉国 Jashore 田间，`Original Image.zip` 563,738,444 字节通过官方 SHA-256；解压 **1,289 张**，论文写 1,280，差额来自 Pythium Fruit Rot 文件夹实际 169 张，其余 7 类各 160 | 选炭疽、细菌性萎蔫、霜霉、蔓枯和健康参考 800 张；果实腐烂/健康果实 489 张不纳入叶片模型。叶片精确重复 1 张、抽查明显黄化的健康参考 1 张排除，工作集留 798 |
| [kaushigihanml/Cucumber Leaf Disease Dataset](https://www.kaggle.com/datasets/kaushigihanml/cucumber-leaf-disease-dataset)，发布页元数据 Apache 2.0 | **3,754 张**：霜霉 1,307、白粉 1,201、健康 1,246；完整 ZIP 506,212,978 字节，保存本地 SHA-256 与逐成员 CRC；采集地区、真实植株 ID 和增强历史未公布 | 原作者 train/test 合并后重新按组划分；`IMG_1234/IMG_E1234` 保守同组，表示疑似同帧编辑关系而非植株身份。去除 1 张精确重复及 391 张近重复标签冲突候选，工作集留 3,362；大量白底摘叶/萎蔫叶，不能当成国内田间实拍 |

分层目视抽查 **64 张**（官方叶片 5 类各 8、Kaggle 3 类各 8），样本未见明显数字水印/拼图，**不等于全量人工审核或重新鉴定病原**。已排除的 `Fresh Leaf (160).jpg` 可在筛选表查到原因。共有 11 张精确像素重复（其中 9 张属于本轮已排除的果实），并有 36 个近重复跨标签冲突组、391 张叶片暂缓；近重复由既有 dHash 规则提出，不据此宣布所有照片必然同株或标注错误，后续可人工复核。不会根据模型测试成绩删除难图。

`prepared/manifest.csv` 最终 **4,160 张、3,285 组**，训练 2,908 / 验证 633 / 测试 619；分组与文件哈希在三个集合间均无交叉。组来自保守文件编号关系与近重复合并，不能当作 3,285 株独立植物。`sources.csv` 保留来源路径、许可、原标签、地区与审核依据；只有来源标签接纳和上述抽查，未声称逐图人工诊断。

| 规范 ID / 展示名 | 图数 | train / val / test |
| --- | ---: | --- |
| `cucumber_downy_mildew` / 黄瓜霜霉病 | 1,381 | 962 / 213 / 206 |
| `cucumber_powdery_mildew` / 黄瓜白粉病 | 1,068 | 746 / 164 / 158 |
| `cucumber_anthracnose` / 黄瓜炭疽病 | 160 | 112 / 24 / 24 |
| `cucumber_gummy_stem_blight` / 黄瓜蔓枯病 | 160 | 112 / 24 / 24 |
| `cucumber_bacterial_wilt` / 黄瓜细菌性萎蔫病（来源标签） | 159 | 110 / 24 / 25 |
| `healthy` / 健康参考 | 1,232 | 866 / 184 / 182 |

细菌性萎蔫 **不映射成枯萎病或细菌性角斑病**；蔓枯样本为作者归入该类的叶部表现，未把器官改成根。小类只有一个来源、每类约 160 张，白粉目前只有背景单一的 Kaggle 来源；这是类别/来源覆盖限制，简单在线增强不能补出新病种或独立地区。当前随机组划分用于内部基线，不能据此承诺全国田间准确率；后续优先补国内在田叶片、角斑/靶斑及混合症状，做独立来源诊断。

| 仍未进入训练的可靠线索或排除项 | 核验结果与后续动作 |
| --- | --- |
| [孟加拉 Plant Leaf Freshness v3](https://data.mendeley.com/datasets/n67gctmjyj/3)，CC BY 4.0 | 官方称黄瓜 1,626 张，目录有 Anthracnose lesions / Downy mildew / Fresh leaf；本次官方文件 API 多次返回 502，只有元数据，**未取得的数量不计入工作集**。可恢复官方接口后下载黄瓜原图子目录，先排查与现有来源重叠，再作为另一来源 |
| [山东寿光黄瓜论文](https://link.springer.com/article/10.1186/s12870-025-06841-y)链接的 [tg3z7xxkdb v1](https://data.mendeley.com/datasets/tg3z7xxkdb/1)，CC BY 4.0 | 论文称 4,740 张、只公开部分；实际 `original.rar` 已读取目录为 Alternaria_Boltch / Brown_Spot / Grey_spot 等，与论文黄瓜类别不符。已停止续传、保留 hold 说明，不能把论文数量或地点套到此包；需要作者明确文件与寄主对应后再处理 |
| [ECA-SegFormer 国内研究](https://www.mdpi.com/2077-0472/13/8/1513) | 山西太谷 1,558 张，含霜霉/白粉/靶斑/角斑；尚未确认可直接下载的完整授权原包，作为申请线索，不虚报已下载 |
| [LS-ASPP 国内研究](https://link.springer.com/article/10.1186/s12859-024-05890-8) | 新疆实验数据 200 张：白粉 48、角斑 88、霜霉 64；作者明示原始图像不公开，处理数据可按合理请求申请。暂不计入训练，不自动联系作者 |
| [kareem3egm 黄瓜库](https://www.kaggle.com/datasets/kareem3egm/cucumber-plant-diseases-dataset) | 元数据许可 Unknown、仅 healthy/sick；未下载，不把“有病”猜成具体病类 |

执行入口只有 `ml/agrivision_ml/preprocessing/cucumber_sources.py`，中文注释说明来源适配、HTTP 分段续传、手工决定和分组边界；图像解码/EXIF、RGB、1024 长边工作图、去重与划分复用现有模块。`configs/datasets/cucumber.json` 管来源与原标签映射，`configs/labels/cucumber.json` 管输出 ID/中文名。以下均在 `F:\college\AgriVision` PowerShell 执行：

```powershell
# 下载指定发布包；同一路径续传，官方包校验 SHA-256，不下载增强包。
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.cucumber_sources --download
# 完整审计，并生成可编辑筛选表；此开关只接纳作者标签作内部实验。
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.cucumber_sources --audit --check --accept-source-labels
# 查看目前筛选结果，保留人工 drop，不生成新工作图。
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.cucumber_sources --check
# 首次生成固定工作集。本轮已完成，不必重复运行，也不要另建 01/02 副本。
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.cucumber_sources --output data/cucumber/prepared
```

这一步没有训练、没有离线增强副本。新增适配及复用边界的 9 项测试通过，包括人工排除不被覆盖、未映射果实不误纳入、同帧编辑组、断点续传长度/分段边界校验。后续训练读取固定 manifest，在内存中在线增强；原 test 保持独立，来源隔离评估与内部随机组评估分开报告。

## 人工筛选与标签对应

图片文件名是稳定哈希或源照片 ID，**不是类别编码**。标签来自 CSV 同行的 `label`，图片由 `path` 关联，`source`、`raw_labels`、`note` 和来源表用于追溯。小麦筛选 path 相对 `data/wheat/review`；最终训练 manifest 的 path 相对各自 `prepared/images`。外测清单使用自己的 data-root 约定，不混用。

Excel 编辑保存 CSV UTF-8。`decision=keep` 表示入选、`drop` 表示排除、空值待筛，备注写原因。来源未授权、病名冲突、数字水印/拼图、非目标寄主、严重遮挡留待处理。接受来源标签的开关只用于内部基线，不能覆盖已有人工 drop、hold 或物种冲突。

## 预处理、增强与评估分开

1. **离线预处理**：Pillow 解码、EXIF 方向校正、RGB、长边最多 1024（不放大小图）、JPEG 质量 92；保存工作图。去重/合并已知采集关系后按组划分，记录逐图分辨率和来源。原比例不同是正常的，不在这里强拉方形。
2. **训练时在线增强**：`augmentation.py` 每次读取在内存中处理；不保存一份份增强图片。当前 CV 使用 light：水平翻转、±10° 旋转，亮度/对比度 ±12%、饱和度 ±10%。field 是另一个实验配置，增加 ±3% 平移、0.95–1.05 缩放；15% 概率选一种退化：3×3 模糊 σ=0.1–0.7、JPEG 75–95 或高斯噪声 σ=3/255。不是这三种全部叠加。
3. **模型输入**：当前方案等比缩放补边（letterbox）到 Swin-T 224×224 或 ConvNeXt-Tiny 320×320，再按 ImageNet 均值/方差归一化；验证和推理使用相同确定性规则，没有训练随机扰动。尺寸/缩放规则随 metadata 一起部署，老模型可能保留历史 stretch 规则。
4. **类别平衡**：当前 CV 用类别损失权重，默认为 `N/(K×n_class)`；幂次可调，不同时默认叠加过采样。平方根采样是另一种可对照方法：每类抽取总量约与 `sqrt(n_class)` 成正比，降低多数类优势，同时比强行等量重复少数图更温和。它目前不是默认执行方式。
5. **评估**：开发数据分五折，内层验证用于早停、超参数与校准，外层用于方案比较；原最终测试排除在开发折之外。同原图/观察/确认近重复组不跨折。五折主要评估稳定性，不会凭空提高某个单模型的能力，也不默认部署五模型集成。

这些增强参数是轻量、保留病斑特征的实验起点，不是论文证明对本数据最优的常数。比较方案看同一划分的 Macro-F1、逐类召回、错例、置信度和外部来源；增强不增加真实病种/地区覆盖。不同模型容量和数据偏差需要实测区分。[类别平衡损失](https://arxiv.org/abs/1901.05555) · [解耦表示与分类器](https://arxiv.org/abs/1910.09217) · [跨分布评估 WILDS](https://proceedings.mlr.press/v139/koh21a.html)

## 全国采样范围


参考作科所的四主区、十亚区区划，下面逐区列举采样重点。产区边界和植保会商分区的口径有差别，统计时先保留原始县与播种季。 [中国农科院作科所分区](https://ics.caas.cn/xwdt/cmsm1/4f4b2e2f5f814e269ccb3efaa5732a52.htm)省内跨麦区时记录到县和实际播种季，同时保留未知值。南阳用于豫南分层。2026 年通报给出当季巡查重点，长期类别表同时参考全生育期方案。 [农业农村部小麦分区](https://zzys.moa.gov.cn/gzdt/201307/t20130729_6309850.htm) · [全国农技中心 2026 春防方案](https://nyncj.sjz.gov.cn/columns/86f1c43c-897d-4b4f-b83d-ee6e7fe11683/202603/21/a4cbf3a9-c7c2-48c5-bd26-8d758bfe57a3.html) · [全国农技中心 2026 中后期通知](https://www.agri.cn/sc/zxjc/zwbch/202604/t20260428_8832031.htm) · [全国农技中心全季方案](https://www.agri.cn/zx/zxfb/202311/t20231127_8063702.htm)

| 采样分层 | 地区举例 | 优先查找样本 |
| --- | --- | --- |
| 黄淮海冬麦 | 河南、山东、河北及苏皖淮北麦区 | 赤霉病、茎基腐病、条锈病、纹枯病、麦蚜。兼采白粉、叶锈、根腐与麦蜘蛛，豫南补黄花叶候选。 [南阳 2025 预报](https://nyj.nanyang.gov.cn/2025/03-07/944979.html) |
| 华北与北方旱作冬麦 | 河北中北部、山西有关麦区 | 茎基腐病、纹枯病、白粉病、麦蚜，补根腐和苗期地下害虫的鉴定样本。 [2026 秋冬分区指导](https://nyncj.wuhan.gov.cn/xwzx_25/xxlb/202610/t20261009_2858055.html) |
| 江淮、江汉与长江中下游冬麦 | 苏皖淮南、湖北等 | 赤霉病、纹枯病、麦蚜。江汉补条锈病和同期的健康叶、健康穗。 [2026 冬小麦春季指导](https://www.agri.cn/sc/nszd/202601/t20260130_8808105.htm) |
| 西南冬麦 | 川渝云贵实际种麦地块 | 条锈病优先，补赤霉病、白粉病、黄花叶、麦蚜、麦蜘蛛。 [2026 冬小麦春季指导](https://www.agri.cn/sc/nszd/202601/t20260130_8808105.htm) |
| 华南冬麦 | 华南有晚秋播小麦的县 | 从当地近年种植与监测资料确认样地和病种，单独标记数据缺口 |
| 北部春麦 | 内蒙古中西部等实际春播地块 | 按各县监测记录采样，补春麦叶部、穗部和苗期异常对照 |
| 西北春麦 | 甘肃、宁夏等春麦地块，关中冬麦数据另记 | 优先查条锈、白粉、麦蚜以及当地记录的赤霉和茎基部病害。 [全季方案](https://www.agri.cn/zx/zxfb/202311/t20231127_8063702.htm) |
| 新疆冬春兼播 | 伊犁河谷等实际种麦地块 | 条锈，兼采当地监测到的白粉、雪霉叶枯及虫害。 [2026 全国趋势](https://jnny.jinan.gov.cn/col/col554/art/2026/art_b5eea369e0a44cd3989b5defb5aac162.html) |
| 青藏冬春兼播 | 青藏高原适种河谷，记录春播或冬播 | 条锈优先，现先以官方监测确认样地。 [西藏 2026 植保监测](https://nynct.xizang.gov.cn/xwzx/tpxw/202607/t20260717_550385.html) |
| 东北春麦 | 黑龙江西部、内蒙古东北部，如呼伦贝尔 | 根腐病、黑穗病、赤霉病、麦蚜和黏虫，另外记录当地监测到的叶部病害。 [黑龙江省 2026 指导](https://nynct.hlj.gov.cn/nynct/c115423/202602/31911356/files/%E5%85%B3%E4%BA%8E%E5%8D%B0%E5%8F%91%E3%80%8A2026%E5%B9%B4%E9%BB%91%E9%BE%99%E6%B1%9F%E7%9C%81%E5%86%9C%E4%BD%9C%E7%89%A9%E4%B8%BB%E8%A6%81%E7%97%85%E8%99%AB%E8%8D%89%E9%BC%A0%E5%AE%B3%E9%98%B2%E6%8E%A7%E6%8C%87%E5%AF%BC%E6%84%8F%E8%A7%81%E3%80%8B%E7%9A%84%E9%80%9A%E7%9F%A5.pdf) · [呼伦贝尔市 2026 预报](https://nmj.hlbe.gov.cn/News/show/1421979.html) |

扩展到其他种麦地区时，用 **CN_Wheat10** 选采样点。该库提供 2018–2024 年 10 米春冬小麦分布，论文报告 15 省收获区和 10 省冬麦种植图。论文未覆盖的县可用当地农业农村部门资料核对。国家统计局夏粮数据用于了解主产格局，下载时核对省表是夏粮合计还是小麦分项。遥感图、统计与植保报道用于采样规划和知识库，病虫照片另行采集和鉴定。 [CN_Wheat10 论文](https://essd.copernicus.org/articles/18/465/2026/) · [Figshare 数据](https://doi.org/10.6084/m9.figshare.28852220.v2) · [国家统计局 2026 夏粮公告](https://www.stats.gov.cn/sj/zxfb/202607/t20260710_1964090.html)


## 地区信息、知识库与后续补缺

地区、时间、生育期是用户选填信息，用于回答的适用性、观察建议和资料检索；不填也能识别和回答。不凭地区硬删除图像候选，不把发布单位所在地自动当采集地点。官方遥感分布和农业报道用于知识与采样规划，不能当病害图像训练集。

病害 ID 连接图像输出与知识卡。资料卡可逐步补，缺资料时明确覆盖不足，不拿其他病种的卡片作依据。知识条目保留规范名、别名、部位、混淆项、适用条件、出处和更新时间；具体建议随用户提供的信息和可核验资料变化。


### 本轮知识卡核验（2026-11-27）

本轮补齐 `maize_gray_leaf_spot`、`peanut_alternaria_leaf_spot`，并充实 `wheat_leaf_rust` 的管理正文。每张卡保留来源标题、原URL、发布/报告日期、核验日期和地区；未知发布日期留空，TNAU月报标注月精度。新增 `management_evidence` 将动作索引连到来源及适用范围，`evidence_limits` 记录尚不能支持的推断；现有检索/API字段保持兼容。只保存短摘要，第三方内容仍按原方条款使用，`products` 仍不生成未经标签核验的推荐。

| 知识卡 | 已核验依据与范围 | 保留缺口 |
| --- | --- | --- |
| 玉米灰斑病 | [中国农科院作科所等2015年原研究](https://www.chinaagrisci.com/EN/10.3864/j.issn.0578-1752.2015.18.005)支持中国历史发生记录；[UNL Extension原页](https://cropwatch.unl.edu/plant-disease/corn/gray-leaf-spot/)支持成熟病斑受叶脉限制、抗性品种、轮作及残体管理方向 | 2004—2014年调查不是当前预报；美国推广措施须核对本地条件，未核验国内具体产品标签 |
| 花生链格孢叶斑病 | [TNAU花生Alternaria原页](https://agritech.tnau.ac.in/crop_protection/groundnut_diseases/groundnut_d6.html)支持症状；[2023年11月官方月报第3页](https://agritech.tnau.ac.in/ta/crop_protection/pdf/2023/CPPS-PSR-November%202023.pdf)记录印度Pudukottai发生，并与Tikka叶斑分列 | 本轮未取得中国发生分布与专属登记资料；不等同褐斑/黑斑，不移植印度浓度、间隔或配方，不推断国内不存在 |
| 小麦叶锈病 | [AHDB小麦部分](https://ahdb.org.uk/knowledge-library/brown-rust-in-cereals)支持及时巡查、发病且气象有利时防控、抗性品种与控氮；[全国农技中心2026春防方案](https://ny.zibo.gov.cn/art/2026/3/22/art_980_2992638.html)提供分区分期锈病管理方向 | 不把“范围小”当作延后用药依据，不推荐无出处的摘在田病叶或固定正反面喷法；自生麦苗管理与摘病叶不同，综合锈病指标不等于全国叶锈病统一阈值 |

所有第三方数据许可独立于本项目代码的非商业许可。原图、权重和个人凭据不推送公开仓库；来源元数据、下载/审计代码和汇总结果可追溯。公开或商业使用训练产物前仍需核对各来源条款，尤其 MSWDD 的用途许可与 PlantVillage 的署名/相同方式共享说明。


## 番茄叶片数据（2026-11-27 实际取得）

- 主源：[PlantVillage 作者仓库](https://github.com/spMohanty/PlantVillage-Dataset)，只取原始 `raw/color` 番茄，按固定Git commit/blob校验；[作者数据卡](https://huggingface.co/datasets/mohanty/PlantVillage)声明 CC BY-SA 3.0。数据自身沿用原许可，不被本项目非商用软件许可替代。
- 实取18,160张，全部256×256，0坏图、14同像素重复。作者叶ID匹配11,411张；其余未知采集身份只补像素/感知近重复检查，不能宣称全部是独立植株。80张分层目视抽样未见明显水印/拼图，未做全库逐图病名复核。
- 固定 `data/tomato/prepared`：17,490图/9,167组；train12,323、val2,577、test2,590；路径/文件SHA/采集组无跨划分交叉。原图保留 `sources`，筛选及逐图溯源在 `review`，不为实验复制图片。
- 十类：番茄疮痂病、早疫病、晚疫病、叶霉病、斑枯病、二斑叶螨危害、靶斑病、黄化曲叶病毒病、花叶病毒病、健康参考。叶螨属于虫害，不能把十类写成十种病。灰霉、白粉、根腐、脐腐、裂果等图谱条目未被本包支持。
- 工作集SHA：`8189553ac6a6b04b7022180306838f3303b6b5e91c7d6c9b74826e07fcbc299f`。叶片受控背景是重要域限制，内部高分不等于田间高分。

独立来源：[台湾番茄叶数据](https://data.mendeley.com/datasets/ngdgg79rzb/1)，CC BY4.0，下载48MB包，仅取作者622张无增强分支；4,976张增强副本未提取，也未下载其PV五折复制包。六类中仅疮痂、晚疫、健康与本轮对应，原314张支持图经全量联系图可见标记筛查后暂缓1张截断文字边框图，剩313张（110/97/106）。未按模型对错筛图；未做病理确诊。其余黑霉、灰叶斑、白粉不硬映射，不支持的灰叶斑抽样中还发现水印。

`data/tomato/evaluation/taiwan-supported.csv` 与PV未检出像素/近重复交叉；`taiwan-audit.json`保留未知采集ID、质量检查范围及限制；人工排除记录在 `review/taiwan-quality-review.csv`，重跑审计保留。模型仍输出全部十类，外测只有三类真值，结果只能称部分标签外域诊断。冻结ConvNeXt-Tiny320内部test98.42%，该外域313张26.52%；不把两者混为一个验收成绩，不用其错例调整原固定模型后重新宣称独立测试。

两份用户PPT作为需求与病名查阅线索，不直接提取图片训练、不作权威标签依据。灰霉/白粉/果实和生理问题后续需有明确授权、正确作物与可靠病名的原图再扩类。

## 玉米与花生扩类原图审计（2026-11-27）

本轮只补原图、来源核验与待筛表，**没有改动当前 prepared、训练划分或线上模型**。当前玉米四类是大斑、普通锈、灰斑、健康参考；花生四类是合并叶斑、锈病、链格孢叶斑、健康参考。花生褐斑与黑斑对应不同病原，可以细分；早期锈与晚期锈是同一病的阶段，不能据此再凑两个病种。将合并叶斑替换为褐斑/黑斑是四类变五类，不能保留父类再把两个子类当互斥新类。[花生病名与病原的地方标准](https://agri.jl.gov.cn/yw/bzcx/202505/P020250516513346654398.pdf)

### 玉米：新增范围及实际取得

| 来源 | 已核实原图与新增范围 | 当前结论 |
| --- | --- | --- |
| [ScienceDB 玉米图文数据 V2](https://www.scidb.cn/detail?dataSetId=19536c73f6d74946a212719a94f53ab3)，DOI 10.57760/sciencedb.agriculture.00226 | 官方当前文件树与 `desc.json` 对齐 **1,655 张/9 类**，不是旧论文 V1 的 1,653；本轮只取小斑200、褐斑115、矮花叶130、圆斑105，合计 **550张**；另留南方锈8、弯孢叶斑8张抽样排除证据 | **CC BY-NC-ND 4.0**，作者说明混合 AI Challenger、PlantVillage、OpenDataLab、自建/共建/购买来源，逐图采集地和原库未知，不能称“国内实拍集”。原字节按官方长度与MD5核验，仍 hold；不据可下载推断修改图片/发布模型的全部许可 |
| [CornLeafDiseaseCollection](https://data.mendeley.com/datasets/w56xxnykcc/1)，CC BY 4.0，厄瓜多尔 | 已有原库中 `bipolaris` **220 张**，CSV病原明确 `Bipolaris_maydis`，可列小斑候选；地块N1/N3分别67/153 | 不重复下载，8张抽查未见明显水印/拼图。只提供地块，没有单株ID；先合并近重复/连续拍摄，再按来源与地块评估。原库 `common_rust` 文件夹与 CSV `Southern_Rust` 冲突的200张继续 hold，不猜标签 |
| [Pretoria 官方田间多标签库](https://researchdata.up.ac.za/articles/dataset/Diseases_of_maize_in_the_field/20237613/1)，CC BY 4.0，南非 | PLS 493张中严格仅该标签149张；SR 39张中严格仅该标签7张。两标签并集524张，其中368张含其他标签 | 多标签向量保留，不能强改成单病分类。PLS中文规范病名/病原范围另核；SR只有7张且有连续近似拍摄，数量不足以独立训练/验收。8张PLS及全部7张SR抽查未见明显水印/拼图 |
| [FXD96/Corn-Diseases](https://github.com/FXD96/Corn-Diseases) | 作者仓库仅ZIP，未见README/LICENSE，GitHub API许可为空 | 不把公开下载按钮等同训练授权；本轮只保存元数据，未计入可训练数量 |
| [Mendeley sb4wwjs8bz v1](https://data.mendeley.com/datasets/sb4wwjs8bz/1)，CC BY 4.0，作者称孟加拉国田间 | 说明称“十病加健康”，但列举九病加健康；真实 `RAW_Image` 目录只有七类：细菌性条斑、普通锈、笼统Leaf Blight、圆斑、灰斑、健康、Maize Streak | 元数据/目录已取得，七个类别文件接口连续HTTP502（缩小分页仍失败），**实际原图0张、总图数未知**。没有把介绍文字计入类别，也不把笼统Leaf Blight硬映射到大斑或小斑 |

ScienceDB四类文件合计2,282,862,035字节；连同16张水印排除证据，566张完整解码均成功，下载失败0张。选定550张的文件MD5及解码像素哈希均无精确重复；这不等于没有近重复或同株连拍，正式分组留待预处理。六新类各看8张，共48张；南方锈、弯孢叶斑抽样可见右下数字水印，因此停止扩大这两类下载、不去水印。另四类抽样未见明显水印/拼图；这不是550张全人工病理审核。这里“原图”指作者发布文件的原字节，并不保证都是未经处理的独立采集原照；矮花叶照片多为细长叶片裁片，需再确认与实际手机整叶场景的适用性。下载过程遇到429已降为单并发并尊重Retry-After，校验通过文件不重下。[ND/NC条款原文](https://creativecommons.org/licenses/by-nc-nd/4.0/)

### 花生：先细分叶斑，真正新病种仍有缺口

| 来源 | 本机原图与标签 | 处理 |
| --- | --- | --- |
| [22p2vcbxfk v3 原来源](https://data.mendeley.com/datasets/22p2vcbxfk/3) / [AgML 固定镜像](https://huggingface.co/datasets/Project-AgML/groundnut_leaf_disease_classification_2)，CC BY 4.0，印度Karnataka | 已有3,058张原图；褐斑885、黑斑689、锈226、健康929、未指明营养不足329 | 本轮不重下10,361张预增强包；为褐斑/黑斑 **1,574张**建立细标签待筛引用。各8张抽查未见明显水印/拼图；存在多叶远景与轻症，仍需主体适用性审核。旧来源混合Leaf Spot无法自动反推这两个细类 |
| [PLANTHEAD 花生](https://zenodo.org/records/17053222)，CC BY 4.0，肯尼亚 | 已有原库含网斑117、褐斑118、黑斑90等 | 复核8张网斑均见PDPs水印，与此前全6类48张抽样结论一致；**整来源继续hold**。117网斑不是“可训练新增117张” |
| [河南样本研究（2023）](https://pmc.ncbi.nlm.nih.gov/articles/PMC10248705/) | 论文报告9,420图，健康/疮痂/灰斑/网斑/炭疽，田间取样后实验室拍摄 | 数据可用性写 Not applicable，未见公开原图包/许可；作为向作者申请原图、母图对应和训练使用范围的优先线索，尚未下载或联系 |
| [郑州 YOLO-PLNet（2025）](https://pmc.ncbi.nlm.nih.gov/articles/PMC12669193/) | 论文报告20余地块2,132原图；早/晚叶斑、早/晚锈、营养不足、健康 | 原数据仅指向进一步联系作者，没有直接下载集；可补国内域，不能把锈病阶段算两个新病。论文许可不自动给未提供的原图授权 |
| [广州 SCAU 研究（2021）](https://www.mdpi.com/2076-3417/11/4/1950) | 约2,000手机原照裁出6,029叶片图，包含焦斑、叶斑、锈和共病 | 未公开数据包；若取得必须要回母图/植株对应，裁片不能跨训练测试。现仅候选线索，不计入本机数量 |

营养不足可作为“非病原异常待核查”研究标签，不能输出具体缺氮/缺铁结论。花生网斑、疮痂、炭疽等当前缺少可直接纳入的无水印授权原图；本轮没有为了扩类使用水印图、论文插图或病名含糊的网络照片。

### 固定路径、复查与后续步骤

原图只存 `data/<crop>/sources/<source-id>`；本轮生成 `data/maize/review/class-expansion-sciencedb.csv`、两作物各自的 `review/class-expansion-existing.csv/json`，以及 `class-expansion-visual-review.json` 精确记录已看样本。审计表有 `path,label,source,source_label,license,region,group`；未知植株组明确写 `unknown`。这些是**生成的候选审计表**，全为hold，不是当前训练manifest。

在项目目录PowerShell运行：

```powershell
# 补齐选定四类原始图片；已通过源MD5校验的文件直接复用。源站限流时保持1并发。
.\.venv\Scripts\python.exe scripts/collect_maize_expansion.py --download-new --label 小斑病 --label 褐斑病 --label 矮花叶病 --label 圆斑病 --workers 1

# 重新统计已有原图和共病标签，生成候选引用表/联系图；不复制照片，不更新prepared。
.\.venv\Scripts\python.exe scripts/review_crop_expansion.py
```

新增代码复用现有图片解码/像素哈希/联系图/CSV工具；3项回归检查覆盖共病向量保留、多来源字段并集与审核记录保留、已校验原图免重复下载。下一步先解决许可/水印/标签冲突，再为确定可用类别做去重、采集组与来源划分；获得固定manifest后才训练扩类模型。旧外域曾用于开发诊断的来源若转训练，必须另找未看过的评估来源，不能继续称同一批图片为独立外测。类别多和训练图多不等于田间泛化好，数量、地区/背景差异、标签可靠性要分别检查。新增病类若只来自单一图库，会使病名与拍摄背景/来源混淆；需要尽量补同病多来源、同来源多病的对照，不能靠复制或增强抹平这一缺口。


## 胡萝卜与白萝卜扩类数据（2026-11-28）

统一数据入口为 `data/README.md`、`data/MODEL-MAP.md` 与 `data/INVENTORY.json`；第二轮完整配方在 `data/crop-identification/expansion/round2/README.md`。整理仅增加索引，未移动或复制原14类5,166张照片、改写原779张最终测试或切换当前14类模型。第一轮16类候选及全部错误另存实验目录；其旧类回归92.17%，低于现用包94.22%，没有因扩类降低正式质量门槛。

第二轮旧14类严格沿用现用teacher实际使用的fold-1：train2,753 / val734 / dev-test900，779单独留出。新增胡萝卜51/6/6、萝卜612/9/9，合计开发清单5,080图、验证749图。此前已看过的42类根图112、606萝卜叶183和BanglaVeg白萝卜310转为 `development_seen` 训练来源；随后只能报告fit，不能继续称独立外测。白皮、红皮萝卜是根部可见变体说明，不增加训练标签；口语“红萝卜”不能直接等同胡萝卜，只有叶片时不声称能判断白根。

| 实际来源与许可 | 固定用途、数量与边界 |
| --- | --- |
| [PixelCropRobot原作者记录](https://zenodo.org/records/7433286)，CC BY4.0 | 28.8GB官方包实际为RAR5，仅读精确HTTP206范围取得1,005张有效作者缩图及1,027份标注；22图校验失败排除，不声称核验整包MD5。最大非子叶作者框、短边≥96px、面积≥2%、加8%上下文后，对825份ROI全部看图，hold80份严重裁断/模糊曝光/主体混杂，固定胡萝卜409、萝卜336。stage=root是生育期，统一记plant域，不当白根特写；整来源每类一组 |
| [AgroWinterLeaf-BD原作者记录](https://data.mendeley.com/datasets/vzt878hwdn/1)，CC BY4.0，作者Md Jahidul Alam Sagar | 预先计划从186张RAW萝卜原图均匀取96张，实际46张完整通过官方SHA；其余50未取得完整校验文件，不计数。全部看图，作为新田间plant域，整场一组，保守不凭复合叶/整株图推断白根 |
| Commons逐图CC0/CC BY/CC BY-SA原作者实拍 | 初始10张根smoke（胡萝卜3、白根4、红皮2、剖面1）与上述745+46合成一般挑战801，只有13个保守来源/作者组，不当801株独立作物 |
| Commons新的真实根部v2，逐图保留页面、署名与许可 | 另固定胡萝卜54、白/浅外皮萝卜28，共82图、61个保守署名作者组；排除旧44页/旧smoke作者，以及熟食、插画、仅切面、叶片/人物/场景主导和物种不明图。只以实际可见外皮标白/浅根，不能仅按分类名推断 |
| 已取得的BanglaVeg v4原作者包，CC BY4.0 | Potato/Onion/Garlic/Brinjal各100，全部预先看图，形成未支持类stress400。洋葱实际为红/棕皮，不能当白洋葱验收；蒜球为白/奶白，茄子含绿长果并核对萼片。Bean语义歧义不纳入。每类整未知批次一组，总4组，不能称400个独立实物 |

根v2统一使用**官方请求1024宽的实拍缩放预览**，标记 `official_resized_1024`。逐图实际SHA256、实际尺寸、缩图URL、原页面/原图URL、许可、作者和原图元数据SHA1均保留。原尺寸请求遇429后停止，不绕开限流；已取得4张原尺寸文件也没有混入输入。原图SHA1只是来源元数据，**没有声称验证原尺寸字节或用它验证预览SHA**。新来源图并非河南实地采集，作者组也不是独立植株或农场数。

801、根v2和stress400均在看预测前固定。开发/779/新挑战路径及字节不交叉，801与根v2另查跨源近重复；实际零关联。土豆/洋葱/蒜/茄子不加入16类枚举，stress只用于锁定阈值后的错误高置信接受率；不用于训练、架构选择或校准。三训练方案只按749验证图选型/校准，之后统一前向保留原始输出与所有错例。

冻结身份：一般挑战801 `3dbbac6a…240d8`；根v2 `c5113a77…95929`（sources `17148334…c27e`）；stress400 `b9585ff0…62e2a`。完整SHA在各 `report.json` / `manifest.report.json` 和 `round2/data-code-provenance.json`。后者记录当前精确预处理代码，包括用户先前修改的groups.py/wheat_review.py；本任务没有修改、提交或回退这两文件，也没有重跑原划分。

所有来源下载、范围读取、作者标注恢复、预先QC、冻结与目录索引脚本保留在 `scripts/`；原图、预览、原包、权重和临时下载响应不加入Git。细节与首次候选结果见 [扩类审计](crop-expansion-audit.md) 和 [仅供审计的类别目录](crop-expansion-catalog.json)。

## 萝卜叶片病虫害候选（2026-11-28，独立于16类物种识别）

原始病虫害标签来自 [Rashid 等 Mendeley v1](https://data.mendeley.com/datasets/s973cz2jcd/1)，CC BY 4.0；原始目录为黑斑526、霜霉601、新鲜叶613、跳甲513、花叶548，共2,801帧。为保留作者原字节，使用 [Project-AgML 固定镜像](https://huggingface.co/datasets/Project-AgML/radish_leaf_disease_classification/tree/90bf1211f67d647aedb4a5450054bdaf29b53d67) 传输，472,495,756字节Parquet整包核SHA；**全部2,801作者记录逐一匹配原 Mendeley 文件SHA256**，去掉62个重复字节身份后2,739张。未把已有183张仅标物种的萝卜叶或根图重新标成病害/健康。

[原作者方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754492/) 明确只有41片叶（新鲜8、黑斑13、霜霉4、花叶4、跳甲12），同叶多角度连拍、黑绒布实验室背景。图片数量不等于独立叶片数。实际文件主要960×1280/1280×960，保留原尺寸；不照搬论文700×700描述。全2,801帧已按时间查看32张全帧联系图，并用整叶轮廓、孔洞、叶脉、正反面和非连续回拍关系分组；近哈希只是候选提示，六对外形不同的霜霉叶误报已逐对人工复核。

固定 `data/radish/prepared`：四类2,191张、13个**保守可能同叶组**，并非13株经作者确认的独立植株。标签为 `healthy`、`radish_black_leaf_spot`、`radish_downy_mildew`、`radish_flea_beetle`。黑斑保留“来源标签”，不能直接当作国内链格孢或细菌病原确诊；跳甲是虫害取食痕，healthy只保留作者新鲜叶参考。仅靠叶片不承诺识别白皮根品种。

| 类别 | train图/组 | val图/组 | test图/组 |
| --- | --- | --- | --- |
| 原作者新鲜叶参考 | 126 / 1 | 307 / 1 | 174 / 1 |
| 叶片黑斑（来源标签） | 320 / 1 | 86 / 1 | 120 / 1 |
| 霜霉病参考 | 305 / 2 | 113 / 1 | 173 / 1 |
| 跳甲取食痕参考 | 161 / 1 | 95 / 1 | 211 / 1 |
| 合计 | 912 / 5 | 601 / 4 | 678 / 4 |

花叶548张经正反面比较仅能确定2个保守组，无法做三方隔离，**全部留为未支持症状检查，不训练、不选型、不校准，也不改成健康真值**。每个支持类只有1个测试组；即便逐帧指标高，也不能据此声称田间泛化。原图、来源许可、逐图审核、冻结清单与完整SHA见 `data/radish/README.md`；manifest SHA `4ab60c64d38f39f51b8cf57baab6130ea93e35715cb1b8938aeee4fa9b99bced`，来源表 `420577afeaafe16e160284ecde099c0c6f84ed9ebde857c5da3a6759ff27fef2`。新脚本复用现有解码和分组接口，未修改用户的groups.py/wheat_review.py、旧作物清单或现用权重。

替代数据与预训练核验：`ykvcrjffzd` 原记录实际为菜豆/豇豆，不是萝卜；VegHealth14是汇编，ARTEN是增强派生，不能另当独立来源。`6243z8r6t6` 的萝卜类别计数与本源去重后完全相同，但尚未逐字节核验其重叠，且导出配置标Private，与上传页许可有冲突，继续hold。[BD-PlantDX论文](https://arxiv.org/html/2609.10469v1) 指向的 [作者仓库](https://github.com/Abdullah2104/agrovisnet) 本次核验仍为空；[国内研究](https://www.mdpi.com/2223-7747/13/21/3001) 数据仅可向作者申请。已找到 [AgroLens作者仓库](https://github.com/SharmaShresth/AgroLens/tree/ce582edba82f8c01a976b4f4624132e3698c81ea) MIT代码及约11MB萝卜Keras权重，但其固定版notebook使用同一原源、按文件随机70/15/15划分，没有同叶隔离和具体已见训练身份，不能拿本轮同源留叶图对它宣称独立验收。

四类实验比较两种已缓存 ImageNet 冻结骨干（ConvNeXt-Tiny320、EfficientNet-B0 224）及各3个正则强度，只用验证组选择；校准沿用验证接受准确率≥98%、至少30张的规则。胜出权重与阈值先锁定，再一次性测试和花叶误接收检查，保留每张raw logits/所有错例，不按结果删图。数值门槛仍为全测试accuracy/Macro-F1均≥90%、逐类召回≥60%、逐类≥20图，且预声明花叶误接收≤5%；单来源少组与缺田间验证单独阻止生产验证状态。原图、权重不进Git。

另查到韩国 [AI Hub 野外作物病害诊断数据147](https://www.aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&currMenu=120&dataSetSn=147&topMenu=100)，官方类别包含萝卜黑斑与霜霉，并混有增强图。官网明确数据申请仅限韩国国民；本轮没有取得授权原图、标签或可用许可，因此只记录为需合法授权的后续来源，没有下载受限包、借用身份、使用未知镜像或将其计入本轮训练/评估。

### 本轮已完成的萝卜候选与真实测试结果

输出 `artifacts/experiments/radish-disease/frozen-pilot-20261128`，2026-11-28已完成，耗时189秒。两架构/三个C均收敛，仅按601张验证图选择ConvNeXt-Tiny320、C=1。验证accuracy96.17%、Macro-F1 94.84%；验证校准锁定temperature0.55、threshold0.70、margin0.25，然后才一次前向678张留出测试和548张未支持花叶。

| 固定评估 | 实际结果 |
| --- | --- |
| 支持类全test | accuracy **74.63%**、Macro-F1 **70.30%**；4个保守测试组 |
| 新鲜/黑斑/霜霉/跳甲召回 | **27.59% / 75.83% / 97.69% / 93.84%**；支持数174/120/173/211 |
| 固定阈值接受结果 | 643/678，接受后正确率 **77.14%**，拒识不能掩盖全测试失败 |
| 未支持花叶 | 541/548被误接受为四个已知标签，**98.72%误收**；只2个同叶组 |
| 启用结论 | **未过同等数值门槛，不注册、不接入正式诊断**；`validated=false, development_only=true, field_verified=false` |

这次验证与测试的明显落差说明不能用同叶随机按帧高分代替真实留叶验证。当前失败主要集中新鲜叶和黑斑混淆；全部raw logits、概率和错例保留于 `test-predictions.csv` / `unsupported-mosaic-predictions.csv`，没有按预测删图、重划同叶组或用花叶结果调整阈值。`recipe-lock.json` 在拟合前固定数据/代码/环境，`selection-before-test-lock.json` 在test前固定胜者权重和阈值；后续若利用本轮错例开发，旧test必须明确转为development_seen并另取独立最终来源，不能沿用独立最终集称谓。

包权重SHA `096e53b59469bfd5c695b8dffb128d9f551d5c266d48d241636734a95d8dfea4`，约111MB。另仅用12张val图做本地CPU导出检查：top3顺序全部一致，最大概率差0.00007434（严格0.00002容差未过，真实偏差如实保留），load0.33秒、4线程P50/P95约0.122/0.142秒，含JPEG解码；这不是云端时延或重新测试。没有重新跑test。


## 胡萝卜叶枯病病斑检测候选（2026-11-28，验证未通过）

采用 [Wageningen University & Research 原作者 OPTIMA 记录](https://research.wur.nl/en/datasets/optima-rgb-colour-images-and-multispectral-images-including-label/)，作者 Pieter M. Blok、Gerrit Polder、Joseph Peller、Tim van Daalen；概念 DOI [10.5281/zenodo.6778646](https://doi.org/10.5281/zenodo.6778646)，固定文件版本为 [Zenodo8339572](https://zenodo.org/records/8339572)，CC BY4.0。实际仅取法国田间胡萝卜原始 RGB PNG：**639 个字节唯一原图、2,475 个作者病斑框**，全部1280×960。`classes.txt` 仅有 `alternaria`，对应 `carrot_alternaria_leaf_blight`。这是 foreground+background 的正规目标检测任务，背景索引0不构成健康叶片诊断，也没有单类 softmax 假分类。

| 作者采集日期 | 本轮角色 | 原始RGB图 | 作者病斑框 | 保守日期组 |
| --- | --- | --- | --- | --- |
| 2021-11-04 | train | 291 | 1,520 | 1 |
| 2021-09-24 | validation | 197 | 577 | 1 |
| 2021-09-02 | reserved final | 151 | 378 | 1 |

原作者的 train/val/test 文件夹混合相邻连拍，本轮在预测前全部改为**整日期隔离**；同帧及其框不能跨集。三个日期来自同一法国来源，独立植株/地块身份未公布，不能将639帧或2,475框当作同等数量独立植株或病斑。预先均匀抽取每日期12张，共36张实拍及原框看图，确认田间胡萝卜、工业相机紫灰偏色、曝光差异和连续相近视角；这是源图/器官/框合理性审核，不是新的病原实验确诊。639图全解码、SHA唯一，639标签及原图逐项核原ZIP CRC32/长度；跨日期 dHash≤6 候选为0。额外503张带框 visualization JPG是派生重复图，不计作新照片；多光谱与其他作物不进入本实验。

下载只读取原作者5,424,153,982字节ZIP的精确HTTP206范围，保留原central directory、声明校验和、逐成员CRC与实际SHA；**没有下载整包或声称验证整包MD5**。仅TLS传输错误有限重试，所有非206 HTTP响应含429均停止，不绕过Retry-After。原图/标签保留在 `data/carrot/sources/optima/original`；固定清单/COCO真值在 `data/carrot/optima-detection/prepared`。manifest SHA为 `8f74cc578e15d76e0cd56d46c288b4a0c7d7f0454ed4cf4579575b0931c009f6`；三份COCO真值、原来源、QC、预训练权重、训练源码和运行时快照均在配方中单独锁SHA。独立只读审计重建原central directory，逐框验证原YOLO→manifest→COCO的坐标、ID、面积和计数一致。

### 两次实际微调及验证结果

A使用 PyTorch 官方 COCO 初始化的 `fasterrcnn_mobilenet_v3_large_320_fpn`，min640/max960，18.93M可训练参数；B为明确的 **validation-informed** 更强架构/分辨率对照，使用官方 `fasterrcnn_resnet50_fpn_v2`，min960/max1280保留原分辨率，43.20M可训练参数。两者卷积骨干及检测头参与微调，所有BN转FrozenBatchNorm并与API严格重载核对；均不是复制权重后换名。B在锁配方前仅用6张TRAIN图测显存/吞吐，选batch2，无梯度累积；峰4.743GB，预飞优化后的临时权重全部丢弃，正式训练重新按seed初始化官方权重。A与B同时改变了骨干、金字塔层级、候选框数量和输入分辨率，不把结果差异单独归因某一项。

两候选都预先固定最多20轮、patience5，只按197张 validation 的 AP50选checkpoint；再仅在该验证预测上按阈值0.05至0.99、步长0.01，选 precision≥0.80且TP≥20中recall最高的点，并列按precision/threshold。AP用低分候选0.001、NMS IoU0.5、输出cap50、标准COCOeval maxDets1/10/100；P/R另外用阈值及IoU0.5一对一匹配。AP不是分类准确率，未将90%分类门槛假套检测。

| 实际候选 | 实际训练/最佳轮 | validation AP50 | validation AP50:95 | P≥0.80且TP≥20的阈值 |
| --- | --- | --- | --- | --- |
| A MobileNetV3/FPN | 9 / 4，292.66秒 | 0.075594 | 0.032762 | 不存在 |
| B ResNet50/FPN v2 | 8 / 3，903.39秒 | 0.093183 | 0.032671 | 不存在 |

在TP≥20的验证点中，A最高precision为24/(24+28)=46.15%，B为22/(22+25)=46.81%；不能拿仅命中一两个框的高precision掩盖支持不足。两个 `threshold_selection_eligible` 均false，metadata里的0.99只是**不合格占位值**，不是完成校准的工作点。固定检测验收门槛保持 AP50≥0.50、AP50:95≥0.25、precision≥0.80、recall≥0.50；本轮没有候选取得验证资格，**不导出、不注册、不启用正式诊断**，均保留 `development_only=true, validated=false, field_verified=false`。

保留的9月2日原图/标注做过预测前来源审核与身份固定，但 **A和B均没有对它做模型前向或指标计算，也没有用它调参/选型**。最终日期未被消耗。本轮到B结束，不继续按同一验证组无限换模型，也不靠重划随机split或增加增强副本充数。原来源存在曝光、色彩和尺度分布差；缩至min640后，训练/验证框短边median约106.7/64.6px，验证约20.45%短边<32px。这些是实测限制，不能据此单独证明低AP原因，更不能声称该法国工业相机模型已在河南手机场景验证。

训练、指标fixture、下载及审计脚本在 `scripts/carrot_disease/` 和 `scripts/collect_carrot_disease_sources.py`；固定环境与小依赖见 `recorded/environment.json` / `requirements-training.txt`。两套完整训练/选择/阈值receipt、配方和SHA索引保留在 `scripts/carrot_disease/recorded`，原图与权重不进Git。实际权重分别76,018,503字节和173,382,745字节；输出在 `artifacts/experiments/carrot-disease/optima-{mobilenet,resnet50-v2}-detector`。汇总 `comparison-validation-only.json` SHA为 `239947ab3200d635ee5c82578112ea0a07e6a2dab8fc288c957af88489b55aef`。

### 其他胡萝卜来源的器官与许可排除

- [PlantSeg原作者仓库](https://github.com/tqwei05/PlantSeg)、[固定Zenodo17719108](https://zenodo.org/records/17719108)：当前许可CC BY-NC4.0，carrot metadata有Alternaria叶枯45、Cercospora叶枯18、cavity spot42，**没有健康胡萝卜类**。原图URL来自不同第三方页面，逐图原权利尚未核实；本轮只下载metadata，不训练、不作主外测，也不将根部cavity spot混成叶病。18张尾孢图不能靠增强变成20个独立测试样本。
- [Carrot Cure原论文](https://arxiv.org/abs/2304.03511) 包含根部cavity spot、leaf blight和fresh/healthy描述及增强，但未定位到带可复用图像许可的原始公开数据，未借用论文99.8%作本项目成绩。
- [Roboflow carrot-leaves项目](https://universe.roboflow.com/plant-disease-detection-leaf-blight/carrot-leaves-6xkrk) 的2,427张仅标 `carrot leaf`，不能当叶病或真健康标签；[Carrot with Disease](https://universe.roboflow.com/carrot-with-disease/carrot-with-disease) 71原图只有 `pre_rotten_carrots` / `rotten_carrots`，是根部质量分类，不补叶病或病原类别。
- 仅物种标签的幼苗、既有16类物种最终集、根部好坏、缺素、未标注区域均未被强行改成健康叶片真值。没有胡萝卜尾孢、根病或健康诊断模型已就绪的声明。
