# 识别模型：数据处理、训练与验收清单

更新于 2026-11-27。所有命令使用 Windows 本机现有的 `.venv`。六项任务分别使用 `data/wheat/prepared`、`data/maize/prepared`、`data/peanut/prepared`、`data/tomato/prepared`、`data/cucumber/prepared`、`data/crop-identification/prepared`；每项只维护一份工作图，增强在内存中进行。

第 1–8 节以已经完成的小麦流程说明操作；第 9 节是小麦分组验证，第 10 节是玉米/花生训练及外域诊断，第 11 节是作物种类识别，第 12 节是玉米田间开发对照。各模型的真实结果统一更新在本清单，权重、曲线与逐图报告保存在对应 `artifacts/experiments` 目录。内部高分、田间诊断和云端已启用状态分别注明。

**当前验收目标（2026-11-27最新调整）：内部完整留出集 accuracy 和 Macro-F1 均至少90%。** 历史实验中的95%/93%是当时目标，不修改已有实测分数。逐类至少20张、召回至少60%的基本检查继续保留，避免总体高分掩盖完全不能识别的类别。整体准确率不是单张照片的置信度门限：拒识参数仍只用验证集校准；不明确时显示候选并建议清晰近照或换角度补拍。国内田间表现另报，不能由内部90%推定。

新增番茄/黄瓜仍各只有一个 `data/tomato/prepared`、`data/cucumber/prepared` 工作目录；原图放各作物 `sources`，筛选放 `review`。范围列表只读取实际部署包，不把仅在PPT出现或尚未有可靠图片的病类写成已支持。

## 0. 先看运行顺序

| 步骤 | 做什么 | 是否保存图片 |
| --- | --- | --- |
| 1. 筛选、预处理，已完成 | 核验照片、整理方向、等比缩图、查重、按采集组划分训练/验证/测试 | 工作图保存在 `data/wheat/prepared/images` |
| 2. 数据增强，在训练读取时执行 | 随机翻转、旋转、颜色变化；可比较轻微模糊、压缩和噪声 | 仅存在内存，直接交给这一批训练 |
| 3. 模型训练 | 从公开预训练视觉骨干开始，先适配分类头，再全网微调；Swin/Conv 使用 ImageNet 权重，DINO 使用自监督预训练权重 | 保存权重、配置、逐轮指标和曲线 |
| 4. 评估 | 按验证集选择模型；校准后报告留出测试集表现 | 保存逐图预测、混淆矩阵和指标 |
| 5. 本地联调 | 后端加载选中权重，网页通过 HTTP API 上传照片 | 后端保存临时记录，模型保持常驻 |

先在 PowerShell 进入项目目录。以下命令均使用这一目录和同一个虚拟环境，无需新建环境。

```powershell
cd F:\college\AgriVision
```

## 1. 当前数据与筛选

本轮共有 **6,455 张照片、8 个类别、1,290 个采集组**。训练 4,621 张、验证 981 张、测试 853 张。同一采集组留在同一划分中。各轮模型比较固定使用这些划分，增强只作用于训练集。

| 类别 | 训练 | 验证 | 测试 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 小麦条锈病 | 727 | 217 | 98 | 1,042 |
| 小麦叶锈病 | 539 | 127 | 80 | 746 |
| 小麦白粉病 | 530 | 147 | 121 | 798 |
| 小麦赤霉病 | 1,159 | 232 | 214 | 1,605 |
| 小麦颖枯病 | 307 | 42 | 58 | 407 |
| 小麦黄矮病 | 300 | 52 | 56 | 408 |
| 健康参考 | 815 | 112 | 174 | 1,101 |
| 小麦壳针孢叶枯病 | 244 | 52 | 52 | 348 |

来源为河南原阳、MSWDD2022 和 JIC。这里的健康参考表示这组标签中的健康图，实际识别时仍需考虑模型未覆盖的症状。筛选表中仍有待复核项目，当前工作集没有被逐张人工确认过。来源、许可、别名和排除原因见 [数据来源](data-sources.md)。

打开工作图，可以按类别查看：

```powershell
explorer F:\college\AgriVision\data\wheat\prepared\images
```

| 文件 | 怎么使用 |
| --- | --- |
| `images/<类别 ID>/` | 查看工作照片 |
| `sources.csv` | 用工作图文件名追溯原图、来源和拍摄部位 |
| `manifest.csv` | 每张图的类别、采集组、训练/验证/测试归属 |
| `labels.json` | 模型实际使用的标签顺序与中文名称 |
| `manifest.report.json` | 各类数量、分辨率、来源和排除原因 |

工作图长边不超过 1,024 像素，保持原有长宽比。因此 81 种分辨率是正常的；统一成模型输入尺寸在读图时完成。当前模型使用等比缩放并补边，避免将长叶片或麦穗直接拉成方形。

如需继续筛图，打开这张表，修改后保存为 CSV UTF-8：

```powershell
Invoke-Item F:\college\AgriVision\data\wheat\review\leaf-spike-review.csv
```

`decision=keep` 是保留候选，`drop` 是排除，空白是待复核。`label` 是类别 ID；`class_name`、`part`、`note` 辅助核对。照片编号本身不决定标签。下面只检查筛选表，不改变现有工作图：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.wheat_review --review data/wheat/review/leaf-spike-review.csv --check
```

原来的 `wheat-leaf-spike-03` 已原地移动为 `data/wheat/prepared`，图片、类别、划分和 manifest SHA-256 均未变化。筛选表的修改不会自动改写工作集。后续确认数据修改后统一更新当前工作集和划分，再启动新一组对照；不要为每次训练复制一份数据。

## 2. 数据增强在哪里，参数什么意思

增强代码集中在 [augmentation.py](../ml/agrivision_ml/augmentation.py)。训练入口 [train.py](../ml/agrivision_ml/train.py) 的 `Images` 负责读图，再调用它。

- `--resize letterbox`：等比缩放并居中补边，保持叶片和麦穗的形状。训练、验证、测试、接口推理共同读取这个配置。
- `--augmentation light`：水平翻转、±10° 旋转，亮度/对比度幅度 0.12、饱和度幅度 0.10。
- `--augmentation field`：小幅平移（最多宽高的 3%）、0.95–1.05 倍缩放、±10° 旋转和上述颜色变化；再以 15% 概率选择一种成像退化。
- 退化候选：3×3 高斯模糊（σ=0.1–0.7）、JPEG 质量 75–95，或高斯噪声 σ=3/255。最后一种相当于 8 位像素大约 3 个灰度级的标准差。每次至多抽一种退化，避免强烈叠加后掩盖病斑。

这些是待比较的轻量起点，本轮第 1、2 组结果支持保留轻增强。第 2 组同时改变小幅几何扰动和成像退化，因此结果说明的是整套增强方案的差别，不能单独归因于噪声。实现复用 TorchVision/Pillow 的标准变换。 [TorchVision 变换说明](https://docs.pytorch.org/vision/stable/transforms.html)

示例图：[原图、轻增强与田间增强对照](../artifacts/experiments/wheat-study/augmentation-preview.png)。

**数据量不需要靠落盘复制补成一样。** 当前训练每个 epoch 遍历全部 4,621 张训练照片。类别不平衡通过损失权重处理，第 5 组另外比较平方根权重：原逆频率权重给稀少类更大的学习权重；开平方会减轻这种放大程度，观察误报和逐类召回的变化。这与抽样重复照片是两种不同操作。

## 3. 运行一组完整训练

本轮机器为 RTX 3060 Laptop 6 GiB，使用 BF16 混合精度，每批 16 张，先冻结骨干 2 个 epoch，再全网微调。原有数据和模型缓存都放 F 盘。

先在同一 PowerShell 窗口指定权重缓存：

```powershell
$env:TORCH_HOME = 'F:\college\AgriVision\.cache\torch'
```

下面是选中 Swin-T 的完整训练命令，**已有运行结果时用于阅读和复现，不要对正在运行或已保存的结果目录重复执行**。每次训练只有实验结果目录不同，数据目录固定为 `data/wheat/prepared`。

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.train --data-root data/wheat/prepared/images --manifest data/wheat/prepared/manifest.csv --labels data/wheat/prepared/labels.json --output artifacts/experiments/wheat-study/06-swin-transformer/wheat --architecture swin_t --device cuda --input-size 224 --resize letterbox --augmentation light --batch-size 16 --lr 0.0001 --freeze-epochs 2 --precision bf16 --epochs 20 --patience 6 --workers 0
```

| 参数 | 作用，以及改哪里 |
| --- | --- |
| `--architecture swin_t` | 选择模型；构建代码在 `model.py` |
| `--input-size 224` | 输入 RGB 方图边长；`letterbox` 保持原图比例并补边 |
| `--augmentation light` | 选择增强方案；具体强度在 `augmentation.py` |
| `--batch-size 16` | 每次更新读 16 张；本轮每个 epoch 共 289 次参数更新 |
| `--lr 0.0001` | AdamW 初始学习率，之后按余弦调度降低 |
| `--freeze-epochs 2` | 前两轮适配八类分类头，随后训练整个网络 |
| `--precision bf16` | 当前显卡支持的混合精度；较老显卡可改 `fp32` 或 `amp` |
| `--epochs 20 --patience 6` | 最多 20 轮；验证 Macro-F1 连续 6 轮未改善则早停 |
| `--grad-clip 1` | 默认梯度裁剪阈值，限制单次更新过大；记录裁剪前范数供检查 |
| `--class-weight-power 1` | 默认逆频率类别权重；第 5 组比较 `0.5` |
| `--freeze-bn` | 可选，固定 BatchNorm 运行统计；本轮 EfficientNetV2 使用它 |
| `--workers 0` | 当前 Python 进程读图，便于 Windows 本机调试 |
| `--output` | 结果目录；末尾 `wheat` 与 API 按作物加载的目录结构对应 |

只查看所有可选参数，不会开始训练：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.train --help
```

## 4. 查看每轮训练结果

```powershell
explorer F:\college\AgriVision\artifacts\experiments\wheat-study
```

每个实验的 `wheat` 子目录包含：

| 产物 | 阅读方法 |
| --- | --- |
| `training-curves.png` | 训练/验证 loss 和准确率曲线，每个 epoch 更新 |
| `training.json` | 逐轮 loss、准确率、Macro-F1、混淆矩阵、耗时、学习率 |
| `weights.pt` | 验证 Macro-F1 最佳的参数 |
| `last-weights.pt` | 最后一轮参数，用于分析训练后期异常 |
| `metadata.json` | 架构、类别、尺寸规则、增强、最佳轮次、配置、数据摘要和代码提交 |
| `predictions-val.csv` / `predictions-test.csv` | 每张图的真实类别、预测、分数、采集组和来源，方便定位错图 |
| `confusion-val.png` / `confusion-test.png` | 左图是张数，右图是按真实类别归一化的召回 |
| `evaluation-val.json` / `evaluation-test.json` | 总体、逐类、按来源和阈值筛选后的指标 |

`train_images_seen=4621` 表示这一轮完整遍历了训练集。2026-11-27 维护后，Swin/ConvNeXt/DINO 也会处理不足一整批的最后一张照片；旧代码统一跳过单张尾批，旧报告保留实际读取数，不事后改写。只有训练态 BatchNorm 仍需要跳过单张尾批，冻结骨干或固定 BN 时不跳过。`max_gradient_norm` 是裁剪前最大梯度范数，结合 loss 与学习率判断更新是否异常。最佳轮次保存在 `metadata.json` 的 `validation.epoch`。

## 5. 校准、测试和单图推理

训练完成后，先在验证集调温度和结果阈值。以下以选中模型目录说明；查看其他实验时只替换 `--bundle` 后的目录。温度校准不改变第一候选排序，用于调整分数和给出明确结果的覆盖率。

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.calibrate --bundle artifacts/experiments/wheat-study/06-swin-transformer/wheat --data-root data/wheat/prepared/images --manifest data/wheat/prepared/manifest.csv --device cuda
```

生成 853 张留出测试照片的完整报告和混淆矩阵：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.experiment_report --bundle artifacts/experiments/wheat-study/06-swin-transformer/wheat --data-root data/wheat/prepared/images --manifest data/wheat/prepared/manifest.csv --split test --device cuda
```

把下面的照片路径换成自己的实际路径，运行一次单张推理。用 CPU 时将末尾 `cuda` 改成 `cpu`：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.inference --bundle artifacts/experiments/wheat-study/06-swin-transformer/wheat --image "F:\photos\wheat-sample.jpg" --device cuda
```

验证集用于模型和方法选择，测试集用于报告最终表现。七组中的后两种架构在查看前五组测试分数之前已确定，仍只按验证 Macro-F1 选择。已重复查看过的测试集不能替代未来新田块、新季节照片的独立验证。

## 6. 读代码的顺序

| 想理解什么 | 文件与入口 |
| --- | --- |
| 筛选表如何生成工作集 | [wheat_review.py](../ml/agrivision_ml/preprocessing/wheat_review.py) 的 `build_dataset()` |
| 校正方向、等比缩图 | [images.py](../ml/agrivision_ml/preprocessing/images.py) |
| 查重、采集组和划分 | [manifest.py](../ml/agrivision_ml/preprocessing/manifest.py)、[groups.py](../ml/agrivision_ml/preprocessing/groups.py)、[splits.py](../ml/agrivision_ml/preprocessing/splits.py) |
| 模型架构、分类头替换 | [model.py](../ml/agrivision_ml/model.py) 的 `build_model()`、`classification_head()` |
| 尺寸与在线增强 | [augmentation.py](../ml/agrivision_ml/augmentation.py) |
| 读图、反向传播、冻结、早停 | [train.py](../ml/agrivision_ml/train.py) 的 `Images` 和 `train()` |
| loss/acc 曲线 | [training_curves.py](../ml/agrivision_ml/training_curves.py) |
| 分数校准 | [calibrate.py](../ml/agrivision_ml/calibrate.py) |
| 逐图评估、来源统计和混淆矩阵 | [experiment_report.py](../ml/agrivision_ml/experiment_report.py) |
| 部署共用的读权重与推理 | [inference.py](../ml/agrivision_ml/inference.py) 的 `Predictor` |
| API 的按作物缓存与识别 | [models.py](../services/api/app/models.py) 的 `ModelRegistry` |

Python 版本、训练依赖和缓存设置分别见 [版本文件](../.python-version)、[requirements-ml.txt](../requirements-ml.txt)、[uv.toml](../uv.toml)。修改增强或模型构建前，先看对应文件的中文注释；训练主循环负责调用这些独立模块。

## 7. 本轮七组实验与历史问题

原 MobileNetV4-Conv-Small 是约 250 万参数的 CNN，八类训练最佳第 8 轮验证准确率 85.93%、Macro-F1 82.56%。随后 loss 波动并升高，第 13 轮验证准确率 69.93%、loss 19.762。小批次 BatchNorm、解冻后更新幅度和难例分数均值得检查；历史末轮没有留权重，不能认定只有一个原因。已保存的第 8 轮复评为 843/981 正确。BN 统计重估对照只小幅改变准确率，也不足以解释全部下降。

本轮改善输入几何、较低学习率、梯度裁剪、保留末轮权重，并比较以下成熟网络。每组从 ImageNet 权重重新开始，种子 42，每批 16 张，最多 20 个完整 epoch。所有结果统一放在 `artifacts/experiments/wheat-study`。

| 实验目录 | 架构或变化 | 要回答的问题 |
| --- | --- | --- |
| `01-convnext-light` | ConvNeXt-Tiny，224，轻增强 | 中等规模卷积模型基线 |
| `02-convnext-field` | 同一模型和尺寸，田间增强 | 轻微成像退化与空间扰动是否有收益 |
| `03-efficientnetv2` | EfficientNetV2-S，固定 BN 统计 | 比较另一种 CNN，采用前两组较好的增强 |
| `04-resolution320` | 前三组较好架构，尺寸提高到 320 | 小病斑细节是否受益 |
| `05-weight-balance` | 前四组较好方案，类别权重开平方 | 减弱稀少类损失权重是否改善混淆 |
| `06-swin-transformer` | Swin-T，224 | 比较窗口注意力 Transformer |
| `07-convnext-small` | ConvNeXt-Small，224 | 更大一级卷积模型是否有收益 |

第 6、7 组沿用前两组中较好的增强。`study.json` 记录每组完整训练命令、调整理由和实际参数；`summary.json` 记录结果和验证集选中的模型。七组结果均已写全，具体命令以 `study.json` 为准。

ConvNeXt 使用卷积与 LayerNorm，Swin 使用分层窗口自注意力；两者不依赖普通 BatchNorm 的跨批运行统计。EfficientNetV2 由 Fused-MBConv 和 MBConv 组成，仍是 CNN。参数规模需与数据、预训练和正则化一起比较，并非越大必然越准确。 [ConvNeXt · CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html) · [EfficientNetV2 · ICML 2021](https://proceedings.mlr.press/v139/tan21a.html) · [Swin-T 官方实现与论文入口](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.swin_t.html)

### 7.1 已完成的结果

七组实验全部结束，共 136 个完整 epoch；每轮读取 4,621 张训练图、实际更新 289 次。前六组各 20 轮，第七组验证 Macro-F1 连续六轮未改善，在第 16 轮早停。始终使用原来的 03 清单，未复制新数据集。

按预定的验证 Macro-F1 选择 **06-swin-transformer：Swin-T，224 输入，轻增强，逆频率损失权重**。它是分层窗口注意力 Transformer，约 2,753 万参数。验证准确率 98.37%、Macro-F1 97.71%；留出测试 844/853 正确，准确率 98.94%、Macro-F1 98.90%。

| 实验 | 实际 / 最佳 epoch | 验证准确率 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 | 明确结果覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-convnext-light | 20 / 17 | 97.66% | 96.98% | 98.94% | 98.90% | 99.41% |
| 02-convnext-field | 20 / 18 | 97.66% | 96.52% | 98.36% | 98.17% | 98.48% |
| 03-efficientnetv2 | 20 / 18 | 96.43% | 95.33% | 97.66% | 97.25% | 37.87% |
| 04-resolution320 | 20 / 16 | 98.37% | 97.69% | 98.94% | 98.75% | 99.41% |
| 05-weight-balance | 20 / 19 | 97.96% | 97.21% | 98.94% | 98.82% | 99.77% |
| 06-swin-transformer | 20 / 17 | 98.37% | 97.71% | 98.94% | 98.90% | 99.77% |
| 07-convnext-small | 16 / 10 | 97.25% | 96.42% | 97.66% | 97.44% | 98.48% |

第 6 组与第 4 组验证 Macro-F1 只差约 **0.02 个百分点**，两者测试准确率相同。这是一次固定划分、种子 42 的开发比较，不能解释为统计上已证明 Swin 普遍优于 ConvNeXt。第 1、4、5、6 组测试准确率同为 98.94%，具体错图和各类表现不同。

选择记录：前五组训练结束时先按验证集选中第 4 组；加入预先确定的第 6、7 组后仍按验证 Macro-F1 选择。第 1 组为了提早接通本地 API，提前做过留出测试；后续训练参数选择只读取验证结果。当前测试集已经查看过，下一轮外部泛化验收应另留新田块、新季节的独立照片。

### 7.2 容量与 CPU 成本

| 实验 | 架构 | 八类参数量 | 输入 | 训练分钟 | CPU 中位 / P95 毫秒 |
| --- | --- | ---: | ---: | ---: | ---: |
| 01 | convnext_tiny | 27,826,280 | 224 | 28.8 | 63.1 / 75.5 |
| 02 | convnext_tiny | 27,826,280 | 224 | 29.4 | 71.3 / 102.0 |
| 03 | efficientnet_v2_s | 20,187,736 | 224 | 28.9 | 63.1 / 72.9 |
| 04 | convnext_tiny | 27,826,280 | 320 | 33.6 | 116.8 / 128.7 |
| 05 | convnext_tiny | 27,826,280 | 320 | 33.7 | 113.9 / 127.3 |
| 06 | swin_t | 27,525,506 | 224 | 26.6 | 70.9 / 78.2 |
| 07 | convnext_small | 49,460,840 | 224 | 23.2 | 111.7 / 125.8 |

训练设备为 RTX 3060 Laptop 6 GiB，BF16；分钟数是逐 epoch 计时之和，不包含首次下载、初始化与独立评估。CPU 为 Ryzen 9 5900HX，PyTorch 2.7.1，固定 4 线程。各模型预热 8 次后，使用每类前两张测试照片轮换进行 80 次串行单图推理，包含读图、预处理和网络前向，不包含 HTTP、数据库和首次加载。训练已全部结束后才测量。相同架构也会有系统负载与缓存波动，以上不是并发吞吐测试。

最终 Swin-T 权重约 105 MiB；本机 API 热身后的进程工作集约 707 MiB、私有内存约 1,487 MiB。这些是 Windows 本机观测，不能直接当作云 Linux 实例用量。先在现有云机部署一个模型进程，测实际延迟、内存和并发；多个模型 worker 会各自加载权重。

本轮结论：

- 提高输入细节有收益：ConvNeXt-Tiny 从 224 提到 320，验证 Macro-F1 从 96.98% 到 97.69%，同时 CPU 耗时增加。
- 田间增强方案未胜过轻增强：第 2 组验证 Macro-F1 96.52%。本轮整套扰动没有收益，不能据此认定所有噪声增强都无效。
- 减弱类别权重未胜过原方案：第 5 组验证 Macro-F1 97.21%，保留原逆频率权重。
- 更大模型未带来收益：ConvNeXt-Small 约 4,946 万参数，验证 Macro-F1 96.42%，本轮不选它部署。
- EfficientNetV2-S 在本轮 224 输入和固定 BN 配置下，测试 Top-1 97.66%，但校准后的明确结果覆盖率只有 37.87%。实际使用会频繁要求补拍。该结果不是这个架构充分调参后的性能上限。

### 7.3 曲线、逐类表现与错例

![七组 loss 和准确率曲线](../artifacts/experiments/wheat-study/experiment-comparison.png)

| 实验 | 训练曲线 | 验证混淆矩阵 | 测试混淆矩阵 |
| --- | --- | --- | --- |
| 01 | [loss / acc](../artifacts/experiments/wheat-study/01-convnext-light/wheat/training-curves.png) | [验证](../artifacts/experiments/wheat-study/01-convnext-light/wheat/confusion-val.png) | [测试](../artifacts/experiments/wheat-study/01-convnext-light/wheat/confusion-test.png) |
| 02 | [loss / acc](../artifacts/experiments/wheat-study/02-convnext-field/wheat/training-curves.png) | [验证](../artifacts/experiments/wheat-study/02-convnext-field/wheat/confusion-val.png) | [测试](../artifacts/experiments/wheat-study/02-convnext-field/wheat/confusion-test.png) |
| 03 | [loss / acc](../artifacts/experiments/wheat-study/03-efficientnetv2/wheat/training-curves.png) | [验证](../artifacts/experiments/wheat-study/03-efficientnetv2/wheat/confusion-val.png) | [测试](../artifacts/experiments/wheat-study/03-efficientnetv2/wheat/confusion-test.png) |
| 04 | [loss / acc](../artifacts/experiments/wheat-study/04-resolution320/wheat/training-curves.png) | [验证](../artifacts/experiments/wheat-study/04-resolution320/wheat/confusion-val.png) | [测试](../artifacts/experiments/wheat-study/04-resolution320/wheat/confusion-test.png) |
| 05 | [loss / acc](../artifacts/experiments/wheat-study/05-weight-balance/wheat/training-curves.png) | [验证](../artifacts/experiments/wheat-study/05-weight-balance/wheat/confusion-val.png) | [测试](../artifacts/experiments/wheat-study/05-weight-balance/wheat/confusion-test.png) |
| 06 | [loss / acc](../artifacts/experiments/wheat-study/06-swin-transformer/wheat/training-curves.png) | [验证](../artifacts/experiments/wheat-study/06-swin-transformer/wheat/confusion-val.png) | [测试](../artifacts/experiments/wheat-study/06-swin-transformer/wheat/confusion-test.png) |
| 07 | [loss / acc](../artifacts/experiments/wheat-study/07-convnext-small/wheat/training-curves.png) | [验证](../artifacts/experiments/wheat-study/07-convnext-small/wheat/confusion-val.png) | [测试](../artifacts/experiments/wheat-study/07-convnext-small/wheat/confusion-test.png) |

本轮没有重现历史训练后期 loss 升到 19.762 的现象。训练准确率接近 100%，验证与测试仍有错误，不能因此宣布消除了过拟合。历史对照同时更换了架构、输入处理、学习率、批量与数值训练设置，不能把改善全部归因于某一个因素。

曲线里的 loss 是带类别权重和 0.03 标签平滑的交叉熵，不会因为准确率达到 100% 就降到 0。评估 JSON 中的 nll 是未加类别权重、未作标签平滑的普通交叉熵，数值不能直接混用。温度校准用于分数和门限，不改变最高分的类别。

最终模型的完整测试召回：

| 类别 | 测试照片 | 正确 | 召回率 |
| --- | ---: | ---: | ---: |
| 小麦条锈病 | 98 | 97 | 98.98% |
| 小麦叶锈病 | 80 | 79 | 98.75% |
| 小麦白粉病 | 121 | 119 | 98.35% |
| 小麦赤霉病 | 214 | 214 | 100.00% |
| 小麦颖枯病 | 58 | 57 | 98.28% |
| 小麦黄矮病 | 56 | 56 | 100.00% |
| 未发现已支持病害的明显特征 | 174 | 170 | 97.70% |
| 小麦壳针孢叶枯病 | 52 | 52 | 100.00% |

| 测试来源 | 张数 | 准确率 |
| --- | ---: | ---: |
| mswdd2022 | 149 | 100.00% |
| henan-yuanyang-15621359 | 547 | 99.45% |
| jic-7307816 | 157 | 96.18% |

测试共 9 张分类错误，主要涉及健康参考与病害、白粉病与颖枯病等混淆。校准温度 0.85、最高分门限 0.65、分差门限 0.25；测试接受 851/853 张，接受部分正确率 98.94%。高分仍可能错判，页面已说明分数不代表确诊概率。

验证集错图 16 张、来自 9 个采集组，已输出本机的 `validation-errors.png` 和 `predictions-val.csv`，可回到原图逐张复核。其中采集组 **7e868779e02c6e113d4d** 的两张近似麦穗图分别标为颖枯病与健康参考，是需优先核对的候选标签问题。两张都在验证集，没有因此跨到训练集；本轮没有根据模型预测擅自改标签。

下一步优先复核错图与组内标签，再补不同地区、季节、拍摄设备和模型未覆盖的病害/非小麦照片。颖枯病、黄矮病和壳针孢叶枯病当前各自只有一个数据来源；同来源留出分数不能代表跨来源识别。数据调整后统一更新当前工作集和清单，不为每个训练版本复制数据。

### 7.4 本地接口与网页验证

本机已加载选中的 Swin-T，模型版本 `20261125-202036`，使用 CPU。网页地址：`http://127.0.0.1:8000/?mode=live`。

- 各类各取第一张留出图，API 输出与直接推理 8/8 一致；其中 7/8 符合数据标签，一张白粉病图误判为颖枯病。这是已知模型错例，计入全量测试，不将接口测试当作独立准确率估计。
- 访客可以识别，继续 AI 对话必须登录。补充灰色质检控制图后，接口保留原照片证据，并对不合格图提示重拍。
- 实际通过网页文件选择器上传赤霉病与颖枯病照片，显示相应结果。缺少资料卡的颖枯病仍可识别，只给已有的通用观察提示。
- 检查 1440×900 桌面和 390×844 手机网页布局，结果弹窗可关闭、正文内部滚动、底部操作可达。点击继续对话弹出登录，取消登录返回同一条识别记录；浏览器错误日志为 0。
- 本轮联调未发送付费 DeepSeek 请求，也未把浏览器模拟尺寸称为微信真机验收。API 实测记录在本机 `api-final.json`、`http-final.json`，截图为 `web-final-desktop.png`、`web-final-mobile.png`。

### 7.5 提交检查

已检查 Git 管理的文本与相关 WeChat 测试历史。测试里原有具体格式的 AppID 和 provider token 是假测试值，现已换成明确的 test-only 占位文本；当前提交检查未发现真实密钥。真实本机设置继续放在忽略的 `.env`、`.env.wechat.local` 和 `secrets` 中。配置字段名和空白示例保留，实际值由本机注入。

已有 WeChat 构建测试新增公开文件检查，发现具体 AppID、常见凭据格式、私钥头或被跟踪的本地配置目录时失败，错误只打印位置和类型。旧历史中的假测试值未重写历史。本轮最终回归：前端 59 项通过，模型/评估与 API 注册 18 项通过；公开文件检查包含在前端测试中。实验表格、曲线和汇总指标跟随代码提交；原始照片、权重、本地环境和浏览器运行记录留在本机。


## 8. 接入本地 API 与后续部署

选中的包已标记为内部测试。重新部署时，可用下列命令检查原清单的留出结果，并单独保存启用报告：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.evaluate --bundle artifacts/experiments/wheat-study/06-swin-transformer/wheat --data-root data/wheat/prepared/images --manifest data/wheat/prepared/manifest.csv --device cpu --activate-experimental --report-name activation
```

内部测试不代表完成独立田间验证。本机 `.env` 已设置为：

- `AGRIVISION_MODEL_DIR=artifacts/models`：统一的部署目录，当前包含小麦与花生；实验结果仍保留在各自实验目录。
- `AGRIVISION_DEVICE=cpu`：本机常驻 CPU 推理，也可切换为 `cuda`。
- `AGRIVISION_ALLOW_EXPERIMENTAL_MODELS=1`：允许本地加载该内部测试模型。

Git 中保存代码、指标与曲线，模型权重不随仓库提交。云端克隆代码后，还需另外上传所选目录的 weights.pt 和 metadata.json，并配置模型目录；云端推理不需要整份训练图片。

模型标签以模型包为准；知识卡按病害 ID 独立查找。某一类资料尚未补齐时仍能返回识别候选，并给出通用的补拍/记录建议；不会凭空生成具体药名和剂量。

构建网页后启动已有本地服务：

```powershell
npm run build
```

```powershell
.\scripts\Start.ps1
```

网页打开 `http://127.0.0.1:8000`，接口文档为 `http://127.0.0.1:8000/docs`。`GET /api/meta` 应显示当前小麦模型的八个类别和新版本。前端上传照片到 `POST /api/cases`，后端加载并缓存模型、执行质检和推理，再返回候选、分数、版本与资料。照片识别不调用 DeepSeek；登录后的对话是独立链路。

复测 CPU 性能（独立入口 [benchmark.py](../ml/agrivision_ml/benchmark.py)，输出模型目录下的 `benchmark-cpu.json`）：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.benchmark --bundle artifacts/experiments/wheat-study/06-swin-transformer/wheat --data-root data/wheat/prepared/images --manifest data/wheat/prepared/manifest.csv --device cpu --threads 4 --repeats 80 --warmup 8
```

停止本机服务：

```powershell
.\scripts\Stop.ps1
```

更详细的前后端开发方式见 [本地联调](development.md#本地联调)。先把本机识别与网页功能测通，再在云服务器测真实延迟、CPU、内存和并发。本机 CPU 线程测试不能直接保证某个云 vCPU 套餐的速度。需要降低成本时，再用选定大模型对比 ONNX、量化或蒸馏，并重新检查准确率、逐类召回和延迟。 [ONNX Runtime 量化](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)


## 9. 多作物目录与分组交叉验证（2026-11-27）

数据按作物归档。`data/wheat/prepared` 是原 `wheat-leaf-spike-03`，只是移动，并未重新预处理或增加图片。清单哈希仍为 `a60c37cc8378d0916983e360689332006ef2a2e99cd0ad16b94fc7774c701383`。历史实验的 metadata 和 commands 保留当时路径；现在重跑命令使用本节路径。

| 目录 | 用途 |
| --- | --- |
| `data/<作物>/sources/<来源>` | 原始发布文件、许可和采集信息，保留原图 |
| `data/<作物>/review` | 筛选表、审计统计、待核对项目 |
| `data/<作物>/prepared` | 唯一的当前工作集；训练和各折都引用它 |
| `data/wheat/reference` | 国内原阳/陕西基线，现有筛选表仍引用其中照片，不可当无用文件删除 |
| `data/wheat/archive` | 原有叶片版和混合版归档，不参与当前训练；没有新复制图片 |
| `artifacts/experiments/<实验>` | 清单、权重、曲线、逐图预测等结果；编号只用于实验，不再编号复制数据 |

交叉验证回答“换一批采集组以后，这种方法是否仍然好用”。**它主要用于评估和选择方案，不等于给一个模型额外训练五次。** 五折各自从 ImageNet 权重重新训练；选出方案后再训练一个部署模型。五个模型集成会额外占用推理内存，本次不默认集成。

本轮先比较已有验证较好的 **Swin-T 224** 和 **ConvNeXt-Tiny 320**，比较的是完整方案，尺寸也不同。复用 sklearn 的 `StratifiedGroupKFold`，尽量平衡类别并保证采集/重复组完整。分组较大时每折张数不会完全相等，不能为凑数量拆散组。 [官方分组分层说明](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

流程是：原训练+验证 5,602 张 → 五个外层折；每次取四折作为训练池，再在这个池内划出约 20% 的组作早停/校准验证。余下一折只做这次的外层评估。原测试 853 张完全排除在交叉验证之外。同一张开发图恰好被外层评估一次。该机制是固定内层验证的分组交叉验证，并非完整嵌套超参数搜索。

先运行下面这条，**只生成 CSV 清单并检查组隔离，不训练、不复制照片**：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.cross_validation --data-root data/wheat/prepared/images --manifest data/wheat/prepared/manifest.csv --labels data/wheat/prepared/labels.json --group-links data/wheat/review/confirmed-group-links.csv --output artifacts/experiments/wheat-cv
```

确认 `folds.json` 的类别数量后，加 `--run` 才会实际串行运行两种方案、每种五折。每折最多 20 个完整 epoch，内层验证 Macro-F1 连续 6 轮不改善会早停：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.cross_validation --data-root data/wheat/prepared/images --manifest data/wheat/prepared/manifest.csv --labels data/wheat/prepared/labels.json --group-links data/wheat/review/confirmed-group-links.csv --output artifacts/experiments/wheat-cv --run
```

该命令进入现有 `train.py`，增强仍在每批读图时进行，随后调用 `calibrate.py` 和 `experiment_report.py`。不是再写一套训练实现。训练日志在 `<架构>/fold-<折号>/run.log`，曲线、权重和混淆矩阵在其 `bundle` 中；`commands.json` 可看到实际调用的每条命令。`summary.json` 随已完成的折更新，报告完成折数、平均 Macro-F1、折间标准差和汇总混淆矩阵。未跑齐五折时不能当作五折结果。

每折评估文件沿用 `evaluation-test.json` 的文件名，但这里的 test 指该折的外层留出部分，**并非原来的 853 张测试集，也不是独立田间实测**。这些包带 `development_only=true`，不会被后端误当成部署模型。训练完整退出后写入 training-complete.json。校准/报告中断可以复跑原命令接续；训练中途停止则提示核对，不把半成品当作训练已完成。方案、清单或源码改变后不能混用旧结果。

运行前从 `requirements-ml.txt` 使用现有环境安装新增 sklearn 依赖即可，无须创建另一个环境：

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-ml.txt
```

阅读源码从 [cross_validation.py](../ml/agrivision_ml/cross_validation.py) 的 `make_folds`、`prepare`、`run` 开始。需要修改最大轮数可加 `--epochs`；需要比较增强可用 `--augmentation field`，用另一个明确命名的**实验结果目录**，不要复制数据。保持相同折划分比较才有意义。

本轮额外逐张复核了 3 对相似图候选：2 对是同一叶片的不同照片，写入 `data/wheat/review/confirmed-group-links.csv`，交叉验证前合组；另 1 对是病叶与健康麦穗，属于哈希误报，不合并。原工作清单和七组历史结果没有改写。已修复近重复索引的 4 段候选漏检问题，新预处理使用 7 段覆盖 6 位距离阈值；感知相似仍不等于标注正确。

### 9.1 已完成的交叉验证结果

本表只写完整结束的方案，执行中的折不拼成最终成绩。外层合计 5,602 张开发图，每张恰好评估一次；原 853 张测试图未参与这些折。

| 方案 | 完成折数 | 折平均准确率 | 折平均 Macro-F1 | Macro-F1 折间标准差 | 汇总逐图准确率 / Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-T，224，轻增强，20 epoch 上限 | 5/5 | 97.49% | 96.87% | 1.36 个百分点 | 97.50% / 97.00% |

| ConvNeXt-Tiny，320，轻增强，20 epoch 上限 | 5/5 | 97.59% | 97.14% | 0.96 个百分点 | 97.59% / 97.20% |

两种方案均完整结束。ConvNeXt 折均 Macro-F1 高约 0.27 个百分点，差异小，且包含输入尺寸差异，不能单独归因为网络架构。当前不据此仓促替换线上 Swin；先核对各类错例与手机反馈，再决定最终部署模型。

汇总错例中仍有健康麦穗与颖枯病、叶片锈病与斑点病混淆。已将前四折 36 张高置信度错例整理为本机 `.cache/vision-review/wheat-cv-errors.jpg`，原图位置在同名 JSON；它是复核入口，不是改标签依据。内部成绩不等于新地区手机照片的实际准确率。

### 9.2 手机反馈：覆盖范围之外仍可能高分

2026-11-27 从用户内测记录取回 9 张照片做两版模型对照，只保存在本机 `.cache/vision-review/user-feedback`，没有写入训练集，也没有把未核验病名当成真值。逐图候选、原始 logits、校准分数、实际阈值和文件哈希在 `model-comparison.json`。

两张带明显屏幕纹理的茎/叶鞘照片，旧五类 EfficientNet 都输出 `wheat_other` 并拒识；现行八类 Swin 分别以 99.27%、98.04% 输出白粉病并通过阈值。未校准分数也已达 98.02%、95.53%，不能把问题简单归因于温度校准或用提高阈值掩盖。八类闭集没有覆盖秆锈病等类别，也没有训练覆盖外拒识类；新模型内部准确率高，不代表在其他器官和屏幕翻拍上可靠。

旧 `other` 审计又发现 120 张来源文件与当前壳针孢叶枯病正样本完全一致，原赤霉病候选也已属于新模型支持范围；抽样还见非小麦图、水印与拼图。因此没有可以直接整批复用的负样本。后续单列覆盖外/非目标图片的验收，先核对负样本来源及已有 `other` 标签内容，不能把已扩展支持的病害误标成负样本，也不直接用旧模型给新模型做拒识门控。当前反馈图只用于定位问题；若之后用于开发，最终验收需另留独立照片。

拒识对照优先复用成熟方法，而不是只增加任意阈值：[ViM（CVPR 2022）](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_ViM_Out-of-Distribution_With_Virtual-Logit_Matching_CVPR_2022_paper.html)结合分类输出与特征主子空间残差，[ReAct（NeurIPS 2021）](https://proceedings.neurips.cc/paper/2021/hash/01894d6f048493d2cacde3c579c315a3-Abstract.html)调整激活以改善覆盖外检测。它们是后续候选对照，尚未在本项目验证；需要独立的覆盖内/覆盖外照片分别报告误拒和漏拒，不能拿论文中的 ImageNet 指标作为小麦上线成绩。

### 9.3 真实上传预处理一致性

用同一个八类 Swin-T 对 853 张原 test 做了全量 CPU 复核，并通过 API 的实际 `prepare_image` 再处理一次后推理。原保存预测、CPU 原图、API JPEG90 工作图的 top-1 均为 844/853 正确，准确率 98.9449%、Macro-F1 98.8955%；新增类别改变 0 张，质量/解码拒绝 0 张。原来的 9 张误判仍然存在。

分数不完全相同：固定阈值下接收数从 851 变为 853，新增两张都正确；一张叶锈病的最高分从 0.486752 变为 0.912303，说明再压缩会影响校准。这里没有按 test 调阈值或图像质量参数。后续需在原 val 按真实上传流程校准，然后独立报告测试效果。

这些工作图已是 RGB JPEG、无 EXIF 方向、长边不超过 1024，因此本次主要比较 JPEG 再压缩；没有覆盖手机原图旋转、API 2400 长边缩放或田间来源差异。逐图记录在 `.cache/vision-review/upload-parity.csv`，汇总及哈希在同名 `.json`；未保存一套转换后的图片。

## 10. 玉米与花生：从来源到训练（2026-11-27）

仍在项目根目录 `F:\college\AgriVision` 的 PowerShell 中运行，使用同一个 `.venv`。本节所有输出都是固定路径；当前已经完成的下载和预处理不需要重复运行。

### 10.1 查看原始来源和筛选表

原始来源配置在 `configs/datasets/maize-peanut.json`，类别中文名在 `configs/labels/maize.json` 和 `peanut.json`。原图只有一份，位于 `data/<作物>/sources`。执行下面的命令重新检查已有原图，更新数量、尺寸、重复、来源和标签审计；不做增强、不训练：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.source_collection --audit
```

下载缺失的 Mendeley 原始文件用下面命令。程序按配置中的来源、许可和文件校验值保存，已校验的文件会复用：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.source_collection --download
```

PlantVillage 彩色玉米四类使用单独的作者数据入口；不下载灰度、去背景副本：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.plantvillage_source
```

以下两条把来源审计整理为可编辑的 `data/<作物>/review/disease-review.csv`，并打印统计。**只检查，不生成工作图**。人工筛选时修改 `decision` 为 `keep`、`drop` 或留空，CSV 用 UTF-8 保存：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.crop_review --crop maize --check
```

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.crop_review --crop peanut --check
```

`review_basis=source_labels_internal_experiment` 表示本轮明确接受原作者标签做内部实验，**不是已逐张人工审核**。来源被标为 hold、无可靠病名、已有增强却无母图关系的照片不会被此开关放入训练；人工 drop 也会保留。当前尚无完整同叶/同株 ID，近重复分组不能补造这些采集信息。

### 10.2 预处理：当前已经完成

| 工作集 | 来源与范围 | 工作图 / 近重复组 | train / val / test |
| --- | --- | --- | --- |
| `data/maize/prepared` | PlantVillage：大斑、普通锈、灰斑、健康四类 | 3,704 / 3,655 | 2,587 / 553 / 564 |
| `data/peanut/prepared` | x6x5jkk873 v2：叶斑病类、链格孢叶斑、锈病、健康四类 | 1,600 / 1,291 | 1,123 / 237 / 240 |

玉米输入 3,852 张，其中 148 张落在 15 个近重复跨标签冲突组，已暂缓并保留原图；这不是人工确认其中哪张错标。花生输入已做精确像素去重，工作图仍为 1,600 张。玉米主要 256×256，花生工作图为 1024×769；预处理保留长宽比，不在这一步拉伸成方形。训练/推理再使用同样的等比例缩放与补边到模型输入大小。

下面记录的是**首次生成工作集时实际使用的命令**，供读源码和重新准备时参考。现在 prepared 已存在，直接重跑会提示已存在，避免覆盖正在训练的数据。要调整数据，先改同一份筛选表并核对统计，在没有实验读取时再明确替换这份工作集，不新增 01/02 目录：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.crop_review --crop maize --source plantvillage-maize-color --accept-source-labels --output data/maize/prepared
```

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.crop_review --crop peanut --source mendeley-x6x5jkk873-v2 --accept-source-labels --output data/peanut/prepared
```

入口是 `preprocessing/crop_review.py`，复用 `wheat_review.build_dataset`：解码、方向校正、RGB/JPEG 工作图、去重分组、按组划分，最后写 `manifest.csv`、`sources.csv`、`labels.json`、`manifest.report.json`。这一步**没有做随机数据增强**。

本轮玉米没有把厄瓜多尔小斑病直接拼成第五类：那样可能让模型靠不同来源的背景区分病种。厄瓜多尔图保留为另一个待核来源；南非田间图单独用于外测设计，不混入训练。花生锈病只有 120 张，早晚叶斑也没有分开，仍需继续补足来源和可靠标签。

### 10.3 交叉验证与在线增强

先生成五折 CSV，不复制照片、不训练：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.cross_validation --data-root data/maize/prepared/images --manifest data/maize/prepared/manifest.csv --labels data/maize/prepared/labels.json --output artifacts/experiments/maize-cv
```

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.cross_validation --data-root data/peanut/prepared/images --manifest data/peanut/prepared/manifest.csv --labels data/peanut/prepared/labels.json --output artifacts/experiments/peanut-cv
```

加 `--run` 才开始训练。小麦十个开发折、玉米和花生合计二十个开发折、作物种类三项完整微调均已结束。新实验仍按 GPU 串行队列运行，不并发启动多份训练。以下是复现完整训练的命令，已完成的玉米实验不必重跑：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.cross_validation --data-root data/maize/prepared/images --manifest data/maize/prepared/manifest.csv --labels data/maize/prepared/labels.json --output artifacts/experiments/maize-cv --run
```

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.cross_validation --data-root data/peanut/prepared/images --manifest data/peanut/prepared/manifest.csv --labels data/peanut/prepared/labels.json --output artifacts/experiments/peanut-cv --run
```

默认比较 Swin-T 224 与 ConvNeXt-Tiny 320，每方案五折、每折最多 20 epoch。`augmentation.py` 在 `train.py` 每批读取时随机变换，增强图只在内存中使用，不另存一批照片。验证、校准和外层评估不做随机增强。少数类当前用损失权重调整，不声称通过生成图片增加了独立样本数量。

玉米/花生这些折只保证已知近重复组隔离，是**来源内部的模型对照**；没有真实植株 ID，不能称为跨植株、跨田块或国内田间验证。部署前还需看独立来源、混淆类别和手机真图结果。最终指标继续汇总在本文件，不另建多个实验 Markdown。


玉米完整网络微调已完成，以下来自 `artifacts/experiments/maize-cv/summary.json`，每种方案覆盖同一开发池的 3,140 张图，原最终测试 564 张没有进入五折：

| 方案 | 完成折数 | 折平均准确率 | 折平均 Macro-F1 | F1 样本标准差 | 外层合并准确率 / Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-T，224，轻增强，最多 20 epoch | 5/5 | 98.82% | 98.39% | 0.47 个百分点 | 98.82% / 98.39% |
| ConvNeXt-Tiny，320，轻增强，最多 20 epoch | 5/5 | 99.08% | 98.74% | 0.27 个百分点 | 99.08% / 98.74% |

ConvNeXt 的折平均 Macro-F1 高约 0.35 个百分点。合并外层预测中，灰斑病召回从 Swin 的 404/425（95.06%）升到 ConvNeXt 的 411/425（96.71%），剩余 14 张灰斑仍混为大斑。ConvNeXt 的大斑、普通锈病、健康召回分别为 814/828、917/918、969/969。输入大小也不同，结果不能单独归因于架构。

这是 PlantVillage 来源内部对照，没有据此启用玉米接口或把开发折当作部署包。下面的田间诊断仍是需要解决的问题；完整微调的独立来源开发诊断同样未通过，见 10.6。各折日志是 `maize-cv/<架构>/fold-*/run.log`；`bundle/training-curves.png`、`bundle/training.json`、`bundle/evaluation-test.json` 与 `bundle/confusion-test.png` 保存曲线、逐轮记录和外层评估，不增加图片目录。

花生完整网络微调的十个开发折也已完成，来自 `artifacts/experiments/peanut-cv/summary.json`。两种架构覆盖相同 1,360 张开发照片，原最终 test 240 张没有进入五折：

| 方案 | 完成折数 | 折平均准确率 | 折平均 Macro-F1 | F1 样本标准差 | 外层合并准确率 / Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-T，224 | 5/5 | 98.62% | 98.53% | 1.01 个百分点 | 98.60% / 98.49% |
| ConvNeXt-Tiny，320 | 5/5 | 99.26% | 98.59% | 2.16 个百分点 | 99.26% / 98.92% |

按事先规定的折平均 Macro-F1，ConvNeXt 作为后续开发对照代表；花生仅高约 **0.05 个百分点**，且折间波动更大，不能称为显著胜出。ConvNeXt 合并外层召回为叶斑 361/367、锈病 101/101、健康 512/512、链格孢 376/380。第 3 折只有 9 张锈病，虽然全部召回，其他类有 3 张误入锈病，导致该类 F1 为 85.71%；不能只看总体准确率。

所有 20 个玉米/花生折的训练日志、权重、逐轮曲线、混淆图和结果均已检查完整、PNG 可读。它们仍是来源内部的开发比较；花生新增原图外域表现见 10.7。后续固定使用第 1 折作方法诊断，不根据外域表现挑最好的一折，也不把开发折直接发布。

### 10.4 已完成的冻结骨干对照

这四项已经运行结束。骨干使用公开 ImageNet 预训练权重并保持冻结，只学习线性分类头；训练照片有原图和两次轻增强视图。**增强视图不等于新的独立照片，也不是完整网络微调。** C 在内层验证集选择，下表是同一外层第 1 折；各作物原始最终测试集尚未用于选型。

| 作物 | 架构 / 输入边长 | 外层照片数 | 准确率 | Macro-F1 | 内层选出的 C |
| --- | --- | ---: | ---: | ---: | ---: |
| 玉米 | swin_t / 224 | 627 | 96.49% | 95.21% | 1 |
| 玉米 | convnext_tiny / 320 | 627 | 97.29% | 96.24% | 0.1 |
| 花生 | swin_t / 224 | 275 | 96.00% | 95.67% | 1 |
| 花生 | convnext_tiny / 320 | 275 | 97.82% | 98.15% | 1 |

结果和混淆矩阵在 `artifacts/experiments/<作物>-linear-probe/<架构>/fold-1`。这只是来源内部的一折比较，不能替代完整五折、国内田间或手机实测。玉米另用未参与训练的 Pretoria 田间来源做外域诊断，花生已新增 AgML 原始叶片外域诊断，失败结果见 10.7。下一步把端到端微调与这些结果放在同一划分比较，最后再训练、校准部署包；不直接发布开发折模型。

### 10.5 五折冻结特征、最终留出与云端结果（2026-11-27）

两作物的缓存五折已经完整结束。每折的训练/内层验证/外层评估按组隔离；按外层平均 Macro-F1 选择架构，再仅用原始 train 拟合、原始 val 选择 C 并校准，最后各运行一次原始 test。下面不是完整网络微调的结果。

| 作物 | 冻结骨干 | 完成折数 | 折平均准确率 | 折平均 Macro-F1 | F1 标准差 |
| --- | --- | ---: | ---: | ---: | ---: |
| 玉米 | Swin-T 224 | 5 | 97.07% | 96.02% | 1.00 个百分点 |
| 玉米 | ConvNeXt-Tiny 320 | 5 | 97.55% | 96.61% | 0.56 个百分点 |
| 花生 | Swin-T 224 | 5 | 96.69% | 96.88% | 0.88 个百分点 |
| 花生 | ConvNeXt-Tiny 320 | 5 | 97.19% | 97.54% | 1.30 个百分点 |

| 最终候选 | 原始 test | 准确率 / Macro-F1 | 逐类注意事项 | 当前处理 |
| --- | ---: | --- | --- | --- |
| 花生 ConvNeXt-Tiny 320，`20261126-205154` | 240 图 / 194 组 | 97.50% / 97.74% | 链格孢叶斑召回 62/68，91.18%；6 张混为叶斑病类；锈病测试仅 19 张 | 仅单管理员内测；新增外域诊断失败，不能作为对外验收通过 |
| 玉米 ConvNeXt-Tiny 320，`20261126-211334` | 564 图 | 98.58% / 97.99% | 灰斑病召回 71/75，94.67%，与大斑病混淆 | 独立田间诊断失败，保持服务不可用 |

**玉米外域问题必须与内部成绩一起看。** 未参与训练的 Pretoria 单标签田间图 1,090 张上，ConvNeXt 最终包准确率 **40.28%**、Macro-F1 **33.34%**。普通锈病召回 6/107（5.61%）、灰斑 185/618（29.94%）、大斑 70/140（50.00%）、健康 178/225（79.11%）。内部固定阈值仍接收 750 张，其中只有 46.27% 正确；高分误判没有被阈值解决。Swin 第1折冻结头对照同样失败：准确率 43.30%、Macro-F1 35.53%，普通锈病召回 5/107；因划分和输入尺寸不同，不据此宣布某架构优胜。标签映射已检查，不把这份结果解释成类序颠倒，也不据此删掉难图。下一步改善田间训练覆盖并与端到端微调对照；该来源已用于开发诊断，后续不能混入训练后继续称它为独立外测。

结果保存在 `artifacts/experiments/<作物>-linear-probe/grouped-cv`：`summary.json` 是五折汇总，`selection.json` 是原 test 前固定的架构选择，`final-refit/result.json` 和 `predictions-test.csv` 是最终留出结果，`confusion-test.png` 是混淆矩阵。玉米外域报告在 `final-refit/external-pretoria`。线性头不是按 epoch 微调，不伪造 loss 曲线；完整微调的曲线仍在各 `*-cv/<架构>/fold-*` 目录。

花生包约 27.82M 参数，在实际 2 vCPU / 4 GiB 云机 CPU 两线程的串行推理中位 **780 ms**、P95 **818 ms**，进程峰值约 **507 MiB**。两个 HTTPS 入口共 8 次四类样图上传/识别通过，退出后不可再读测试记录。四张样图只是接口兼容性检查，不是新的准确率测试。小麦与花生常驻后 API 服务约 500 MiB，云机可用内存约 2.4 GiB；这不是高并发容量承诺。

最终包保留原始候选元数据；部署副本才标记 `development_ready=true`，仍为 `validated=false`、`field_verified=false`。每个任务只用一份 `artifacts/models/<作物>`，上一版最多保留一个回退目录。程序不会把开发折直接发布。

复现入口是 `ml/agrivision_ml/cached_probe_cv.py`，不是重新整理图片的命令。它复用公开预训练骨干的特征，只在当前折的训练索引上取增强视图。已有运行配置带源码与数据哈希；改代码后不覆盖旧实验记录或假装恢复。两次已完成的实际命令均明确用了 0.95/0.95 验收值，默认值现在也统一为 0.95；历史 recipe 不改写。

外部来源只覆盖模型部分类别时，`external_report.py` 默认会停止；明确用于局部诊断才加 `--allow-partial-labels`。报告列出 `evaluated_labels` 与 `missing_labels`，Macro-F1 只对有真实样本的类别求平均，同时保留完整混淆矩阵、原模型全部输出分数和原拒识阈值。预测到缺少真实样本的模型类别仍计为错误，不删除该输出列后重新归一化，也不能据此宣布缺少类别或整个模型已通过验收。

### 10.6 玉米田间原图方向一致性对照

Pretoria 原图审计发现 380/1,090 张带有 EXIF 旋转指示；原 prepared 已校正方向，但直接读取田间 raw 的评估入口尚未校正。为区分解码问题与场景差异，使用同一个最终 ConvNeXt 包、同样阈值与温度，仅对这 380 张应用已有 `decode_rgb` 再推理；另外 710 张复用经过图像、模型和清单哈希核对的原逐图分数。

修正后准确率 **41.47%**、Macro-F1 **34.39%**，原结果为 40.28% / 33.34%。40 张由错变对，27 张由对变错，100 张首选类别变化。普通锈病仍只有 6/107 正确，高分误判仍有 120 张。因此方向一致性需要修复，但不能把低外域表现都解释成 EXIF；目前仍不启用玉米服务。

对照入口 `ml/agrivision_ml/exif_diagnostic.py` 保留原照片和原报告，结果放在 `artifacts/experiments/maize-linear-probe/grouped-cv/final-refit/external-pretoria-exif`。它没有重新训练、改标签或用外域结果调阈值。20 折队列全部结束后，已统一 `Images` 与 `Predictor` 调用同一 `decode_rgb`，支持八种 EXIF 旋转/镜像。无方向字段的图片保持像素不变；原报告和权重不改写。

**完整网络微调的固定第 1 折外域对照（已完成）。** 根据五折平均 Macro-F1 选 ConvNeXt，固定用第 1 折代表，不按外域选最好折。使用同样 1,090 张 Pretoria 图和维护后的 EXIF 解码，准确率 **53.30%**、Macro-F1 **44.80%**，逐类召回为大斑 89/140（63.57%）、普通锈病 9/107（8.41%）、健康 178/225（79.11%）、灰斑 305/618（49.35%）。

原内层校准的阈值 0.85、分差 0.25、温度 0.85 不变：接受 597/1,090 张（54.77%），接受部分准确率 64.82%，仍有 163 张分数 ≥ 0.9 的误判。相比 EXIF 修正后的冻结基线 41.47% / 34.39% 有提高，但仍不支持启用玉米服务。该完整微调折训练 2,006 张，旧冻结 final 用原 train 2,587 张，训练子集和校准值都不同，不能把差值完全归因于微调。

模型位于 `artifacts/experiments/maize-cv/convnext_tiny/fold-1/bundle`，报告在同级 `external-pretoria`。保留 `development_only=true` 和原权重/元数据，不将该开发折当成最终发布包。下一步需要改善田间训练覆盖、核对症状与主体尺度；继续在同一外域上调整就属于开发，不是新的独立验收。

### 10.7 花生独立原始照片诊断（已完成，不新增训练数据）

本次使用 Mendeley `22p2vcbxfk.3` 的 AgML 官方镜像原始照片，不使用旧 ZIP 中的增强副本。原图 3,058 张全部能解码，均为 1,200 × 800，未带 EXIF 旋转。329 张营养缺乏不映射成健康；另排除 1 张非叶片照片。近重复候选逐对查看后，18 条确认边合为 12 组，每组固定留一张，去掉 16 张重复视角。最终诊断清单为 **2,712 张**：叶斑病类 1,566、锈病 225、健康参考 921。早斑与晚斑映射到模型已有 `peanut_leaf_spot`，原作者细分标签保留；没有链格孢叶斑病真值，不宣称验收了该类。

清单固定在 `data/peanut/evaluation/agml-leaf-supported.csv`，SHA-256 为 `180548b96faf0334e8f58c535800872b2c33637f9a966e4e475d84e79942bba3`。它在模型预测前冻结，没有根据预测删难图或改标签。2,700 张的真实采集身份未知；12 组只是人工确认的视觉重复组，不是作者提供的独立植株编号。原始来源在印度，不把它称为国内田间验收。样图没有明显水印，不等于已逐张人工审查所有原图。

使用与云端花生相同的权重 `20261126-205154`，输入 320 等比例补边，温度 0.6、分数阈值 0.65、分差 0.25 均保持原样。结果如下：

| 真值类别 | 图数 | 正确数 / 召回率 | 主要错误 |
| --- | ---: | --- | --- |
| 叶斑病类（早斑 + 晚斑） | 1,566 | 512 / 32.69% | 703 张误判锈病，335 张误判健康 |
| 锈病 | 225 | 141 / 62.67% | 70 张误判叶斑病类 |
| 健康参考 | 921 | 640 / 69.49% | 151 张误判叶斑病类，117 张误判锈病 |

整体准确率 **47.68%**，有真值的三类 Macro-F1 **45.25%**。保留四个模型输出列；预测到缺少真值的链格孢类仍计为错误，不能删除输出列重算分数。沿用原拒识设置仍接受 2,490/2,712 张（91.81%），接受部分准确率仅 **48.15%**；有 **983 张分数 ≥ 0.9 的误判**。因此调高阈值或引用原同源 test 的 97.50% 都不能解决这里的问题。

报告在 `artifacts/experiments/peanut-linear-probe/grouped-cv/final-refit/external-agml`，包含逐图预测、混淆矩阵、原标签映射、模型和清单哈希。下面是已执行的完整命令，输出已存在时不要重跑覆盖：

```powershell
.\.venv\Scripts\python.exe -B -m ml.agrivision_ml.external_report --bundle artifacts/experiments/peanut-linear-probe/grouped-cv/final-refit/bundle --data-root data/peanut --manifest data/peanut/evaluation/agml-leaf-supported.csv --output artifacts/experiments/peanut-linear-probe/grouped-cv/final-refit/external-agml --threads 2 --batch-size 8 --allow-partial-labels
```

已逐行复核图片路径、原作者标签、合并映射、预测真值和模型输出次序，没有发现错位；报告哈希与实际文件一致。每个作者类别抽取 3 张最高分错例查看，共 12 张，发现部分 healthy 标签同框有斑叶，部分 rust 标签也有叶斑样区域；这些不是经过本项目专业复核的病原真值。晚斑子类只有 118/689 与作者标签一致，552 张被判为锈病；早斑为 394/877，321 张被判为健康。跨来源拍摄差异、轻症/混合症状及源标签边界均可能贡献误差，不把全部失败直接归因于网络容量。温度 0.6 会提高部分分数，但不会改变首选类别。未据错例改标签或删图；需要面向全来源的统一质量复核，而不是只挑模型错的图。

这一步只做固定模型前向诊断，**没有增强、训练或保存另一套照片**。已部署花生仍仅供单管理员内测，`validated=false`、`field_verified=false`；这份新证据不支持对外开放。标签映射与高分错例已完成核对，同源五折选出的完整微调模型也已在相同冻结外域上完成开发对照，结果如下。若依据这些结果进一步修改模型或纳入训练，必须另留未使用的来源作最终外测，不能继续称本来源是全新测试。

**完整微调的固定第 1 折花生对照也已完成。** 同一冻结 AgML 清单 2,712 张、同一四输出标签下，ConvNeXt 完整微调准确率 **54.31%**、有真值三类 Macro-F1 **50.18%**；旧冻结 final 为 47.68% / 45.25%。逐类召回是叶斑 592/1,566（37.80%）、锈病 91/225（40.44%）、健康 790/921（85.78%）。叶斑仍有 465 张误判健康、350 张误判锈病、159 张误判链格孢。

保持内层校准的阈值 0.65、分差 0.25、温度 0.5，接受 2,503 张（92.29%），接受部分准确率只有 **56.01%**，仍有 **883 张分数 ≥ 0.9 的误判**。因此完整微调也没有解决跨来源问题，更不能用分数高代替可靠性。该折训练 879 张，而原冻结 final 使用原 train 子集，两者训练规模、子集和温度不完全相同；这是一项开发诊断，不是严格单因素消融。

对应模型是 `artifacts/experiments/peanut-cv/convnext_tiny/fold-1/bundle`，报告在同级 `external-agml`。保留 `development_only=true`，不修改部署模型、阈值或测试清单。来源标签边界与混合症状仍按本节前文处理；不能为抬高这个分数，把模型难分的照片重新标成其预测类别。

## 11. 作物种类识别：先整理来源，再训练

这项回答“是什么作物”，与小麦、玉米、花生的“是什么病害”分别训练。首批目标是 14 种作物/蔬果；最终标签以真正有足够独立观察组的工作集为准。默认不增加没有真实图片的 other 类。

### 11.1 原图与筛图

本轮 GBIF 来源及花生/水稻/大豆/黄瓜栽培观察补充已完成。原图放 `data/crop-identification/sources`，人工决定统一写在 `data/crop-identification/review/species-review.csv`。5,184 张入选图预处理后为 5,166 张、14 类、2,503 组；最终测试 779 张独立于开发折。工作集已生成，不要在实验运行中重复替换。逐类数量与来源见[数据说明](data-sources.md#作物种类候选)。

采集完先执行这条，只同步统一筛选表、打印数量，不复制图、不增强、不训练：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.species_review --check
```

用 Excel 保存为 CSV UTF-8，`decision` 填 `keep` / `drop`，留空表示待筛。保留 `note` 说明水印、拼图、主体遮挡等原因。代码会把 iNaturalist 同一照片的不同尺寸 URL 合并，把同一次观察的照片归到同组；后续同步保留人工决定。

GBIF 和 iNaturalist 的来源标签不是逐图人工审核。补充的栽培观察含 casual/needs_id，筛选表保留 `quality_grade` 和 `captive`。原始地区未知时保留 unknown，不能把这些照片称为国内田间数据。

### 11.2 预处理

完成筛选后，生成唯一工作集。入口复用现有解码、RGB 转换、等比例缩放、去重和按组划分模块：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.species_review --prepare
```

只做内部基线、明确接受来源标签而未逐图审核时，在同一条命令最后加 `--accept-source-labels`。已有人工 drop、物种冲突和禁止来源不会被这个开关恢复。输出固定为 `data/crop-identification/prepared`；已有工作集会停止，不新建 01/02 副本。这里仍没有随机增强。

### 11.3 两种训练方法的区别

`train.py` 是端到端微调：每个 epoch 读取训练图片、在线随机增强、更新神经网络参数，保留 loss / accuracy 曲线。

`linear_probe.py` 是较便宜的冻结骨干对照：用公开 ImageNet 骨干提取原图及两次轻增强的特征，在 CPU 上拟合线性分类头；验证集选择正则强度 C，最后评估留出数据。只缓存特征，不保存增强图片；它不是完整网络微调，也没有可以冒充为 epoch 的 loss 曲线。产物包括 `probe-search.json`、`probe-result.json`、混淆矩阵及模型包。候选包默认不对线上服务开放。

准备好工作集后，先生成分组开发折（不复制图片、不训练）：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.cross_validation --data-root data/crop-identification/prepared/images --manifest data/crop-identification/prepared/manifest.csv --labels data/crop-identification/prepared/labels.json --output artifacts/experiments/crop-identification-cv
```

再在第一折做 CPU 基线：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.linear_probe --data-root data/crop-identification/prepared/images --manifest artifacts/experiments/crop-identification-cv/folds/fold-1/manifest.csv --labels data/crop-identification/prepared/labels.json --architecture swin_t --input-size 224 --output artifacts/experiments/crop-identification-linear-probe/swin_t/fold-1 --threads 2
```

实际选型优先使用开发集分组折，保留原测试集做最后一次独立于选型的验收。玉米/花生线性对照当前使用各自 `*-cv/folds/fold-1/manifest.csv`，并与已经完成的完整微调同一外层折比较；不同划分的分数不放在一起排名。最终部署仍需校准、CPU 测速与接口验收。

### 11.4 作物种类初筛结果与下一步（2026-11-27）

两种冻结 ImageNet 骨干均已运行完，同一开发折为 train 2,753 / inner val 734 / outer 900；原最终 test 779 张未使用。不是五折均值，也不是端到端微调。

| 方案 | 参数量 | outer 准确率 | outer Macro-F1 | top-3 | 高分误判数（分数 ≥ 0.9，未校准） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-T 224 + 线性头 | 27.53M | 66.67% | 66.90% | 87.11% | 87 |
| ConvNeXt-Tiny 320 + 线性头 | 27.83M | 73.78% | 74.10% | 90.22% | 61 |

均未通过上线要求。结果、逐类指标和抽查入口在 `artifacts/experiments/crop-identification-linear-probe/comparison.json`，不把 top-3 当成准确率。抽查发现远景、遮挡、袋装材料，以及观察记录的标签不适用于其中每一张附图；清晰麦穗和叶片也存在误判。未根据测试分数删图或改标。

相同开发折的 Swin、Conv 和 DINO 三项完整微调已经完成，结果见 11.6。实际冻结命令和文件身份在 `artifacts/experiments/crop-identification-finetune/execution-recipe.json`；后续应按预先写明的逐图主体规则复核数据。既有数据集仍使用同一固定目录。

### 11.5 自监督预训练表征对照：DINOv2

为判断作物分类是否受现有冻结特征限制，新增 **DINOv2 ViT-B/14（4 个 register token）+ 线性头** 对照。复用 timm 和已有分组、增强、特征缓存、线性头选择模块，不重写 Transformer。模型来自 Meta 的[官方模型卡](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)和 [DINOv2 论文](https://arxiv.org/abs/2304.07193)；公开权重为 Apache-2.0。论文展示通用视觉特征能力，不代表在本项目作物上已达到 95%。

代码入口是 `ml/agrivision_ml/self_supervised_probe.py`。原图及两次轻增强只用于训练折，内层验证选正则强度 C，外层仅评估。保持与 11.4 相同的第 1 折和 14 类，原最终 test 779 张不参与。输入为 224×224（14 的整数倍），使用 768 维 CLS 特征；约 85.74M 参数，包括 14 类线性头。没有将 register token 当成作物类别。

官方权重已缓存到 `.cache/torch/hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth`，SHA256 为 `73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71`。本轮 CPU 四线程运行以下命令；**已经有运行中的作业时不要再开一份**：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.self_supervised_probe --data-root data/crop-identification/prepared/images --manifest data/crop-identification/prepared/manifest.csv --cv-root artifacts/experiments/crop-identification-cv --fold 1 --labels data/crop-identification/prepared/labels.json --weights .cache/torch/hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth --output artifacts/experiments/crop-identification-linear-probe/dinov2_vitb14_reg4/fold-1 --threads 4 --batch-size 4
```

运行顺序为：核对划分和权重 → 提取训练/验证/外层特征（有进度条）→ 在内层选 C → 保存逐类结果和混淆矩阵。增强照片不会落盘；只缓存特征、分类头和编码器身份。输出同目录的 `probe-recipe.json` 记录来源、哈希与参数，`probe-search.json` 记录 C 对照，`probe-result.json`、`predictions-test.csv`、`confusion-test.png` 记录开发折结果。这里文件名的 test 指外层开发折，**不是原始最终 test**。

这是冻结特征实验，没有训练 epoch/loss 曲线，也不自动生成服务端可用包。完整微调仍由 `train.py` 执行并保存曲线。

**2026-11-27 已完整运行结束（exit 0）。** 2,753 张训练图各提取原图 + 2 次轻增强，inner val 734 张和 outer 900 张各用一次固定变换，共 9,893 次图像特征读取；它们不是新增的独立照片。

| 同一开发第 1 折 | 准确率 | Macro-F1 | Top-3 | 高分误判（≥ 0.9，未校准） |
| --- | ---: | ---: | ---: | ---: |
| 内层验证 734 张 | 91.42% | 91.22% | 95.78% | 仅用于选 C |
| 外层开发留出 900 张 | **91.89%** | **92.06%** | 96.78% | 6 张 |

内层选择 `C=0.1`，对应 L-BFGS 39 次迭代；三个 C 候选均收敛。外层共 73 张误判，准确率比同折 ConvNeXt-Tiny 冻结对照提高 18.11 个百分点。较弱类别的召回率为花生 82.09%、黄瓜 84.15%、大豆 85.71%；主要混淆包括黄瓜→西瓜 5 张、花生→大豆 4 张、黄瓜→葡萄 4 张。完整逐类结果与混淆矩阵在本节命令的输出目录中。

CPU 四线程、batch 4 的完整执行为 74.40 分钟，峰值进程工作集约 3.51 GiB（包含库、模型与临时特征，不是服务单图推理内存）。未校准 ECE（10 桶）为 0.0211。沿用预设 0.7 分数 / 0.12 分差时，820/900 张被接受、这部分准确率 97.20%；这只是一项覆盖统计，**不能替代全量 91.89%**，也没有据外层结果改阈值。

当前仍未达到 95% 的整体门槛，保持 `release_eligible=false`，未接入后端。这里是单个开发折，不是五折均值、原最终测试或国内田间评测。DINO 完整微调已完成，入口与结果见 11.6。统一的逐图适用性复核仍需按来源完成；不按外层误判删图抬分。

### 11.6 完整网络微调：三种固定方法

冻结 DINO 表征的结果支持进一步尝试任务适配。新增完整微调使用与前述三种冻结方法相同的第 1 折：训练 2,753 张、内层验证 734 张、外层开发留出 900 张；原最终 test 779 张不使用。训练在线轻增强，验证固定 224/320 等比例补边。这里只比较固定方法，不按外层错例删图或反复调参。

| 架构 | 输入 | 批大小 | 骨干初始学习率 | 分类头初始学习率 |
| --- | ---: | ---: | ---: | ---: |
| Swin-T | 224 | 16 | 0.0001 | 0.0001 |
| ConvNeXt-Tiny | 320 | 16 | 0.0001 | 0.0001 |
| DINOv2 ViT-B/14 with registers | 224 | 8 | 0.00001 | 0.0001 |

均为 seed 42、先冻结骨干 2 轮、最多 20 轮、验证 Macro-F1 连续 6 轮不提升早停、BF16、梯度裁剪 1、逆频率损失权重。DINO 复用已经下载的官方权重，不另建虚拟环境；85,737,998 个参数（含 14 类头）。本机 6 GiB 显存先用 batch 8，若实际显存不足再明确记录调整，不减少照片数。较低骨干学习率是本次预先设定的迁移学习起点，不承诺必然提升至 95%。

读代码看 `model.py` 的 DINO 分支、`train.py` 的 `make_optimizer()`、`Images` 和逐轮循环。默认 `--head-lr-multiplier 1` 保持旧模型单参数组行为；DINO 显式设 10。余弦调度仍用原绝对下限，因此两组只是**初始**相差 10 倍，不是全程保持这个比例。`training.json` 的 `lr_by_group`、`trainable_parameters`、`train_images_seen` 记录实际执行状态。

下面是 DINO 的直接训练命令（先读懂参数；已有队列执行时不要重复运行）：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.train --data-root data/crop-identification/prepared/images --manifest artifacts/experiments/crop-identification-cv/folds/fold-1/manifest.csv --labels data/crop-identification/prepared/labels.json --output artifacts/experiments/crop-identification-finetune/dinov2_vitb14_reg4/fold-1/bundle --architecture dinov2_vitb14_reg4 --pretrained-weights .cache/torch/hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth --input-size 224 --resize letterbox --augmentation light --class-weight-power 1 --batch-size 8 --lr 0.00001 --head-lr-multiplier 10 --freeze-epochs 2 --epochs 20 --patience 6 --seed 42 --device cuda --precision bf16 --workers 0 --development-only
```

新参数 `--pretrained-weights` 只指定初始化骨干的公开文件。正式训练输出仍是同一组 `weights.pt`、`metadata.json`、曲线和逐轮 JSON；导出包推理只需要本项目权重，不依赖本机预训练缓存。DINO 尺寸需为 patch 边长 14 的整数倍。已用真实官方权重完成 224 输入前向及导出/离线重载，逐值相同；这只是接线测试，不是准确率测试。

维护之后统一 EXIF 解码，释放 CLS 特征视图对整批 patch token 内存的持有，并修正 LayerNorm 模型单张尾批。143 项 ML 回归与 290 项 API 回归已通过。新实验记录新代码身份，旧缓存和旧运行配方不改写；既有三种冻结方法的历史结果继续保留。

**三组完整微调已全部完成（2026-11-27，队列 exit 0）。** 下表全部评估同一开发外层 900 张、425 组；内层用于选最佳轮和温度，原最终 test 779 张未使用。三项是包含预训练、输入尺寸、批大小与学习率差异的方法比较，不能把差异全部归因于参数量。

| 完整微调方法 | 参数量 | 实际轮数 / 最佳轮 | 外层准确率 | 外层 Macro-F1 | 整组耗时 | 设备显存采样最大值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Swin-T 224 | 27.53M | 20 / 18 | 83.44% | 83.43% | 26.89 分钟 | 1,989 MiB |
| ConvNeXt-Tiny 320 | 27.83M | 19 / 13 | 88.11% | 88.51% | 27.99 分钟 | 2,803 MiB |
| DINOv2 ViT-B/14 reg4 224 | 85.74M | 20 / 19 | **94.22%** | **94.40%** | 32.61 分钟 | 2,623 MiB |

Swin/DINO 跑到预设 20 轮上限，Conv 按原规则早停。每轮均完整读取 2,753 张训练照片；Swin/Conv 每轮 173 次更新（总 3,460/3,287 次），DINO 每轮 345 次（总 6,900 次）。显存列来自每 30 秒采样的整张 GPU 使用量，含 Windows 图形开销，不是 CUDA 分配器的精确峰值。没有 OOM、减少样本或临时换配方；训练结束核对 24 项代码/清单哈希全部不变，训练代码提交为 `086987d`。

DINO 的最佳内层准确率 92.64%、Macro-F1 92.37%。外层 848/900 正确；大豆召回 85.71%、黄瓜 87.80%、红薯 89.74%、花生 91.04%，仍有短板。它相对同图冻结 DINO 净修正 21 张（共同正确 814、共同错 39、仅冻结正确 13、仅微调正确 34），提高 2.33 个百分点；不是每张图都改善。内层校准温度 0.9，外层接受 749/900、接受部分准确率 99.33%，这不能替代全量 94.22%，也没有用外层重新选阈值。

三组均未达到预设全量 95% 门槛，保留 `development_only=true`，**没有部署作物识别包**。原最终测试继续隔离。Swin 是分层窗口 Transformer，ConvNeXt 是现代卷积网络，DINO 是自监督预训练的 ViT；当前证据支持 DINO 作为较好的候选，下一步仍需照片主体/标签适用性复核及预先固定的方法对照。

汇总位于 `artifacts/experiments/crop-identification-finetune/summary.json`，每个架构的 `fold-1/bundle` 保存最佳与末轮权重、逐轮 JSON、loss/accuracy 曲线、校准、混淆矩阵和逐图预测。想直接看本轮最佳候选的曲线和混淆矩阵，依次运行下面两条；只打开图片，不开始训练：

```powershell
Invoke-Item F:\college\AgriVision\artifacts\experiments\crop-identification-finetune\dinov2_vitb14_reg4\fold-1\bundle\training-curves.png
```

```powershell
Invoke-Item F:\college\AgriVision\artifacts\experiments\crop-identification-finetune\dinov2_vitb14_reg4\fold-1\bundle\confusion-test.png
```

曲线中的训练和验证 loss 使用相同的类别权重与 0.03 标签平滑。因此训练准确率达到 100% 时，loss 约 0.205 仍属正常；本轮没有损失突然发散，主要表现为训练分数很高、验证分数停在 92% 左右的泛化差距。不要为了让训练 loss 归零去移除合理的正则。

**后续有依据的候选方法：LP-FT（尚未执行）。** [ICLR 2022 原论文](https://arxiv.org/abs/2202.10054)在分布变化任务中比较了先拟合线性头、再全网微调；原实验主要使用 MoCo/CLIP，并不是对本项目 DINO 或作物数据的效果保证。若本轮完整微调仍不足，可在同一第 1 折尝试以已收敛的逻辑回归头初始化 DINO，再按相同预算微调。当前方案本来就有两轮随机头热身，因此对照名称应准确写成“已收敛 LR 头”对“随机头两轮热身”。

现有 `crop-identification-linear-probe/dinov2_vitb14_reg4/fold-1/head.npz` 包含 14×768 权重及 14 维偏置，骨干、类别顺序、折清单和输入尺寸已核对匹配，没有外部特征标准化。若实施，需从原公开骨干开始，先验证固定图的初始化 logits 一致；不能给已微调骨干直接装旧线性头，也不能将第 1 折头用于其他折。现有训练代码仍不支持此头部导入，不把这个计划写成已经完成。原最终 test 779 张继续隔离，已观察的外层 900 张保持开发评估身份。

**同图误判核对（已完成，不改标签）。** 冻结 DINO 与完整微调 Conv 的外层预测，900 个路径、标签及组号逐一相同（425 组）：共同正确 769 张、共同错误 49 张（30 组）、仅 DINO 正确 58 张、仅 Conv 正确 24 张。花生召回分别为 82.09%/79.10%，黄瓜 84.15%/74.39%，大豆 85.71%/84.29%；不是所有类别都由同一模型占优。

分层统计发现 GBIF 目录 645 张的两模型准确率为 94.26%/90.39%，iNat 补充目录 255 张为 85.88%/82.35%；但总计 878/900 的图片网址实际来自 iNaturalist，不能把目录名称当成两个独立供应商。各来源/质量等级的作物组成不同，分数差异不构成来源质量的因果结论。

每类按路径固定选取一张共同错例，共查看 12 张：存在根系特写、孤立花器、多植物遮挡和作物主体极小的情况。来源观察的物种标签不保证适用于每张附图；后续应按事先定义的“主体清晰、可辨识器官、拍摄部位”规则复核所有划分，而不是只删除外层误判图。原图、标签和这次外层分数均保持不变。审计保存在 `artifacts/experiments/crop-identification-finetune/paired-error-audit.json`；联系图在 `.cache/vision-review/crop-paired-common-errors.jpg`。这是定向排错，不能推断全库问题比例。

### 当前候选上线门槛

按 2026-11-27 最新要求，先完成管理员内测功能：内部独立验证/留出准确率和 Macro-F1 均至少 93%，并逐类检查召回率及混淆。达到此门槛仍需目标 CPU 和实际接口测试；外域表现单独报告，不能拿同源数据成绩替代手机田间表现。没有通过的模型保持不可用，不把阈值调高后的少数接受样本准确率冒充整体准确率。

启用入口 `evaluate.py` 的正式/实验两种模式均检查全量 accuracy 与 Macro-F1 ≥0.93，同时保留每类至少 20 张、每类召回至少 0.60 的原下限；后者不是“每类都95%”的保证。原始开发折包仍不直接启用；作物分类可经 internal_preview.py 对原最终留出做完整隔离验收后导出独立管理员预览包，保留来源 development_only 身份，不能称为重新训练的最终模型。正式模式仍需操作者确认独立田间验证。`cached_probe_cv.py` 的两个 `--min-test-*` 参数只允许 0.93–1，不能通过降线把较弱候选写成内部验收通过。普通评估仍保存失败结果，不改模型旗标。

这些检查约束后续候选；既有管理员内测包、历史报告和原始权重不追溯改写。服务未配置 `AGRIVISION_ALLOW_EXPERIMENTAL_MODELS` 时默认关闭实验包，内测环境显式设置 `1` 才启用；云端当前显式配置保持不变。

来源子报告有时只包含模型的部分类别。新 `experiment_report.py` 保留原 `macro_f1`/`balanced_accuracy` 的全模型类别口径，并用 `metric_scope=all_model_classes` 明示；另外输出 `present_labels`、`present_class_macro_f1`、`present_class_balanced_accuracy`。预测到该来源没有真值的类别仍算错，混淆矩阵不裁列。全局评估与历史报告保持原值，不能拿两个不同口径的 Macro-F1 直接比较。

增强只在训练读取时或冻结骨干的训练视图提取时执行，验证/测试只用固定预处理。`cached_probe_cv.py` 复用公开 ImageNet 预训练骨干特征节省重复计算，按每折训练索引取增强视图，内层验证选择线性头，外层仅评估；选型后按原 train/val 重新拟合，再做一次原 test 验收。每折仅保留分类头、统计和图表，不复制图片或整套骨干。

## 12. 玉米田间开发清单（只生成引用，不复制图片）

新增入口 `ml/agrivision_ml/preprocessing/field_manifest.py` 保留原 PlantVillage 开发划分，检查跨来源重复，再按 Pretoria 完整拍摄日分组。已生成固定清单 `artifacts/experiments/maize-field-development/manifest.csv`：PV 原训练 2,587 张、验证 553 张；田间训练 719 张、验证 370 张，共 4,229 张。原 PV 测试 564 张不进入，另 1 张无日期照片暂缓。验证日为 `2019-03-13`。

11 对跨来源感知哈希候选经逐对查看确认为不同照片，复核记录在 `data/maize/review/field-overlap-review.csv`，带两侧文件哈希和理由；只解除这些误报边，其余重复分组规则不变。不通过改模型预测或改病名来消除冲突。

此来源已经用于排错，之后不能称为全新独立测试。日期分组也不等于作者提供了植株编号。清单 `recipe.json` 的 `training_enabled=false` 表示尚未开放共享训练核心的端到端微调：当前田间清单尚未排入完整网络微调。EXIF 统一解码已在原二十折队列结束后修复；历史配方保留不改。下面的独立 EXIF 诊断和 CPU 线性对照已经完成，它们当时自行复用已有 `decode_rgb`，没有热改共享核心或追加 GPU 任务。已有清单不重复覆盖。首次复现入口如下：

```powershell
.\.venv\Scripts\python.exe -B -m ml.agrivision_ml.preprocessing.field_manifest --root . --baseline data/maize/prepared/manifest.csv --external data/maize/evaluation/pretoria-field-single-supported.csv --overlap-review data/maize/review/field-overlap-review.csv --validation-dates 2019-03-13 --output artifacts/experiments/maize-field-development
```

命令只读原图并写小型审计、清单和来源表；不执行增强或训练。在线增强仍由训练读取时进行，原图不另存增强副本。

独立 EXIF 方向对照已经完成，入口与结果见 10.6；它仅改变解码方向，保留原模型、阈值与报告。共享解码已统一覆盖训练和推理，普通图、旋转图与镜像 EXIF 图的一致性回归已经通过。

独立 CPU 田间数据加入对照入口为 `ml/agrivision_ml/field_probe.py`。两组已经运行结束，固定目录保留结果，**不要重复覆盖**。首次复现命令：

```powershell
.\.venv\Scripts\python.exe -B -m ml.agrivision_ml.field_probe --threads 2 --batch-size 8
```

两组固定使用公开 ImageNet ConvNeXt-Tiny、320 等比例补边、EXIF 校正、C=0.1、clean-only（额外增强视图为 0）、每张原图来源权重为 1。PV-only 使用原训练 2,587 张，PV+field 使用同样的 PV 图加田间 719 张。两组分别在完全相同的 PV 验证 553 张与田间日期块验证 370 张上报告结果，不读取原最终测试图片，不调阈值，也不导出上线包。clean-only 是这次控制变量的选择，完整网络微调仍使用前述在线增强。

旧 PV 特征只有通过原缓存入口的源码、骨干、数据哈希和解码方向等价检查才能复用；只取每张图的 clean 首视图，旧增强片段不进入此次实验。实际只新提取 1,089 张田间 clean 特征。`balanced` 类权重分别从每组训练标签计算，实际值在前向前已写入配方；添加田间图也改变了类别分布，因此不把结果夸成“只增加图片数量”的因果结论。

固定输出为 `artifacts/experiments/maize-field-development/linear-probe`：`recipe.json` 记录预先设定的配方，`features.json` 记录特征来源；`pv_only` 与 `pv_plus_field` 各保存线性头、逐图预测、分来源指标和混淆矩阵。完整对比汇总为 `comparison.json`；不保存增强照片，也不另建实验 Markdown。

实际结果（2026-11-27）：两次线性拟合均收敛。以下都是开发验证，未达到田间可用目标，**不导出或启用玉米模型**。

| 训练数据 | PV 验证 553 图准确率 / Macro-F1 | 田间日期块验证 370 图准确率 / Macro-F1 |
| --- | ---: | ---: |
| PV-only，2,587 张 | 98.19% / 97.57% | 51.08% / 41.69% |
| PV + 田间，3,306 张 | 98.19% / 97.45% | 62.43% / 50.88% |

| 田间类别 | 验证图数 | PV-only 召回 | PV + 田间召回 |
| --- | ---: | ---: | ---: |
| 大斑病 | 67 | 39/67，58.21% | 37/67，55.22% |
| 普通锈病 | 31 | 2/31，6.45% | 2/31，6.45% |
| 健康参考 | 106 | 87/106，82.08% | 70/106，66.04% |
| 灰斑病 | 166 | 61/166，36.75% | 122/166，73.49% |

加入田间训练图后，灰斑召回提高，但健康和大斑召回下降，普通锈病没有改善。新头把 20/31 张普通锈病、31/106 张健康图判为灰斑；因此总体提升不能掩盖逐类短板。两个条件各自的 `confusion-field.png`、`confusion-baseline.png` 和 `predictions.csv` 保留完整混淆及逐图结果。

按“大斑、普通锈病、健康、灰斑”的固定顺序，PV-only 的实际类别权重为 **0.9483、0.8544、0.8115、1.8426**，PV+田间为 **1.0947、0.9922、0.9023、1.0305**。来源权重始终为 1，但新增数据改变了 balanced 权重。下一步需要核对症状尺度、来源与拍摄日差异及特征表达；不按这些错例删图，不据此称独立田间验收通过，也不只通过调拒识阈值掩盖低召回。

**第三次开发机制对照：来源 × 类别均衡（已完成）。** 入口是 `ml/agrivision_ml/field_weight_probe.py`，只读取上一实验已经核验的 clean 特征，未再做骨干前向。旧两个头及其报告保持原样。这次固定 C=0.1、同样 3,306 张训练图、相同两份验证图，只改变训练样本权重；没有在验证集上重新挑 C。

```powershell
.\.venv\Scripts\python.exe -B -m ml.agrivision_ml.field_weight_probe --threads 2
```

输出固定为 `artifacts/experiments/maize-field-development/linear-probe/source-class-balanced`。已运行完成，命令会拒绝覆盖现有结果。这里保存小型线性头、配方、逐图预测和两份混淆矩阵，没有模型上线包或图片副本。

权重公式为 `训练图总数 / (来源数 × 类别数 × 该来源该类图数)`。八个来源类别组合各贡献 413.25 总权重，两来源各占总权重一半；全体权重之和仍为 3,306，平均每图权重为 1。此时 `class_weight=None`，不能再叠加 `balanced`，否则会重复校正类别。按“大斑、普通锈病、健康、灰斑”顺序，实际每图权重如下，完整精度已存入 `recipe.json`：

| 来源 | 大斑 | 普通锈病 | 健康 | 灰斑 |
| --- | ---: | ---: | ---: | ---: |
| PV | 0.6059 | 0.5459 | 0.5185 | 1.1774 |
| 田间 | 5.6610 | 5.4375 | 3.4727 | 0.9163 |

线性头 158 次迭代收敛，结果如下：

| 权重方案（同一 PV + 田间训练集） | PV 准确率 / Macro-F1 | 田间日期块准确率 / Macro-F1 |
| --- | ---: | ---: |
| 原 pooled balanced 类权重 | 98.19% / 97.45% | 62.43% / 50.88% |
| 来源 × 类别均衡 | 97.65% / 96.74% | 61.35% / 54.75% |

第三头的田间召回为：大斑 **38/67（56.72%）**、普通锈病 **9/31（29.03%）**、健康 **84/106（79.25%）**、灰斑 **96/166（57.83%）**。相比原 pooled balanced，锈病和健康改善，但灰斑下降；仍有 11/31 张锈病、17/106 张健康图误判灰斑，23/166 张灰斑图误判锈病。来源内类别失衡确实影响决策，但仅靠重加权没有解决症状表征与田间域差异。

这是已经看过同一开发验证集后的第三次机制对照，**没有独立田间验收，也不启用玉米服务**。原 PV 最终 test 564 张始终隔离。下一步优先核对原始病类定义、症状尺度与采集条件，并在明确隔离的新田间来源上评估；不要继续依据同一验证集反复挑权重或删错例。

## 13. 四模型管理员内测发布（2026-11-27）

本轮用户将内部整体目标放宽为93%，优先打通功能。历史95%实验结论保留；降低目标不改变任何历史预测，不把外域差异藏在内部高分后面。

| 任务 | 本次选用 | 内部全量准确率 | 边界 |
| --- | --- | ---: | --- |
| 小麦病害 | 已有八类 Swin-T | 98.94% / 853张 | 保持原管理员内测包 |
| 花生病害 | 已有四类 ConvNeXt-Tiny | 97.50% / 240张 | AgML外域47.68%，仍需补田间数据；不是田间验收通过 |
| 玉米病害 | 原完整重拟合四类 ConvNeXt-Tiny | 98.58% / 564张 | Pretoria含EXIF校正41.47%；仅供功能内测 |
| 作物种类 | DINOv2 ViT-B/14 reg4 224 | 94.22% / 原final779张 | 原test与整个开发集4387张按路径、SHA、组无交叉；阈值未调，单管理员预览 |

作物范围14类：小麦、玉米、花生、水稻、大豆、红薯、甘蓝型油菜、芝麻、番茄、黄瓜、西瓜、辣椒、葡萄、桃。照片主体应为作物或可辨识器官；水果并非开放任意品类。识别后用户确认，小麦/玉米/花生接症状模型，其余目前只返回作物候选。

原作物开发包保持不变，新包为 artifacts/models/crop-identification，保存 weights.pt、metadata.json、evaluation-holdout.json、release-record.json。93%为整体门槛，不是每类保证；花生/水稻召回仍约88%。明确候选的覆盖率84.47%、接受部分准确率98.78%，不能替代全量94.22%。

数据扩展优先增加独立田间来源、拍摄条件和可靠标签，不堆同一照片的增强副本。新数据来源及许可核对集中更新 data-sources.md。


## 14. 番茄与黄瓜：新作物内测流程

本轮沿用同一个虚拟环境，不新建数据01/02目录。首先从来源入口下载、审计、去重复并分组形成固定prepared；完成后训练只读此目录。原始数据许可、人工审查范围见data-sources.md。已经生成的prepared不要重复执行prepare，也不要在正在训练时修改筛选表或图片。

番茄数据入口（本轮已执行，供理解与后续新来源维护）：

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.tomato_source --download --audit
.\.venv\Scripts\python.exe -m ml.agrivision_ml.preprocessing.tomato_source --accept-source-labels --prepare
```

第一条下载和逐图审计；第二条明确按作者标签进入内部实验，仍不冒称人工逐张确诊，并生成data/tomato/prepared。黄瓜对应的入口为preprocessing.cucumber_sources，具体选项见其--help和数据来源文档。

本轮模型方法是冻结ImageNet预训练ConvNeXt-Tiny骨干，仅拟合多类逻辑回归头，约28M参数；不冒称端到端微调。全训练图先固定变换读取一次，再各做两次轻增强读取，增强图只在内存中；GPU提特征，CPU拟合分类头。训练头C=0.1/1/10只按val选，最终test不参与选C。原图数量不会因三视图变成三倍。

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.linear_probe --data-root data/tomato/prepared/images --manifest data/tomato/prepared/manifest.csv --labels data/tomato/prepared/labels.json --output artifacts/experiments/tomato-convnext-probe --architecture convnext_tiny --input-size 320 --views 2 --augmentation light --batch-size 16 --threads 4 --device cuda
```

黄瓜同一命令将tomato替为cucumber即可。本轮已运行，目录中的features.npz是特征而非增强照片；配方或代码改变会拒绝混用旧缓存。进度条显示完整固定/增强批次数。本方法没有端到端epoch曲线，结果保留probe-search.json（各C与验证指标）、probe-result.json与混淆矩阵；不要伪造loss/epoch图。若需要微调，再使用第7节的train.py，它逐epoch保存loss/acc曲线。

```powershell
.\.venv\Scripts\python.exe -m ml.agrivision_ml.calibrate --bundle artifacts/experiments/tomato-convnext-probe/bundle --data-root data/tomato/prepared/images --manifest data/tomato/prepared/manifest.csv --device cuda
```

只用val校准温度及单图不确定门限，不使用test调门限。之后由internal_preview核对原清单、全量留出指标、来源哈希，独立导出到artifacts/models/tomato；原实验包不修改身份，发布包是管理员内测，不声称田间验收。阈值校准与90%整体目标不是同一个概念。

| 作物/候选 | 固定数据 | 内部test准确率 / Macro-F1 | 独立来源 | 状态 |
| --- | --- | --- | --- | --- |
| 番茄 ConvNeXt-Tiny320冻结迁移 | 17,490图、10类 | 98.42% / 98.08%，2,590图 | 台湾三类313图26.52%，尚有明显域差异 | beta.7管理员内测已部署；CPU与双域上传接口验收通过 |
| 黄瓜 ConvNeXt-Tiny320冻结迁移 | 4,160图、6类 | 97.74% / 94.01%，619图 | 暂无完整独立外域验证；炭疽召回87.5%、蔓枯83.33% | 本地内测包已导出；待接口验收 |

云机2 vCPU的独立串行测试：番茄热推理中位806.5ms/P95 828.9ms；黄瓜819.5ms/P95 869.3ms。两任务独立进程峰值均约508MiB，不等于全部模型合并后的进程内存。固定验证示例各类第一张：番茄10/10，黄瓜4/6；保留两个错例，没有换图提高展示结果。这是部署兼容性检查，不是新的准确率评估。


## 15. 胡萝卜与萝卜：16类根部识别管理员内测

第二轮C包已完成审核并随源码 `563259015a87bfa391b16e399ca3290bb7aabd04` 切换到云端，模型版本为 `crop-round2-dinov2-padded-retain-ft-internal-preview-20261128071519`。当前扩展范围是清晰可见根部的作物种类识别，五种作物病害目录保持，胡萝卜/萝卜没有新增病害模型。公开meta及生产浏览器的根图上传、中文结果与拍摄提示均已核对，功能回执另见[验收记录](validation.md)。

### 15.1 固定训练、选型与校准

实际运行代码、初始化/teacher身份、环境和复现步骤保存在[可追踪的第二轮脚本归档](../scripts/crop_expansion_round2/README.md)；原图许可、QC与官方缩放预览身份见[数据来源](data-sources.md)。归档是原运行脚本与协议的逐字节快照，已有实验结果保持冻结，不在同一最终集上重选模型或门限。

A为14类DINO扩16类，B为ConvNeXt完整方法对照；C是A的验证结果引导的保留策略消融：将teacher旧14概率补两列0，对student全16类softmax计算KL。蒸馏只作用于旧类训练样本，其余seed42、0.5系数、温度2、学习率、热身及最多12轮/早停4与A相同。C实际7轮、best3；这项对照已有验证反馈，保持其开发实验身份。

实际开发清单为3416训练 / 749验证 / 915已观察开发测试图。749 val的完整16类Macro-F1先锁定C（93.3603%）和权重SHA，之后同一val按冻结calibrate实现校准，得到温度0.9、置信度0.95、分差0.25。val仅有15张新类图、10个观察组，故全局校准不能单独保证每种根菜的置信分数质量。

### 15.2 显式多cohort审计与新副本

[internal_preview.py](../ml/agrivision_ml/internal_preview.py)的 `audit_expansion_holdout` 读取实际开发清单及两个命名cohort：原旧14的779回归图和独立真根v2的82图。所有cohort均为test，合并覆盖完整16标签；路径、图像SHA及组与全部实际train/val/dev-test、跨cohort均无交叉。各来源清单SHA、图数、保守组数和16维支持数写入 `source_identity`，`evaluation_mode=label_expansion_multicohort`；没有把915图改写为新的独立测试或拟合数据。

从统一最终前向保存的raw logits/targets/paths离线生成完整16×16混淆矩阵和selective报告，额外前向0次。原801株体/旧root10和未知类400只在验收外诊断，不填入真根v2支持数。完整报告accuracy/Macro-F1仍按全16类计算，GT-present分项Macro-F1另列。

| 固定评价 | 结果 | 解释 |
| --- | --- | --- |
| 完整16类、861图/437组 | 818/861，accuracy95.0058%、Macro-F1 95.1913% | 最小支持28、最低召回88.52%，原90%整体/20张逐类/60%召回gate通过 |
| 旧14、原779图 | 738/779；GT-present Macro-F1 94.9485% | 原包734/779、Macro-F1 94.2234%；满足原734正确数底线 |
| 胡萝卜真根 | 54/54 | 官方1024缩放实拍，按来源作者保守分组 |
| 白/浅皮萝卜真根 | 26/28 | 外皮可见根图，不外推为任意萝卜品种 |
| 真根按固定门限接受 | 55/82，覆盖67.07%；55张均正确 | 同时保留全量80/82，不用接受子集代替全量指标 |

旧14整体增加4个正确，但大豆59/65→58/65、葡萄64/64→63/64各少1，逐类回退仍如实保留。全体861图的门限接受703张、其中696正确，覆盖81.65%、接受部分准确率99.00%。

导出前核source完整16标签顺序、混淆矩阵、counts/recall等指标一致，复核源权重/元数据SHA，并要求磁盘JSON与实际验收result一致。原开发C保持 `development_only=true`，仅新副本标记 `development_ready=true`、`development_only=false`、`validated=false`、`field_verified=false`、`release_stage=admin_internal_preview`。新副本与来源/完整报告身份已独立复核；原14类模型保留回退。

### 15.3 根部证据与田间场景分开

真根v2为54张胡萝卜、28张白/浅皮萝卜，61个保守作者组。输入统一是来源站**官方1024缩放真照片**，逐图保留实际预览SHA256/尺寸、thumbURL、原页面、作者和许可；原图SHA1仅作来源元数据，未验证原文件字节，4张原尺寸文件没有混入。

一般挑战801图由745张原作者GT框加上下文的Pixel株体ROI、46张田间原图和10张旧root smoke组成，共13个保守来源组。plant分项482/791（60.94%），其中田间原图26/46；GT ROI衡量已定位区域分类，791张plant图不等于791株独立植株。完整手机照片、河南田间、任意摘叶和根菜病害均需对应新数据与任务验证。未知类400图仅4类/4个未知批次，固定门限误接受1/400，用于描述这批输入的拒识表现。

### 15.4 本轮回归与客户端构建

- 审计/导出/激活专项51项通过；包含API扩类边界的合并目标集合87项通过。测试覆盖实际16输出checkpoint拒绝14类或缺维度报告、错磁盘报告拒绝、实际dev-test交叉和命名cohort隔离。
- 前端原104项覆盖中103项通过，原失败项已在拍摄说明调整后的相关7/7项针对性回归中复验通过；记录保留两个运行范围，没有把针对性回归写成新的全量重跑。
- H5、微信联网包1.60MiB、App资源构建成功；三处根菜拍摄说明随源码更新。生产网页以两张公开、训练已见的胡萝卜/白萝卜smoke图上传，均HTTP200、recognized且中文名对应，根部说明可见，无根菜病害CTA。最终meta为16类/五病害ready/ASR ready，pageerrors0、退出204，回执 `output/playwright/production-root16-verification.json`；这两图用于功能整合检查，不能追加为新独立精度样本。
- 手机UA的假相机检查显示四个框角和根部引导。首轮因meta尚未就绪导致相机测试超时；等待meta并补全相机打开操作后通过，属于验收脚本就绪修正。真机硬件相机、权限与拍摄效果仍待设备验收。
