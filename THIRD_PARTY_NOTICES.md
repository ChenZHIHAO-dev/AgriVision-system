# 第三方资源说明

## Lucide 图标

界面图标使用 lucide-static 1.73.0 的选定图标，经 scripts/build-icons.mjs 以统一 2.2 线宽生成 96px PNG。使用四组明确颜色适配浅色、深色和反色表面，避免在微信小程序中依赖本地 SVG 能力。

- 来源：https://lucide.dev/
- 包：lucide-static 1.73.0
- 许可：ISC；其中来源于 Feather 的图标同时包含 MIT 许可。
- 完整许可：[licenses/lucide-LICENSE](licenses/lucide-LICENSE)
- 构建工具：@resvg/resvg-js 2.6.2（仅开发依赖，不进入客户端运行时）
- 重建：npm ci 后运行 npm run icons。仅打包本项目使用的图标。

当前七种作物的可编辑SVG及360×330 PNG由 `scripts/build-crop-art.mjs` 生成。`scripts/generate_assets.py` 保留早期小麦、玉米、花生图标及旧插图生成记录，不能用它覆盖当前七种作物插图。完整数据集和模型权重不随前端发布；经授权展示的病害示例图见下方独立声明和逐图来源清单。


## 软件与模型的数据来源

根目录 LICENSE 仅规定项目自有部分的许可，不替换依赖包、图标和数据发布者的许可。安装的 Python/npm 依赖仍按各包附带条款使用；分发构建产物时继续保留适用的版权与许可说明。

模型代码复用 PyTorch、TorchVision、timm、scikit-learn 等实现。具体预训练权重以发布者的模型卡和数据条款为准；代码仓库的许可不能替代权重许可。

本地数据来源、版本和署名记录在 `data/<作物>/sources/<来源>/source.json`，公开来源说明见 [模型与数据现状](docs/model-status.md)。包括 CC BY、CC BY-SA、仅研究用途或待确认等不同条件，不能统一覆盖为“禁止商用”。尤其 PlantVillage 的发布方使用 CC BY-SA 3.0 并在原论文中提出训练模型的许可要求，应在发布由它训练的权重前专门核对，不能直接套用根目录的非商业许可。

完整数据集、个人记录及模型权重继续留在本地忽略目录；仅下方列明并保留许可的病害示例图片与作物图鉴缩略图随前端分发。

## DINOv2 实验权重

作物种类识别及叶片对照使用 Meta 发布的 DINOv2 ViT-B/14、ViT-L/14 with registers，通过 timm 加载。代码和官方模型权重为 Apache License 2.0；参见[官方模型卡](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)及[完整许可证](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)。权重保存在本地忽略缓存或`artifacts/pretrained`，不随本仓库或网页分发，项目自己的非商业条款不替换其原许可。实验配置记录下载 URL、SHA256 和实现版本。

BioCLIP 2 ViT-L/14离线教师使用Imageomics发布的固定revision `2957b322090f9cb17ae72c71981c7218a28d81e0`，参见[官方模型卡](https://huggingface.co/imageomics/bioclip-2/blob/2957b322090f9cb17ae72c71981c7218a28d81e0/README.md)与其中的MIT许可。open_clip只在隔离训练环境加载视觉塔；本地权重旁保留模型卡来源、配置、SHA与许可，不随客户端分发。

轻量前景研究使用[rembg提供的U2Net-P ONNX](https://github.com/danielgatis/rembg/blob/main/rembg/sessions/u2netp.py)。rembg代码为MIT；[U-2-Net作者说明](https://github.com/xuebinqin/U-2-Net/issues/208)将其代码/模型置于Apache-2.0，同时要求另核DUTS训练数据条件。本项目仅作本地研究候选，保留两份许可证与固定图哈希，未将通用显著性掩码作为已验证叶片分割或批准产品启用。

## YOLO 本地开发对照

胡萝卜开发对照使用Ultralytics 8.3.236及官方YOLO11m COCO预训练权重。软件许可为[AGPL-3.0（固定版本）](https://github.com/ultralytics/ultralytics/blob/v8.3.236/LICENSE)，官方权重许可参见[模型说明](https://docs.ultralytics.com/models/yolo11/)。本地隔离运行库及其附带许可保存在被忽略的`.cache/yolo-runtime`，依赖版本/下载URL/哈希与权重SHA保留在对应实验配方。运行库、第三方预训练权重和本轮开发检查点不随仓库或网页分发；项目自有代码许可不替换其原许可。

## 花生原图及 AgML 镜像

Aishwarya Manvikar（Aishwarya M. P.）、A. Padmanabha Reddy 发布的 [Mendeley Data V3，DOI 10.17632/22p2vcbxfk.3](https://data.mendeley.com/datasets/22p2vcbxfk/3)使用 CC BY 4.0。本轮补取的 [Project-AgML 官方镜像](https://huggingface.co/datasets/Project-AgML/groundnut_leaf_disease_classification_2)引用同一数据 DOI，标注同一许可；镜像不是另一套独立授权，也不受本项目自有代码许可替代。原作者论文为 [Data in Brief 48 (2023), 109185](https://doi.org/10.1016/j.dib.2023.109185)。

镜像 revision、两份原包 SHA-256、原文件名和逐图哈希保留于 `data/peanut/sources/mendeley-22p2vcbxfk-v3/raw-agml/source.json` 与 `images.csv`。JPEG 字节未修改；本项目只增加来源审计、标签映射和外域清单。图片、打包副本及模型权重不随公开仓库分发；后续分发时须保留作者、来源、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)及实际修改说明。原图 3,058 张与原文 3,059 张的差异、处理包隔离和人工抽查范围见[模型与数据现状](docs/model-status.md)。

## Cornell 手持玉米 NLB 数据

Tyr Wiesner-Hanks、Ethan L. Stewart、Nicholas Kaczmar、Chad DeChant、Harvey Wu、Rebecca J. Nelson、Hod Lipson、Michael A. Gore 发布的 [Image set for deep learning: field images of maize annotated with disease symptoms](https://doi.org/10.1186/s13104-018-3548-6)对应 [OSF p67rz 原库](https://osf.io/p67rz/)。原论文的权利说明将数据置于 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)，论文正文另为 CC BY 4.0；本项目保留作者与出处便于科研追溯，不将正文许可与数据许可混为一谈。

本轮仅取得 1,787 张手持原图的原始归档及专家标注，下载地址、发布方 MD5、本地 SHA-256、标注与数量差异保存在 `data/maize/sources/cornell-nlb-handheld-osf-p67rz/source.json`。原包不随公开仓库分发；统计、EXIF 方向和适用边界见[模型与数据现状](docs/model-status.md)。Purdue CD&S 目前只核验公开清单，数据许可尚未明确，未下载图像，不借用 Cornell 的许可。


## PlantVillage 病害标签示例图片

`apps/client/src/static/diseases/` 中下列三张图来自 PlantVillage 作者仓库的 `raw/color`，版本 `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`。署名：PlantVillage，Sharada P. Mohanty、David P. Hughes、Marcel Salathé（数据发布及论文作者；不推定每张照片的个人拍摄者）。

许可依据：[作者数据卡](https://huggingface.co/datasets/mohanty/PlantVillage/blob/main/README.md?code=true)明确标注 `cc-by-sa-3.0`，2026-11-27 核验；对应[作者仓库数据卡](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/README_HF.md)。三张图片按 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)分发，参见[完整条款](https://creativecommons.org/licenses/by-sa/3.0/legalcode)。图片不受项目自有代码的非商业限制替代；再次分发或修改图片时保留署名、来源和许可，并遵守相同方式共享条件，不暗示作者认可本项目。

处理说明：原图均为 256×256 JPEG，总计 48,620 字节，每张小于 100 KB，因此直接复制原字节，无二次压缩、裁剪、颜色调整、去水印或生成修改。已逐张目检，无可见水印或人像。文件名仅作本地重命名，原图链接与 SHA-256 如下。

| 前端文件 | 原始标签及固定版本原图 | SHA-256 |
| --- | --- | --- |
| `tomato_early_blight.jpg` | [Tomato___Early_blight](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color/Tomato___Early_blight/0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B%208389.JPG) | 29b79036b67724f6a76895d17ef1b863ad7a7134e03141b1feb601a591336123 |
| `tomato_late_blight.jpg` | [Tomato___Late_blight](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color/Tomato___Late_blight/0003faa8-4b27-4c65-bf42-6d9e352ca1a5___RS_Late.B%204946.JPG) | 355d9ed5d0212dfc72eeda78118c55966febe086b60ff46fd7702766e92827d3 |
| `tomato_leaf_mold.jpg` | [Tomato___Leaf_Mold](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color/Tomato___Leaf_Mold/0185befe-f0b5-4848-9677-f33c2237f4e9___Crnl_L.Mold%208729.JPG) | d8e929982f75d3bb6b8e0789073634619e3596084a05980597005369552f78dc |

展示边界：这些是离体叶片、受控背景的数据集标签示例，不是本地田间确诊图，也不是模型效果证明。`diseaseExamples.ts` 将来源标签与可见外观描述分开；叶霉病示例的黄绿斑不能替代叶背霉层检查。页面使用者应提供图片署名及来源入口；具体病害知识另据资料卡来源核对。


## 作物图鉴的真实照片

`apps/client/src/static/crop-photos/` 使用真实摄影：九张来源照片来自 Pexels，花生植株叶片来自 Aishwarya Manvikar、A. Padmanabha Reddy 的 Mendeley Data V3（原图 `healthy leaf/IMG_0308.JPG`，CC BY 4.0）；胡萝卜、萝卜照片还使用 Wikimedia Commons 的逐图开放许可素材。拼接图是对应来源照片的派生品，不作为新增独立原图统计。Commons每张原图及派生图的作者、CC BY-SA/CC0等具体许可见逐图JSON，不统一改授项目许可。Pexels 图片按 [Pexels License](https://www.pexels.com/license/) 用于本项目网页与 App 内容：允许下载、使用和修改，不代表作者认可本项目；不将这些图片作为图库或壁纸素材单独出售或再分发。该许可不由项目代码许可替代。

图片作者、原始发布页、下载地址、文件 SHA-256 和处理记录见 [逐图来源清单](docs/crop-photo-sources.json)，中文对应说明见 [模型与数据现状](docs/model-status.md)。图鉴的“实拍图片与署名”入口也提供逐张作者与来源；核验日期以逐图记录为准。

处理仅包括方向校正、裁剪、缩小、JPEG 压缩和两张照片斜切拼接，没有生成、修补或增强植物形态。花生相关衍生图片保留 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名及来源说明；与 Pexels 图片拼接不改变原来源的各自权利。图鉴照片展示植株与收获部位，不作为识别准确率证据，也不暗示同一品种或同一株。原尺寸下载只留本地忽略目录；前端仅包含页面所需的压缩版本。


### Optional local speech recognition

- Runtime: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), Apache-2.0; local tested version 1.12.33. Installed only through the optional `requirements-speech.txt`.
- Weights: SenseVoiceSmall by FunAudioLLM / Alibaba, converted to int8 ONNX by the sherpa-onnx project / Fangjun Kuang. The weights follow the [FunASR model license](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE), **not** the runtime's Apache license or SenseVoice code's MIT license. The official model card explicitly links that model license. The local bundle retains the publisher's LICENSE pointer, full model-license snapshot, model name, source URLs and hashes.
- Publisher bundle: [SenseVoice int8 2024-07-17](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html). Model SHA256 `c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`; tokens SHA256 `f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc`.
- The downloaded bundle and official Mandarin compatibility-test audio remain in ignored local `artifacts/`; they are not distributed in the client. This integration performs audio transcription only and does not identify speakers.


## 多作物病斑示例补充（2026-11-28）

`static/diseases` 新增八张真实数据集照片：小麦条锈/叶锈、玉米普通锈/大斑、花生叶斑组/锈、黄瓜霜霉/炭疽。原有三张番茄示例继续保留原文件、原署名和CC BY-SA 3.0许可。

新增照片的来源、原始标签、作者、许可、原文件名、处理和SHA256详见 [逐图清单](docs/disease-example-sources.json) 与 [模型与数据现状](docs/model-status.md)。小麦来源作者为Zenodo记录中的 **Chaowei Ma**，不能以引用论文的作者表替代数据记录署名；玉米延续PlantVillage作者署名及CC BY-SA3.0；花生Buddhadev Sasmal等、黄瓜Nusrat Sultana等使用各自Mendeley数据集的CC BY4.0。页面对每张图片单独提供署名/来源和许可入口，不把不同来源统一记为PlantVillage。

处理仅为EXIF方向校正、原图等比缩小至最长边640px、JPEG质量84压缩，无裁剪、病斑修补、去水印、锐化或AI生成。展示使用完整缩略图，未把锈斑、黄化、孔洞等外观直接等同确诊；病名沿用作者数据集标签，对应科普另由知识卡来源支持。新增图片的原许可不受项目代码许可替代，不暗示作者认可本产品。

## 胡萝卜外部分割模型研究记录（2026-12-12）

胡萝卜参考叠图采用 [PlantDoctor SegFormer-B4](https://huggingface.co/aungthuhein-dev/plantdoctor-segformer-b4/tree/5d9bd5244c5d3a3502b3c47cb950a30cb1e6d5d4)，作者模型卡声明权重为CC BY-NC 4.0；基础模型仍受 [NVIDIA SegFormer原许可](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/LICENSE)的研究/评估用途条件约束。此候选只用于本机非商业研究试用，没有取得生产发布或商业使用许可；项目代码许可不改授该权重。原模型卡、NVIDIA许可、固定revision与SHA保存在被忽略的本地权重目录；权重未加入Git或客户端。

模型作者声明使用 [PlantSeg](https://doi.org/10.1038/s41597-025-06513-4)，其总体结果不能作为本项目胡萝卜逐类或田间准确率。固定六张输入的摄影者、观察原页、CC BY/CC0等逐图条件与SHA在本地审核报告保留；派生叠图保持原署名，不把科普标签、整图绿色区域或无叠色当作疾病/健康真值。该研究没有取得病原确诊、健康面积或严重度能力的验证；独立临时网页已停用，记录和权重保留。
