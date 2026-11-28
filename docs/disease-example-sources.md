# 多作物病斑示例图片

2026-11-28 从本机已经许可审核的原始来源文件中选取8张真实照片，与原3张番茄PlantVillage照片组成11张示例。页面按作物横向筛选，并横滑浏览，不因新增病种增加一屏多行选项。默认前4项分别是小麦、玉米、花生、黄瓜，后续仍可查看番茄。

| 作物与知识卡ID | 原作者标签 | 来源/作者 | 许可 |
| --- | --- | --- | --- |
| 小麦 `wheat_stripe_rust`、`wheat_leaf_rust` | Stripe Rust、Leaf Rust | [Zenodo Wheat Dataset 15621359](https://zenodo.org/records/15621359)，Chaowei Ma | CC BY 4.0 |
| 玉米 `maize_common_rust`、`maize_northern_blight` | Corn_(maize)___Common_rust_、Corn_(maize)___Northern_Leaf_Blight | [PlantVillage作者仓库](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color)，Sharada P. Mohanty、David P. Hughes、Marcel Salathé | CC BY-SA 3.0 |
| 花生 `peanut_leaf_spot`、`peanut_rust` | LEAF SPOT (EARLY AND LATE)、RUST | [Mendeley x6x5jkk873 v2](https://data.mendeley.com/datasets/x6x5jkk873/2)，Buddhadev Sasmal、Arunita Das、Krishna Gopal Dhal、Belal Saheb、Ruba Abu Khurma、Pedro A. Castillo-Valdivieso | CC BY 4.0 |
| 黄瓜 `cucumber_downy_mildew`、`cucumber_anthracnose` | Downy Mildew、Anthracnose | [Mendeley y6d3z6f8z9 v1](https://data.mendeley.com/datasets/y6d3z6f8z9/1)，Nusrat Sultana、Sumaita Binte Shorif、Morium Akter、Mohammad Shorif Uddin | CC BY 4.0 |

逐图原文件名、来源URL、许可URL、原图和前端图SHA256、大小、处理和抽查说明在 [disease-example-sources.json](disease-example-sources.json)。小麦署名直接核对Zenodo metadata.creators，`Chaowei Ma`为该记录作者；数据集的许可也由记录metadata.license确认为cc-by-4.0，不使用论文作者表替代来源身份。Mendeley两个数据集的官网本轮再次核对作者、标签和CC BY4.0。

所选原图均经目检：主体与来源标签一致，能辨认可见异常；未见数字水印、人像或拼图。黄瓜仅使用`Original Image`目录，不使用发布者另包的增强图片。花生叶斑沿用原作者“早晚叶斑混合”标签，只关联叶斑病组，不硬拆成早斑、晚斑两类。

原始文件继续只保存在忽略目录；前端复制品统一做EXIF方向校正、等比缩小至最长边640px、JPEG质量84压缩。新增8张合计322,985字节，原3番茄JPEG字节未改变。JPEG资源没有裁剪、修复、锐化、合成或AI病斑。卡片显示使用等比居中填充，裁去部分外围；逐图检查主要病斑仍完整可见，小麦条锈病的细叶约放大1.6倍。原图入口保留完整照片。图片分别按原CC BY4.0或CC BY-SA3.0分发；各图片的许可不被项目自有代码条款替代。

这些是作者数据标签的外观参考，不是本项目重新鉴定的确诊病例，也不是分类模型准确率证明。界面中外观描述只说可见条带、色斑或穿孔，不由单张图片推断病原；点击知识卡阅读具体症状与鉴别依据。

本轮另补3张萝卜真实叶片图：黑斑、霜霉来源标签、跳甲取食痕。来源为 [Mendeley s973cz2jcd v1](https://data.mendeley.com/datasets/s973cz2jcd/1)，作者 Mohammad Rifat Ahmmad Rashid、Mahamudul Hasan、Raiyan Gani、Taslima Khan Tarin、Raka Kamara、Sheikh Fajlay Rabbi，CC BY 4.0。仅从已冻结清单的训练集选图，未查看或使用验证/测试照片挑示例。三张共63,833字节，EXIF校正、最长边480px、JPEG78，保留完整画面，无AI改图。原图逐文件SHA已与原作者记录对应；重建脚本为 `scripts/build-radish-disease-examples.py`。

原作者对“Black leaf spot”的病原说明与常见命名存在歧义，因此本项目只称“叶片黑斑（来源标签）”，不将其硬对应为某种已确证的细菌或真菌病。胡萝卜OPTIMA原RGB有明显工业相机偏色且病斑细小，本轮未将其充作直观症状图；真实作物和根部照片已单独收入作物图鉴。知识示例的存在不表示对应模型已经通过验收或开放。
