# 作物图鉴图片说明

这组图鉴使用真实照片，不使用 AI 生成的作物形态。每个作物以两张实拍照片展示植株（或叶片）与收获部位；斜切只是排版，不表示同一株、同一品种或同一地点。

| 作物 | 植株照片作者与发布页 | 收获部位照片作者与发布页 |
| --- | --- | --- |
| 小麦 | [Chaos Tyrone · Pexels](https://www.pexels.com/photo/field-of-wheat-23391538/) | [Evgeniya Kuzmina · Pexels](https://www.pexels.com/photo/ripe-wheat-field-10924605/) |
| 玉米 | [#D67 HUNTER · Pexels](https://www.pexels.com/photo/lush-green-corn-field-in-summer-light-35067651/) | [mali maeder · Pexels](https://www.pexels.com/photo/yellow-corn-547263/) |
| 花生 | [Aishwarya Manvikar、A. Padmanabha Reddy · Mendeley Data V3](https://data.mendeley.com/datasets/22p2vcbxfk/3)，原图 `healthy leaf/IMG_0308.JPG` | [shattha pilabut · Pexels](https://www.pexels.com/photo/close-up-photo-of-peanuts-135755/) |
| 黄瓜 | [Mariya Muschard · Pexels](https://www.pexels.com/photo/close-up-photo-of-a-green-cucumber-on-a-stem-9020085/) | [Lo · Pexels](https://www.pexels.com/photo/cucumber-2329440/) |
| 番茄 | [bacho nadiradze · Pexels](https://www.pexels.com/photo/potted-green-tomato-plant-growing-in-room-on-windowsill-7208483/) | [Eric Nixon · Pexels](https://www.pexels.com/photo/close-up-shot-of-a-tomatoes-9889794/) |

九张 Pexels 照片按 [Pexels License](https://www.pexels.com/license/) 用于网页与 App 内容，花生叶片按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。该花生原图来自已核对作者数据 DOI 的 Project-AgML 官方镜像，版本 `bc2dda7f693d784900d73bba4a1bf8c4cad868fd`；镜像不构成另一套独立授权。

逐图下载来源、文件哈希和操作记录保存在同目录的 `crop-photo-sources.json`。处理包括方向校正、方形裁剪、缩小和压缩；图鉴卡片另外进行斜切拼接。没有生成补画、改变颜色或去水印。补充根菜后，当前 14 张单图和 7 张拼图共约 613 KiB，原尺寸下载留本地 `.cache/crop-photo-review`，不随前端分发。

图鉴目录的增加不代表模型已支持该作物；实际识别范围仍从服务端模型标签读取。

## 胡萝卜与萝卜补充（2026-11-28）

| 图像 | 作者与原页面 | 图像及本项目裁剪版许可 |
| --- | --- | --- |
| 胡萝卜带叶植株/收获形态 | [Assianir · Arancione verde](https://commons.wikimedia.org/wiki/File:Arancione_verdeIMG_0422.JPG) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| 胡萝卜根部 | [Susan Slater · 76 - CIMG1597](https://commons.wikimedia.org/wiki/File:76_-_CIMG1597.jpg) | CC BY-SA 4.0 |
| 萝卜带叶植株 | [Bùi Thụy Đào Nguyên · Củ cải trắng](https://commons.wikimedia.org/wiki/File:C%E1%BB%A7_c%E1%BA%A3i_tr%E1%BA%AFng.jpg) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| 白萝卜根部 | [Daderot · Harbourside Market](https://commons.wikimedia.org/wiki/File:Daikon_-_Harbourside_Market,_Wellington,_New_Zealand_-_DSC09775.jpg) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

四张输入是已取得并审阅的官方缩放实拍图，记录实际输入SHA和原页面；原尺寸文件字节未重新验证。新增四张360×360单图及两张560×360斜切拼图，处理仅方向校正、裁剪、缩放、JPEG压缩和既有白色斜切缝，不生成或补画作物。胡萝卜拼图按CC BY-SA 4.0提供，萝卜拼图按CC BY-SA 3.0提供；这些图像许可独立于项目代码许可，使用图像衍生物时须保留上述署名、来源及相同方式共享要求。

可用 `scripts/build-root-crop-photos.py` 从本地冻结来源恢复六张资源。图鉴展示实物形态，不作为病害健康标签或独立模型精度证据。
