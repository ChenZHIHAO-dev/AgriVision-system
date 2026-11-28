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

逐图下载来源、文件哈希和操作记录保存在同目录的 `crop-photo-sources.json`。处理包括方向校正、方形裁剪、缩小和压缩；图鉴卡片另外进行斜切拼接。没有生成补画、改变颜色或去水印。当前 10 张单图和 5 张拼图共约 425 KiB，原尺寸下载留本地 `.cache/crop-photo-review`，不随前端分发。

图鉴目录的增加不代表模型已支持该作物；实际识别范围仍从服务端模型标签读取。
