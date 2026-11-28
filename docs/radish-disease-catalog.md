# 萝卜与白萝卜病虫害知识目录审计

更新：2026-11-28。实现文件为 `knowledge/cards.json`；本次仅改萝卜原有4卡并新增10卡，其他作物卡保持原内容。萝卜现有 **14条资料：8条病害知识、2条症状参考、4条虫害知识**。这不是14个已验证模型类别，也不声称穷尽萝卜全部病害。

## 寄主与器官

`radish` 指萝卜 *Raphanus sativus*，包括白萝卜及其他萝卜品种；不是胡萝卜 *Daucus carota*（`carrot`）。口语“红萝卜”可能有歧义，继续由已有作物确认逻辑处理，不凭俗名跨寄主检索。

主器官 `organ` 是单一的 leaf/root/stem/whole；`related_organs` 表示还应查看的部位，不另造重复病名。例如黑腐病放在根部与维管束资料，仍提示查看病叶和叶柄。虫害先按 `kind=pest` 分组，与真菌、卵菌、细菌或病毒问题分开。

| ID | 产品名称 | 主器官 / kind | 关键证据与范围 |
| --- | --- | --- | --- |
| radish_black_leaf_spot | 萝卜叶片黑斑症状参考 | leaf / symptom | 原始症状ID保留；不等同链格孢黑斑或黑腐病，见S1 |
| radish_alternaria_leaf_spot | 萝卜黑斑病（链格孢性） | leaf / disease | 北京农技列有黑斑病；大学萝卜手册提供病斑/轮纹/穿孔与残体管理，见S2、S3 |
| radish_cercospora_leaf_spot | 萝卜尾孢叶斑病 | leaf / disease | 北京列出该病；得州农工萝卜手册支持浅色斑心与较深边缘，见S2、S4 |
| radish_downy_mildew | 萝卜霜霉病 | leaf / disease | 查看叶背霜状物及对应叶面；部分根部症状亦有记录，见S2、S5 |
| radish_white_rust | 萝卜白锈病 | leaf / disease | 隆起白疱，与霜状霉层区别；霜霉可同时发生，见S6、S7 |
| radish_mosaic | 萝卜花叶与卷叶症状参考 | leaf / symptom | 不由花叶照片确定病毒种，需排查其他原因，见S1、S2 |
| radish_black_rot | 萝卜黑腐病 | root / disease，另查leaf/stem | 天津卫青萝卜原研究鉴定黑梗病；萝卜根内黑线/黑叶脉参考，见S8、S9 |
| radish_bacterial_soft_rot | 萝卜细菌性软腐病 | root / disease | 水浸状到软烂、可有异味；减少伤口并管理水分，见S10 |
| radish_clubroot | 萝卜根肿病 | root / disease | 根肿、带病土壤传播与非十字花科轮作；不能与根癌混名，见S11、S12 |
| radish_black_root | 萝卜黑根病（境外资料参考） | root / disease | 根表裂口/侧根附近褐黑收缩与向内放射状变色；仅境外鉴别参考，见S13 |
| radish_flea_beetle | 萝卜跳甲取食痕 | leaf / pest，另查root | 保留原ID；孔洞须结合虫体，不能升级为某一跳甲种，见S2、S14 |
| radish_aphids | 萝卜蚜虫危害 | leaf / pest | 活虫聚集、卷叶/蜜露与天敌；防蚜不等于治愈病毒，见S2、S15 |
| radish_imported_cabbageworm | 萝卜菜青虫危害 | leaf / pest | 结合幼虫形态、叶背和取食范围，不仅凭咬孔，见S2、S16 |
| radish_diamondback_moth | 萝卜小菜蛾危害 | leaf / pest | 低龄透明取食窗、后期孔洞，虫体/薄茧须一并看，见S17、S16 |

## 原源核验

以下均为政府农技、大学推广或原作者研究；引用症状与非剂量农业管理，不把境外或历史药剂说明转成当前中国产品登记。

- **S1** [Hasan等，Smartphone image dataset for radish plant leaf disease classification from Bangladesh](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754492/)，Data in Brief，2024-12-27。其3.1节介绍Black leaf spot时提到 *Xanthomonas campestris* pv. *armoraciae*，并没有对每张照片逐一提供病原检测。国内常用的链格孢黑斑知识与这一来源类别不应自动合并；文中把跳甲归入“disease”的表述也不照搬为生物学分类。
- **S2** [北京市农业农村局：秋茬露地萝卜病虫防控指导意见](https://nyncj.beijing.gov.cn/nyj/zwgk/ztgk/zwbhxx/543403301/index.html)。正文列霜霉、黑斑、尾孢叶斑、黑腐、病毒及菜青虫、小菜蛾、蚜虫、跳甲等；支持本轮国内目录与田园清洁原则，不代表河南当季发生调查。正文未给完整发布日期，未据搜索引擎相对日期编造日期。
- **S3** [OSU/WSU/Idaho大学推广手册：萝卜Alternaria Diseases](https://pnwhandbooks.org/plantdisease/host-disease/radish-raphanus-sativus-alternaria-diseases-black-spot-gray-leaf-spot-pod-spot)，2026年3月修订。用于萝卜病征和残体/轮作管理；不把某种链格孢固定为用户样本的病原。
- **S4** [Texas A&M AgriLife：Radish](https://plantdiseasehandbook.tamu.edu/food-crops/vegetable-crops/radish/)。核对原站检索可见的Cercospora病征段；直接页面访问本轮返回403，未绕过访问限制。只采用可核对的萝卜叶斑形态与清洁、轮作原则，不采用段落中混杂的“bacterium”字样或温度数字，不强定本地尾孢种。
- **S5** [明尼苏达大学：Radish—Spots on leaves](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/radish/leavesspots.html)。用于萝卜霜霉及相似叶部表现。
- **S6** [农业农村部公报2019年第4期，特色小宗作物病虫害群组附表](https://www.moa.gov.cn/nybgb/2019/201904/201906/P020230619523896833833.pdf)。附表把萝卜列入白锈、黑斑、尾孢等寄主范围；这里只作病害/寄主对应证据，不把群组延伸当作具体农药已登记。
- **S7** [OSU等大学：Radish—White Rust](https://pnwhandbooks.org/plantdisease/host-disease/radish-raphanus-sativus-white-rust)，2026年3月修订。白锈是类真菌生物引起的问题；不借用小麦锈病药剂或诊断。
- **S8** [贲海燕等：卫青萝卜黑腐病病原鉴定及防治药剂的筛选](https://www.cnveg.org/CN/10.19928/j.cnki.1000-6346.2023.5055)，中国蔬菜，2024-02-01，DOI10.19928/j.cnki.1000-6346.2023.5055。天津农科院、中蔬所等对当地黑梗病作形态、致病与分子鉴定，确定 *X. campestris* pv. *campestris*；该研究不能替代用户样本鉴定，其候选药剂试验不直接成为本卡处方。
- **S9** [明尼苏达大学：Radish—Black lines within root](https://apps.extension.umn.edu/garden/diagnose/plant/vegetable/radish/rootblacklines.html)。用于根内、叶脉和叶柄的连贯观察；与普通叶片黑点区别。
- **S10** [OSU等大学：Radish—Bacterial Soft Rot](https://pnwhandbooks.org/plantdisease/host-disease/radish-raphanus-sativus-bacterial-soft-rot)，2026年3月修订。支持软烂症状、减少损伤及水分管理；未照搬境外产品与用量。
- **S11** [上海市农委/上海三农服务热线：根肿病管理](https://nyncw.sh.gov.cn/bwbdzzl/20190220/0009-115115.html)，正文日期2018-04-28。支持萝卜等十字花科寄主、轮作与土壤/农具传播管理；未复制石灰和土壤药剂数量。
- **S12** [OSU等大学：Radish—Clubroot](https://pnwhandbooks.org/plantdisease/host-disease/radish-raphanus-sativus-clubroot)，2026年3月修订。用于萝卜根部膨大及带病土/水流管理。与林木冠瘿/根癌文献分开。
- **S13** [OSU等大学：Radish—Black Root](https://pnwhandbooks.org/plantdisease/host-disease/radish-raphanus-sativus-black-root)，2026年3月修订。保留 *Aphanomyces raphani* 的境外记录；不推断河南流行程度，也不把“黑根”与“黑腐”当同义词。
- **S14** [明尼苏达大学：Flea beetles](https://extension.umn.edu/garden-and-home/yard-and-garden/yard-and-garden-insects/flea-beetles)。跳甲取食痕不能确定所有照片中的成虫种。
- **S15** [明尼苏达大学：Aphids in home yards and gardens](https://extension.umn.edu/garden-and-home/yard-and-garden/yard-and-garden-insects/aphids)。用于虫体、取食/蜜露及天敌观察；当地发生程度不转成中国阈值。
- **S16** [明尼苏达大学：Caterpillars on cole crops](https://extension.umn.edu/garden-and-home/yard-and-garden/yard-and-garden-insects/caterpillars-on-cole-crops)。寄主明确含radish，用于菜青虫等形态及取食观察；不转用境外施药阈值。
- **S17** [上海市农技推广中心：小菜蛾的识别和防治](https://nyncw.sh.gov.cn/nyjs/20181121/0009-107437.html)，正文日期2018-11-19。用于萝卜寄主、小菜蛾虫体和透明取食窗，不将上海世代数照搬河南。

所有卡记录 `publisher`、`region`、`accessed_at` 及完整日期或 `date_note`。鉴别与拍摄提示是依据已知受害器官/症状安排的观察线索，不能视为照片的硬判定规则；如软烂、发黑、根肿或卷叶均可能有共存或相似原因。本次不增加药剂剂量、浓度、施用次数、安全间隔或产品登记声明。

## 知识条目与模型能力分开

知识条目能被检索，不代表模型已经训练过或可自动诊断。历史萝卜实验只含四标签：`healthy`、`radish_black_leaf_spot`、`radish_downy_mildew`、`radish_flea_beetle`；留叶测试未过门槛，当前没有启用的萝卜病虫诊断模型。`radish_mosaic` 只是来源症状参考，因原数据仅能形成两个保守同叶组，本轮没有训练它。其他新增知识ID也没有经过本轮模型训练。

16类作物识别中的 `radish` 是物种层级；识别成萝卜，不等同识别病原或判健康，也不仅凭叶片确定白皮品种。资料库与能力弹窗必须继续依据**服务端该作物自己的ready状态及exact label ID**显示自动识别范围，不能按卡片数、`kind=disease`或病名相似来推断。

为兼容已有识别记录，原4个ID不改。尤其 `radish_black_leaf_spot` 的识别记录仍取症状参考卡，绝不自动别名到 `radish_alternaria_leaf_spot` 或 `radish_black_rot`。新增 `kind` 只区分知识的病害/症状/虫害性质，不是“已确诊”或“模型ready”标记。

## 验证

`tests/api/test_knowledge_retrieval.py` 与 `tests/api/test_radish_knowledge_catalog.py` 共74项通过，覆盖白萝卜/胡萝卜检索边界、症状ID不升格病原、叶/根主器官、虫害独立、证据URL与行动索引完整性。知识扩充不修改病害模型；另行训练的叶片物种候选最终未过验收，见 `docs/crop-leaf-recognition.md`。现用模型未替换；用户的groups.py/wheat_review.py保留原改动。目录与UI已云端发布，记录见 `docs/releases/2026-11-28-leaf-catalog.md`。
