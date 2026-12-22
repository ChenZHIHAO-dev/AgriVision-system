# 数据集管理约定

继承根约定和 `ml/AGENTS.md`。本文件是 `data/` 内唯一入 Git 的协作规则；图片、清单与本地索引继续忽略。

## 一份原始来源，清单表达派生关系

- 按任务/作物管理：`crop-identification/` 是作物种类识别；`wheat/`、`maize/`、`peanut/` 等是对应作物病害。作物身份标签与病害标签分开。
- `sources/<来源ID>/` 保存该来源/发布版本的一份原始身份、作者标签、许可及哈希。镜像或重新下载不是新来源；先核对已有记录，不再复制整套原图。
- 原始压缩包与解压内容属于同一来源。记录哪一份是保留原件、哪一份是可再生缓存；删除前检查所有引用，不能据文件夹名字猜测。
- `review/` 保存审核、去重、同植株/叶片/观察组和标签映射决定，保留原标签及排除理由。
- `prepared/` 保存唯一当前规范清单。优先直接引用原图，在读图时完成 EXIF/RGB/缩放/补边；确有需要时只维护一份可再生工作图缓存。
- 新方案、筛选、重分配与增强不创建 `dataset-v2/images`、`A-processed-2` 等整套图片副本。用小型清单/配方记录父清单、源图路径与哈希、处理参数、输出身份及用途。
- 旧冻结方案保留清单、审核决定和必要配方即可；新清单引用原图或唯一工作图。不得覆盖旧清单冒充同一实验，也不因清理而删除仍被引用的原件。
- 数据增强默认在线进行；不把增强图当新增独立叶片或拆到另一划分。来源自带增强图且母图身份不清时先隔离。

## 路径与划分

- 先核对 `data_root`，再解释 manifest 的 `path`。萝卜目前以项目根为根；胡萝卜检测以 `data` 为根；多数病害工作图以 `prepared/images` 为根。
- 保留原路径以兼容现用模型和冻结实验。本次规范不要求搬动原图、改标签、重划数据或复制另一套工作集。
- train/val/test 以固定清单为准，同组与相同原图不得跨划分；跨任务复用图像时也记录最终集身份，避免将病害测试图用于作物识别训练后宣称全链路独立。
- `evaluation/`、人工回归图和知识参考不是自动可用训练集。已见外域错例转开发资料后，后续独立验收需要新来源。
- 学习更多类别前先核对物种/病种/器官的定义、独立组数、来源和许可。叶片、果实、根、整株分别记录；器官和拍摄角度不随意变成新的作物类别。
- 没有作者阴性标注的图片不能因为检测器未画框就标成健康。缺失病种不能通过改标签或添加知识卡补齐。

## 2.0 原始数据准入

- 先按作物列常见病害/虫害/非病原症状及器官，再核对现用标签与缺项；训练标签不能由资料页数量代替。不按国家硬性筛掉同作物同症状资料，托管平台不代表采集地点；地域、品种、设备和场景作为来源属性记录。
- 公共数据集、农技/高校科普、博客和公开网页都可进入候选。逐图保留原页、作者、原始病名、许可/使用条件与审核状态；一篇文章可能包含多病种、对照图或示意图，不给整页图片自动赋同一标签。来源或真值未核实的保留作参考/待审，不标训练已就绪。
- 增强前统计可用原图、精确重复、独立/保守采集组、来源及各类别覆盖。来源原图、缩放/裁剪图和增强图有父子关系，不相加为独立样本；跨作物共用来源只保留一个物理来源目录，其余清单引用。
- 新来源候选见 `configs/datasets/v2-candidates.json`；候选登记、元数据取得、原图下载、人工审核、进入固定清单是不同状态。数据先整理，之后才决定增强配方与模型；合成图/伪标签仅在可追溯和审核后参与训练，不进入真实验证/验收集。

## 3.0 清理后的数据集：以清单管理

清理后的数据按本节管理；此前各作物目录下的`sources/`、`review/`、`prepared/`保持原样，供现用模型和冻结实验引用。

- 目录：`_downloads/`只读归档；`catalog/`存`sources`、`taxonomy`、`assets`；`reviews/<crop_id>/`存逐票与裁决（JSONL）；`datasets/<task>/<crop_id>/<版本>/`存下列文件，跨作物用`all`；`quarantine/`只放原因和引用；`cache/`存可重建缓存。
- 版本目录的文件：
  - `manifest.jsonl`：逐图清单，每行一个样本，带本节列出的全部字段。
  - `splits.json`：按用途列出样本ID（`train`、`dev`、`reference`）。
  - `stats.json`：按类别、来源和状态的行数，每类保守/近重复组数及分组依据，以及按组均衡抽样时每张图片的期望抽取次数；真实独立采集身份未证实时独立采集数为`unknown`或`null`，不能把组标识数量当作已核实独立样本数。
  - `provenance.json`：输入文件及其SHA256、构建脚本、所应用的规则和校验结果。
  - `rescan.json`：对生成结果的查重复扫记录，包括与各受保护清单的命中、保护性隔离和开发验证行的暴露标记。
  - `evaluation-list-map.jsonl`：外部评估清单逐行对应到当前清单的哪一行、什么用途，或说明它不在当前清单里。
  - `fingerprint-gap.jsonl`：外部评估清单里找不到现成指纹的原件。
  - `freeze.json`：冻结记录，列出目录内其余文件的SHA256和`training_allowed`；只在正式构建时写出，诊断副本没有这个文件。
- 版本写作`vYYYYMMDD-NN`，新版本不覆盖已发布版本。
- 训练准入独立于构建：`export`只读导出待独立审核的执行身份，真实独立审核者签发后由`sign`在实际核对的版本目录向`admission.jsonl`追加记录，历史全部保留；已有准入记录的版本禁止用不同输入或`--force`重建，冻结标记不因签发而改写。
- 准入以按用途核实的来源证据为依据，研究与发布候选分别声明并绑定；来源版本通过显式一对一映射绑定来源表记录及原始证据的内容哈希，缺失、歧义或冲突不放行。证据、执行源码、配置、权重、清单或开发分母变化后须重新独立审核和签发。
- 两入口共用`ml/agrivision_ml/source_evidence.py`的`agrivision-source-evidence/1`契约。调用方配置/显式映射固定`source_version`、`source_release`、`publication_id`和`catalog_record_sha256`（对规范化结构化记录的SHA256，不是来源表文件哈希）；不猜测来源别名或发布身份。来源表行的`source_identity`携带相同三项身份、`publication:{path,sha256}`和`originals_manifest:{path,sha256}`。发布JSON的schema为`agrivision-source-publication/1`，固定相同身份、原件清单引用与`use_evidence`逐用途的非空`path/sha256`列表。原件JSONL逐项固定`source_version/path/sha256`；声明归档时还须绑定`archive/member/archive_sha256`，裁剪时绑定`crop_box`，可用的`source_group/source_url`按原字面保留核对。工作图摘要不能代替已有父原件摘要；不读取原件媒体来补造身份。任一拟用原件、版本、发布身份或预期摘要错绑/缺失时源级失败封闭，按未知处理；多来源合并的目录项不能把一个版本的授权串用到另一版本。
- `allowed_uses`每个允许项须独立给出`value`、`scope`、`clause_location`、`rights_holder`、`conditions`、`evidence_date`及公开`evidence_file`（字符串或路径列表，兼容`evidence`路径列表和旧`evidence_path`）。同时提供的路径字段须为相同集合且无重复，冲突时无论value为何都拒绝；`evidence_sha256`逐路径的预期SHA256必须齐全，并与该来源固定发布JSON的实际用途证据及显式映射相符，不从当前字节补预期摘要。缺失按未知，不因许可字符串或旧rights_status放行；初始化证据文件存在也不等于许可实质已经核实。
- 开发资格逐行记录样本ID、排除原因、证据和分母哈希，保留原清单的用途及暴露历史；隔离、待审、未决反对、缺权利或缺有效质量标签证据的行不用于选型评分，空开发集或缺目标类时阻断正式对照。诊断和正式入口共用资格判断；候选采样模拟不构成真实准入。
- 身份：命名用稳定的小写snake_case；原文件不改名、不复制第二套图片。原件以SHA256标识；样本ID由来源版本、归档成员路径、原件哈希及裁框派生，并保留多来源关系。
- 清单字段，缺失写`unknown`，不伪造独立组：样本与父图ID；来源版本及定位；许可与用途；SHA256、pHash及算法版本；近重复组、植株或会话组；日期和地块（可用时）；原标签、标准作物/器官/病种及映射版本；拍摄类型、质量、症状；裁框坐标；是否盲审；每票引用及支持/反对/弃权数；审核人或模型版本与时间；裁决依据与原因；标签证据等级；状态；任务用途；split；历史训练、选型、评估的暴露情况及版本。
- 审核状态与用途分开记录。状态：`pending`待审、`review`待复核、`accepted_proxy`机器支持的来源标签、`verified`有可追溯的人工专业或可靠细标依据、`quarantine`存疑、`excluded`不适用。用途：`train`、`dev`、`calibration`、`test`、`reference`。
- 可训练的行须同时满足：状态为`accepted_proxy`或`verified`；许可允许；任务与器官匹配；质量合格；语义明确；无未解决冲突；去重和分组通过；未触及保护集；用途为`train`。代理标签单独统计并做去除对照，不作为正式验收的真值。
- 新构建使用版本化的`allowed-uses-v1`规则：`catalog/sources.jsonl`每个`dataset_id`的`allowed_uses`按`local_analysis`、`training`、`distribution`、`deployment`分别声明`value`（`allowed`、`not_allowed`、`unknown`）和`scope`（`research_only`、`production`、`unrestricted`）。每个允许项须有非空的路径、`clause_location`、`rights_holder`、`conditions`、`evidence_date`，并保留`note`说明。路径兼容`evidence_file`、`evidence`和旧`evidence_path`；同时提供时规范化路径集合须相同，重复或冲突一律拒绝，包括unknown/not_allowed项。每用途须有完整`evidence_sha256`预期摘要映射；路径须在根内、现存、摘要相符，并与固定发布记录的该用途证据列表一致。缺字段、缺用途或允许项缺证据均按未知处理，原`rights_status`保留且不构成许可。有效本地分析权不是允许而其他项声明允许时，来源表自相矛盾，停止构建。脚本只读取和校验，不补写权限或从当前字节补预期摘要。
- 两入口共用`ml/agrivision_ml/source_evidence.py`的`agrivision-source-evidence/1`契约。调用方配置/显式映射固定`source_version`、`source_release`、`publication_id`和`catalog_record_sha256`（对规范化结构化记录的SHA256，不是来源表文件哈希）；不猜测来源别名或发布身份。来源表行的`source_identity`携带相同三项身份、`publication:{path,sha256}`和`originals_manifest:{path,sha256}`。发布JSON的schema为`agrivision-source-publication/1`，固定相同身份、原件清单引用与`use_evidence`逐用途的非空`path/sha256`列表。原件JSONL逐项固定`source_version/path/sha256`；声明归档时还须绑定`archive/member/archive_sha256`，裁剪时绑定`crop_box`，可用的`source_group/source_url`按原字面保留核对。出现`source_path/source_sha256`派生原件字段时调用方必须提供显式`source_root`，缺失不猜工作图根。工作图摘要不能代替已有父原件摘要；不读取原件媒体来补造身份。任一拟用原件、版本、发布身份或预期摘要错绑/缺失时源级失败封闭，按未知处理；多来源合并的目录项不能把一个版本的授权串用到另一版本。
- `research`要求训练权允许且范围覆盖研究；`production_candidate`要求训练、分发、部署三项均允许且范围为`production`或`unrestricted`，不把覆盖计数当作签发或发布授权。所需用途未知记录`权利待核`，不允许记录`权利不允许`，注明实际阻断用途。配置和`provenance.json`记录权利、审核和来源证据契约版本，构建前先报告类别与来源覆盖；玉米`v20261222-04`的历史等价对照仅用旧规则诊断，不能据此放行当前准入。
- 先按父图、连拍、同株及近重复的连通组隔离，再划分和增强；不因看过模型分数而移动难例。
- 逐图判断由多个不看来源标签的模型审核完成并投票：至少两个不同模型明确支持来源标签且没有未解决的反对才保留；逐票记录模型身份、版本和未看来源标签的声明，同模型多轮只计一个模型，轮次名或统一审核者说明不构成独立身份。当前规则`independent-models-v1`还要求绑定样本SHA256（裁剪样本另绑定所选裁框）、带引用、审核者和时间的正向质量通过记录；缺身份、支持不足或质量unknown保持待审/待复核，不进入训练用途。有病症但病种未定、类别疑似冲突的隔离；不自动改标。看起来健康的图片只从病害标签中剔除，合格来源的健康标签保留。历史轮次规则仅供通用入口显式`legacy`加`--allow-invalid`的旧版等价诊断，不能用于当前候选。

## 检查与记录

- `scripts/audit_dataset_layout.py` 只读核对现有清单与来源关系，不复制图片、不重划、不自动删除。
- `scripts/build_maize_clean_manifest.py` 用已记录的审核结论、冻结的查重提案和现有指纹合成 3.0 清单；它只读输入，不计算指纹，产物不构成训练准入，`--allow-invalid` 只在 `docs/local/` 下生成不可训练的诊断副本。
- `scripts/build_clean_manifest.py`从`configs/datasets/clean-manifest/`读取作物配置，复用玉米入口的身份绑定、保护传播、查重和清单格式；`--report-only`只读报告。缺少冻结提案时，只有配置了现有盘点/查重证据的`--allow-invalid`诊断可以写入`docs/local/`，须记录未冻结且全行不可训练；不得写入正式位置或签发。正式目录已有`freeze.json`或签发记录时一律拒绝重建，`--force`不例外，须使用新版本。
- 原件根从配置到provenance再到接收入口始终按同一显式值核对；缺失、null、unknown、纯空白不得在写出时用`data_root`或默认空串补齐，provenance记为null。有效显式根（包括表示仓库根的空串）原样保留；诊断元数据只读核对不构成训练准入，不伪造freeze或修改诊断标记来通过接收检查。
- `scripts/inventory_training_data.py` 再生 `INVENTORY.json`；使用说明与模型现状分别维护在根 README 和 `docs/model-status.md`，不再生成多份人读映射。
- 新增数据处理应有明确输入与单一输出位置，默认拒绝覆盖不同身份的已有输出。先预演再执行；用途或父子关系不明时问用户。
- 临时审核图、进展与整理报告写入项目根 `docs/local/`；可再生缓存不当作原始资料保留多份。
