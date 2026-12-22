# PhotoCull（MVP）

本地优先、专注连拍与延时序列的智能选片工具。当前仓库完成 **P0 核心引擎 + CLI 闭环**、**P1 GUI 与选片增强**，并落地 **P2 增量（双机位对齐建议、预检分组预估、闪光统计、个性化权重、实验性美感评分、人物聚类与人物筛选、核心界面中英文切换）**：

```
预检 → 导入(配对/去重/双卡关系) → 自动分组(场景/连拍/延时/HDR/全景)
     → 检测评分(清晰度/闭眼/查重/曝光/运动模糊/构图/对焦回退) → 组内决策/撤销
     → XMP sidecar 预检/合并/备份/导出 → 选片报告
```

设计文档：[docs/design.md](docs/design.md)；数据模型：[schema.sql](schema.sql)。

## 环境

- Python 3.10+（已在 3.12 验证）
- 依赖：`Pillow`、`numpy`、`opencv-python`；GUI 另需 `PySide6-Essentials`（见 `requirements.txt`）
- 可选：`exiftool`（RAW 内嵌预览、MakerNotes 对焦点）；`mediapipe`（闭眼检测）；本地 ArcFace ONNX（人物聚类，模型不随包分发）

## GUI（P1）

```powershell
python -m pip install PySide6-Essentials
python -m photocull.gui --root D:\photos
```

- **导入工作台**：顶栏双卡状态（备份/分工/溢出/双机位，可手动调整）、左栏来源、中栏四维分类（日期/设备/镜头/闪光 + 叠加筛选，支持分类汇总/分列视图/交错视图三种模式）、右栏缩略图与统计、底栏预设/模板/配对/去重/自动分组/预检/导入；导入规则可保存为命名预设并随时加载/删除；“对齐建议”通过时间分布互相关估计双机位偏移，确认后才应用；预检显示预计场景/连拍/延时/组照数；勾选“复制到”可按模板复制落盘（原图不动，冲突加序号）。
- **连拍对比**：2/3/4 宫格、同步缩放与平移、全分辨率 1:1、差异闪烁（峰值帧交替）、焦点热区（点击或 Shift 拖拽框选同步放大）、2560px 代理图、AI 峰值标记、闭眼/重复/曝光/运动模糊/构图提示/对焦缺失徽标、组内缩略图、AI 理由与置信度、单张/整组决策、撤销、导出 HTML 选片报告；支持分组重命名与“保护本组”，保护后自动重分组不会覆盖该组。P2 增加“人物聚类”后台任务与“人物”下拉筛选，只看包含所选人物的照片，不改变决策；“管理人物”可重命名、合并同一人的多个簇或删除误检，并支持“自动命名”和“撤销自动命名”；“命名记忆…”可查看本机跨项目记忆，支持改名、遗忘与清空。对比页“机位”下拉按序列号优先、否则型号、最后为 unknown 筛选；同型号且无序列号的机身无法区分，跨机位手动组会在标签中列出涉及机位。
- **评分设置**：七个维度开关与权重编辑（美感为实验性维度，默认关闭），提供默认/人像/活动/风光/延时权重预设，保存到项目库 `settings`，可一键重新评分；“从决策学习权重”会依据项目内保留/淘汰记录给出个性化权重建议，确认后才填入。
- 快捷键：`P` 保留、`X` 淘汰、`M` 待定、`1—5` 星级、`Space` 1:1、`D` 差异闪烁、`←/→` 切组、`F` 隐藏侧栏、`Ctrl+Z` 撤销。
- 会话恢复：重开自动回到上次分组、宫格数量与活动面板；导入工作台草稿（来源/偏移/模板/复制选项）也会恢复。
- 语言：页签右上角可切换中文/English，核心控件即时切换并写入 `settings.language`；人物聚类、自动命名、撤销、导入工作台、评分设置的状态/预检/学习权重等动态提示通过 `tr_dynamic`（模式匹配）与带占位符的 `tr` 模板翻译，用户数据与未收录文本保持原文。
- 资源与可访问性：代理图缓存上限 512MB、全分辨率缓存上限 256MB（当前宫格始终保留）；关键控件带可访问性名称/说明与键盘焦点样式。

## CLI 快速开始

```powershell
cd d:\yanjing\photocull

# 1. 预检（只看统计，不改任何文件）
python -m photocull.cli --root D:\photos precheck D:\photos\card1 D:\photos\card2

# 1b. 双机位互相关偏移建议与分组预估（只预检，不写数据库）
python -m photocull.cli --root D:\photos precheck D:\photos\card1 D:\photos\card2 --align --preset event

# 2. 导入（默认原地索引，不移动原图；--group 导入后立即分组）
python -m photocull.cli --root D:\photos import D:\photos\card1 D:\photos\card2 --yes --group --preset event

# 2b. 复制并按模板落盘（可选；来源原图不动，冲突自动加序号）
python -m photocull.cli --root D:\photos import D:\photos\card1 --yes --copy-to E:\library --template "{shoot_date}/{camera}/{lens}" --name "{shoot_date}_{stem}"

# 2c. 导入时显式应用互相关偏移建议（其他来源相对首个来源）
python -m photocull.cli --root D:\photos import D:\photos\card1 D:\photos\card2 --yes --align --group

# 3. 检测评分（内嵌预览/缩略图缓存到 .cullcache/previews）
python -m photocull.cli --root D:\photos score

# 3b. 从保留/淘汰决策学习个性化权重建议（--apply 保存，需重新评分生效）
python -m photocull.cli --root D:\photos learn-weights
python -m photocull.cli --root D:\photos learn-weights --apply
python -m photocull.cli --root D:\photos score --force

# 3c. 本地人物聚类（ArcFace ONNX + DBSCAN；--list 查看已有人物）
python -m photocull.cli --root D:\photos people --model D:\models\arcface.onnx --detector-model D:\models\face_detection_yunet_2023mar.onnx
python -m photocull.cli --root D:\photos people --list
# 人物命名 / 合并同一人的多个簇 / 删除误检（只改聚类，不动照片与决策）
python -m photocull.cli --root D:\photos people --rename 3 --name 新娘
python -m photocull.cli --root D:\photos people --merge 5 6 --into 3
python -m photocull.cli --root D:\photos people --delete 7
# 自动命名：用已命名人物的中心向量回填默认名人物（重聚类时也会自动回填）
python -m photocull.cli --root D:\photos people --auto-name
# 一键撤销最近一批自动命名（恢复旧名/默认名；手动改过的名称不动）
python -m photocull.cli --root D:\photos people --undo-auto-name
# 跨项目命名记忆（本机全局，默认开启；不联网、不上传）
python -m photocull.cli --root D:\photos people --no-global
python -m photocull.cli --root D:\photos people --use-global
python -m photocull.cli --root D:\photos people --memory-list
python -m photocull.cli --root D:\photos people --memory-forget 新娘
python -m photocull.cli --root D:\photos people --memory-clear
# 真实样例验收（manifest 含 samples=[{path, identity}]，输出 JSON 指标）
python -m photocull.cli --root D:\photos people-validate --manifest D:\validation\manifest.json

# 4. 查看分组与组内排名（* 为 AI 推荐峰值帧）
python -m photocull.cli --root D:\photos groups
python -m photocull.cli --root D:\photos group-info --id 3

# 4b. 组命名与保护（保护组在重新分组时保留）
python -m photocull.cli --root D:\photos rename --group 3 --name 迎宾
python -m photocull.cli --root D:\photos protect --group 3
python -m photocull.cli --root D:\photos protect --group 3 --off

# 4c. 按两张基准照片计算双机位偏移（--apply 写入目标来源）
python -m photocull.cli --root D:\photos offset --ref-photo D:\photos\card1\IMG_0100.JPG --target-photo D:\photos\card2\IMG_0101.JPG --apply D:\photos\card2

# 5. 决策（单张或整组）
python -m photocull.cli --root D:\photos decide --group 3 --state keep --rating 5 --label Green
python -m photocull.cli --root D:\photos decide --photo 12 --state reject --reason 焦点偏移
python -m photocull.cli --root D:\photos undo

# 6. 导出 XMP（先 dry-run 看冲突，再写入）
python -m photocull.cli --root D:\photos export --dry-run
python -m photocull.cli --root D:\photos export --yes --action merge

# 7. 选片报告（默认写入 .cullcache/reports/）
python -m photocull.cli --root D:\photos report
python -m photocull.cli --root D:\photos report --out D:\photos\report.html

# 8. 进度
python -m photocull.cli --root D:\photos next
python -m photocull.cli --root D:\photos status
```

评分维度与权重可在 GUI「评分设置」中调整，也可直接写项目库 `settings` 的
`score_dims` / `score_weights` JSON；修改后需重新评分生效。美感评分为实验性启发式
（曝光居中/对比/色彩/清晰/三分法），默认关闭，开启后仅作为提示性加分并附带理由与低置信度。
人物聚类只读取本地预览与模型，结果写入项目库；优先使用 YuNet 五点 landmarks 对齐到 ArcFace 标准 112×112，
手动命名后会把该人物的人脸中心写入 `person_templates`（项目内），并同时写入本机全局记忆
`~/.photocull/face_name_memory.sqlite`（可用 `PHOTOCULL_MEMORY_DIR` 重定向）。
重聚类或 `people --auto-name` 时按余弦相似度自动回填姓名：项目内阈值 0.55；跨项目阈值默认 0.62，已验收的 R50 + YuNet 配置按用户决定启用 0.55（仅匹配精确模型指纹），
项目内模板优先。跨项目复用只覆盖本机，可用 `people --no-global` 或人物管理对话框的
“跨项目复用命名（仅本机）”关闭；`--memory-list / --memory-forget / --memory-clear` 可查看与清理全局记忆。
命名模板与全局记忆都按**模型指纹**分桶：指纹含 ArcFace/YuNet SHA-256、对齐版本、归一化与 TTA 配置，
每次成功聚类写入项目库 `settings.people_model_fingerprint`，只有同一指纹的模板参与自动命名。
升级前没有指纹的旧模板保留为空桶，不参与自动命名（`person_templates` 与全局记忆表都会自动迁移）；
切换 backbone 或预处理后不会复用不兼容的旧向量，`--memory-list` 会标注每条记忆所属模型。

自动命名会记入 `person_name_history`（批次留痕）。`people --undo-auto-name` 或人物管理对话框的
“撤销自动命名”只回退最近一批：被自动命名的人物恢复旧名，聚类新建的人物恢复为默认“人物 N”，
并清理对应项目内模板；已手动改过的名称保持不动，本机全局记忆不删除（可能来自其他项目）。
缺少 YuNet 时才使用明确标注的 Haar 未对齐兼容降级。`--epsilon` 调整 DBSCAN 余弦距离阈值，
`--min-samples` 调整成簇最小人脸数，噪声不强行归类。ArcFace 模型缺失时返回 `unavailable`，不阻塞选片。
`people-validate` 检查真实样例检出率、五点对齐率、同人最低/跨人最高余弦相似度、分离间隔与聚类一致性；
默认通过线为同人最低 ≥0.4、跨人最高 ≤0.35、间隔 ≥0.1，结果保存为 `.cullcache/reports/people-validation.json`，并记录模型 SHA-256。
`people-validate-names` 用每个身份前 2 张建立中心向量、其余照片做留出测试，分别统计正确、未命名与错配；默认要求准确率 ≥80% 且零错配。
本机真实模型冒烟验收（YuNet + ArcFace MobileFaceNet `w600k_mbf`）：6/6 检出并对齐，三个身份各自成簇（0/1/2），
同人最低 0.894366、均值 0.928911，跨人最高 -0.018827、均值 -0.035209，分离间隔 0.913193，聚类一致。
该集合的同人图仍来自同源裁剪/缩放/亮度变化，只证明链路与阈值可用，不代表独立人像准确率。

2026-12-10 已执行 LFW 独立验收（10 身份 × 4 张不同真实照片）：
- ArcFace ResNet50 `w600k_r50`：40/40 检出并对齐，同人最低 0.445775、跨人最高 0.193187、间隔 0.252588，均达门槛；但 2 张同人照片被 DBSCAN 标为噪声，故向量/聚类总验收**未通过**（无跨身份混簇）。命名留出 20 张中 17 正确、3 未命名、0 错配，准确率 85%，**通过**。
- MobileFaceNet `w600k_mbf`：同人最低 0.236515、间隔 0.029128，聚类不一致，向量/聚类**未通过**；命名留出 11 正确、9 未命名、0 错配，准确率 55%，**未通过**。

本轮未降低门槛，也未切换默认模型；完整命令、报告路径与失败分诊见 [docs/face_validation_plan.md](docs/face_validation_plan.md)。

MobileFaceNet 后续对照实验覆盖 `1/128`、`1/127.5` 与水平翻转 TTA：归一化变化无实质收益，TTA 将向量间隔降至约 0.003，四组命名准确率均未提升，因此未推广到正常聚类。验收后端现在以模型/检测器 SHA-256、对齐、归一化和 TTA 配置生成模型指纹，防止照片人脸缓存跨配置复用；`people-validate-names --unknown-identities N` 可将部分身份完全留出，单独报告陌生人误接受，并逐张记录次优身份与 `top1-top2` 差值。命名模板与全局记忆已按模型指纹隔离（旧无指纹记录不参与自动命名）。

2026-12-11 用两批全新 LFW 身份验证候选阈值（12+16 个已知身份共 56 个测试样本，4+8 个完全未知身份共 48 张陌生人照片）。池化结果：R50 在 0.62 下 85.7%、0 错配、0 误接受，在 0.55 下 94.6%；MobileFaceNet 分别为 60.7% 与 80.4%，同样 0 错配、0 误接受。但 MobileFaceNet 三批新鲜集的同人最低相似度均低于 0.40，R50 也有一批仅 0.312 且聚类始终不一致，所以本轮仍保持全局 0.62，只把 0.55 记为 R50 的待启用候选值；完整扫描见 [docs/face_validation_plan.md](docs/face_validation_plan.md)。

难负样本扩容已改用发布者原站，成功取得 ORL 与 Georgia Tech：固定 90 身份 × 4 张共 360 张，两个模型均全部检出。R50 在 0.62/0.55 下已知测试均 130/130 正确、陌生人 0/100 误接受；MobileFaceNet 分别为 126/130、130/130，均零错配、零陌生人误接受。逐身份排除压力测试也零误接受，但亲属/双胞胎标签仍缺，默认阈值保持 0.62。离线数据可用 `python tools/prepare_face_validation.py <身份目录根路径> --output <manifest.json>` 生成清单，再交给现有验收 CLI；来源、限制与复现命令见 [face_validation_plan.md](docs/face_validation_plan.md) 第 13.3、13.4 节。

当前启用状态（覆盖上面的历史候选结论）：用户已决定为已验收 R50 + YuNet 的精确指纹启用跨项目阈值 0.55。其他模型与配置仍为 0.62；亲属/双胞胎验证缺口继续保留，独立验收 CLI 需显式指定 `--threshold 0.55` 复现新阈值。此次仅更新后续运行的命名规则，没有直接对现有照片重新聚类或改名。

项目库：`<root>/.cullcache/db.sqlite`，缓存：`thumbs/ previews/ full/ logs/`。

对比页现在提供“未分组照片”入口：仅属于场景、尚未进入连拍等子组的照片也可选片，无需人为建组。侧栏可选择“仅未决策”与“AI 得分／拍摄顺序”；整组操作仍作用于当前人物范围内的整组照片，不受未决策显示过滤限制。重复与对焦信息徽标已接通评分返回字段。

对比侧栏的“固定参考帧”可将当前照片固定到第一个面板；点击其他缩略图只替换候选面板。固定状态在改变宫格、排序和当前组重新加载时保留，“仅未决策”也会保留参考照片；差异闪烁优先对比固定参考。再次点击解除固定，切换分组或人物筛选后参考不在范围内时清除固定；当前组参考会随会话保存。

侧栏提供“在当前帧前拆分”和“与其他分组合并”：拆分按原始帧顺序处理整个分组，当前帧成为 B 组首帧；合并需选择另一分组并确认。两种操作都保留照片和决策，生成受保护的手动组，避免重新分组覆盖；未分组照片池不提供这些操作。分组修改记入 `manual_group_ops`，使用独立的“撤销分组”／“重做分组”按钮及 `Ctrl+Alt+Z`／`Ctrl+Alt+Shift+Z` 快捷键，不影响决策撤销栈。旧记录缺少快照无法撤销；分组被重命名、调整保护、重新分组或关联照片被删除后，若当前状态与快照不符则拒绝操作，避免覆盖后续修改。

决策支持撤销与重做，GUI 快捷键为 `Ctrl+Z` / `Ctrl+Shift+Z`，CLI 使用 `undo` / `redo`。撤销后产生新决策会清除重做分支；新记录保存完整决策理由，旧日志无法恢复当时未记录的理由。

导入工作台可分别关闭 HDR、全景、景深合成识别；状态保存到项目 `settings.group_rules`，同时写入导入预设与草稿。预检、导入后自动分组和后续 `group` 重分组共用相同配置，关闭某类识别后原照片仍按普通连拍规则处理。CLI 预检可用 `--group-rules '{"hdr":false,"pano":true,"focus_stack":false}'` 临时覆盖；CLI 导入可传相同参数并随 `--group` 保存，后续 `group` 默认沿用项目设置，`group --reset-group-rules` 恢复全部开启。

AF 元数据读取会在 Pillow 已取得拍摄时间时仍补调 ExifTool，读取 `AFPointSelected` / `AFPointsInFocus` 及可能提供的坐标字段；界面显示对焦点标签，有可解析的像素或归一化矩形坐标时在图像上绘框。对焦框叠加默认开启，可用工具栏“对焦框”按钮临时关闭；多框会标序号，框线在缩放时保持固定粗细，鼠标悬停可查看每个框的归一化坐标。已运行人物聚类时，还会用对焦点中心与人脸框比对，徽标提示“对焦点命中人脸／偏离人脸／画面未检测到人脸”；YuNet 保存五点 landmarks 时进一步提示对焦框是否覆盖双眼关键点。此几何提示仅供参考，不代表眼睛清晰或相机实际合焦，也不改变 AI 分数与决策；Haar 降级或 landmarks 缺失时不做眼部判断。人脸框与眼部点存的是预览像素坐标，读取预览尺寸后归一化再与 AF 坐标比较。标签无坐标时明确提示“对焦点坐标不可用”，不会将中心点等文字猜成图像位置，相机写 `Unknown` / `Not set` 时按无标签处理。ExifTool 可从 [ExifTool 官网](https://exiftool.org/) 安装；MakerNotes 与坐标标签依相机厂商/机型而异，支持情况需用该机型原片实测。目前 AF 信息只作显示提示，不判断是否命中眼睛，也不参与 AI 分数。

自动分组还会基于可读取的 JPEG/RAW 配对预览，使用 32×32 灰度图的分位数亮度归一化与直方图差异尝试识别明显分隔帧。只有连续帧之间出现显著内容变化、且变化前后均稳定时才切分场景；纯色/低纹理、缺失或无法解码的图像不作为分隔依据。该启发式仍需人工抽查，不会修改照片或决策。

## 测试

```powershell
cd d:\yanjing\photocull
python -m unittest discover -s tests -v
```

覆盖：分组边界（连拍/延时/HDR/全景/场景/未分组）、XMP 合并与备份/往返、RAW+JPEG 配对、备份卡去重、端到端决策导出、撤销、运动模糊/构图理由与维度/权重开关、代理图尺寸、复制落盘模板与重命名、互相关偏移建议与 CLI 确认应用、基准照片偏移、预检分组类型/数量预估、组保护与重命名在重分组后保留、日志脱敏、实验性美感评分开关与公式、决策驱动权重建议（纯函数与 CLI/GUI）、权重预设、导入分列视图与命名规则预设保存/加载/删除、选片报告决策/闪光/人物统计与 CLI 默认路径、人物 DBSCAN/增量扫描/五点几何映射/多人主脸选择/验收指标/命名留出与陌生人拒识及 CLI/模型指纹/翻转 TTA/重命名/合并/删除/自动命名/跨项目命名记忆/命名模板按指纹隔离与旧库迁移/CLI/只看人物筛选、核心界面中英文切换与持久化；GUI 冒烟测试（离屏 `QT_QPA_PLATFORM=offscreen`，验证页面/分组/同步缩放/1:1/差异闪烁/焦点热区点选与框选/会话与导入草稿恢复/内存淘汰/可访问性/决策刷新/偏移建议确认/组保护与重命名/评分设置与权重学习/分列视图/命名预设），未安装 PySide6 时自动跳过。

## 已实现（P0）

| 能力 | 说明 |
|---|---|
| 导入 | 多来源扫描、RAW+JPEG 配对、原地索引、增量跳过、来源表与会话表 |
| 双卡 | 备份/分工/溢出/双机位/未知启发式判断，可 `--merge` 手动覆盖；时间偏移字段已入库 |
| 预检 | 文件/单元/配对/重复/时间不可靠/镜头缺失/闪光缺失/不可读 |
| 分组 | 自适应 `T_burst=clamp(base*1.8,0.8,3)`、预设、场景 15min、延时/ HDR / 全景 / 景深(需焦点距离)、未分组池、机位隔离 |
| 手动 | 合并/拆分（数据层 `merge_groups/split_group`）、组重命名、组保护（重分组保留）、手动组优先 |
| 检测 | Laplacian 清晰度 z-score、dHash 查重、直方图曝光、对焦回退、可插拔闭眼检测、运动模糊/构图提示、实验性美感启发式、决策驱动权重建议 |
| 决策 | pending/keep/reject/maybe + 星级 + 色标，用户覆盖记录、撤销栈 |
| XMP | Rating/Label/cull:State、合并保留其他字段、`.xmp.bak` 备份、冲突预检、四种冲突策略 |
| GUI | PySide6 导入工作台（三栏/双卡状态/筛选/预检）+ 连拍对比（2—4 宫格/同步/决策/撤销） |
| 性能 | 内嵌/缩略预览缓存、扫描/导入/预览/评分后台线程、按需 1:1 |

## 已知限制（与设计文档一致）

- 无 exiftool 时无法解析 MakerNotes 对焦点，按清晰度回退并标注。
- 未安装 MediaPipe 时闭眼返回 `unavailable`，不伪造结论。
- 未配置本地 ArcFace ONNX 时人物聚类返回 `unavailable`；未配置 YuNet 时仅使用明确标注的 Haar 兼容降级。五点对齐与聚类结果仍需人工核对，不自动淘汰照片。
- 景深合成需要 FocusDistance 元数据，缺失时不判定（避免误伤普通连拍）。
- 运动模糊为方向梯度启发式、构图为三分法/地平线提示，只给可解释建议，不打美感分。

## 目录

```
photocull/
├── schema.sql            # SQLite 建表
├── docs/design.md        # 产品/架构/算法/XMP/里程碑设计
├── photocull/
│   ├── config.py         # 阈值与默认参数
│   ├── db.py             # 连接/建表
│   ├── exif.py           # EXIF + 时间/镜头/闪光降级
│   ├── preview.py        # 缩略图缓存 + RAW 内嵌预览
│   ├── importer.py       # 扫描/配对/双卡/去重/预检
│   ├── grouping.py       # 场景/连拍/延时/组照/手动
│   ├── scoring.py        # 检测评分与理由
│   ├── people.py         # 本地 ArcFace + DBSCAN 人物聚类
│   ├── i18n.py           # 核心 GUI 中英文文案
│   ├── xmp.py            # sidecar 读写/冲突/备份
│   ├── actions.py        # 决策/撤销（CLI 与 GUI 共用）
│   ├── cli.py            # 命令行闭环
│   └── gui/              # PySide6：主窗口/导入工作台/连拍对比/后台线程/主题
└── tests/                # 单元、端到端与离屏 GUI 测试
```
