"""核心 GUI 中英文文案；不包含用户数据、动态报告与日志的机翻。"""

from __future__ import annotations

import re

DEFAULT_LANGUAGE = "zh_CN"
_CURRENT_LANGUAGE = DEFAULT_LANGUAGE

TRANSLATIONS = {
    "导入工作台": "Import",
    "连拍对比": "Compare",
    "项目库": "Project DB",
    "分组": "Group",
    "在当前帧前拆分": "Split before current frame",
    "与其他分组合并": "Merge with another group",
    "拆分分组": "Split group",
    "合并分组": "Merge groups",
    "选择要合并的分组": "Choose a group to merge",
    "没有其他可合并分组。": "No other groups are available to merge.",
    "首帧前无法拆分，请选择后续照片。": "Select a later photo; splitting before the first frame is not possible.",
    "按原始拍摄顺序在当前帧前拆分整个分组？两部分会自动保护，照片与决策不变。":
        "Split the entire group before this frame in its original order? Both parts will be protected; photos and decisions stay unchanged.",
    "合并两个完整分组？新组会自动保护，照片与决策不变。":
        "Merge both complete groups? The new group will be protected; photos and decisions stay unchanged.",
    "未分组照片": "Ungrouped photos",
    "打开未分组照片": "Open ungrouped photos",
    "场景时间轴": "Scene timeline",
    "重命名场景": "Rename scene",
    "场景名称（留空恢复默认）：": "Scene name (leave blank to restore default):",
    "单击跳转，双击重命名场景": "Click to navigate; double-click to rename the scene",
    "已保护": "Protected",
    "用户已确认": "User-confirmed",
    "确认组照": "Confirm composite",
    "已确认组照": "Composite confirmed",
    "仅组照候选可用；确认后整组保护，重分组不会覆盖":
        "Composite candidates only; confirming protects the whole group from regrouping",
    "确认该组照判断？组成员将整组保护，重分组不会覆盖；照片与决策不变。":
        "Confirm this composite detection? The whole group will be protected and kept through "
        "regrouping; photos and decisions stay unchanged.",
    "该分组不是组照候选，无法标记为已确认。":
        "This group is not a composite candidate and cannot be marked as confirmed.",
    "暂无场景或分组": "No scenes or groups",
    "置信度：{confidence}": "Confidence: {confidence}",
    "长空白已压缩：{start} → {end}（{seconds} 秒）":
        "Long gap compressed: {start} → {end} ({seconds} seconds)",
    "{frames} 帧 · 待处理 {pending}": "{frames} frames · {pending} pending",
    "固定参考帧": "Pin reference frame",
    "参考帧": "Reference frame",
    "全部照片": "All photos",
    "仅未决策": "Pending only",
    "问题筛选": "Issue filter",
    "全部问题": "All issues",
    "AI 推荐": "AI pick",
    "重复": "Duplicate shots",
    "对焦异常": "Focus issues",
    "曝光异常": "Exposure issues",
    "仅过滤显示，不改变保留/淘汰决策；无对焦或人脸数据时不视为异常":
        "Filters the display only; decisions are untouched. "
        "Missing AF or face data is not treated as an issue.",
    "没有符合问题筛选的照片。": "No photos match the issue filter.",
    "AI 得分": "AI score",
    "拍摄顺序": "Capture order",
    "重做 Ctrl+Shift+Z": "Redo Ctrl+Shift+Z",
    "重做": "Redo",
    "撤销分组 Ctrl+Alt+Z": "Undo group Ctrl+Alt+Z",
    "重做分组 Ctrl+Alt+Shift+Z": "Redo group Ctrl+Alt+Shift+Z",
    "撤销分组": "Undo group",
    "重做分组": "Redo group",
    "没有可撤销的手动分组操作": "No manual group operation to undo",
    "没有可重做的手动分组操作": "No manual group operation to redo",
    "没有可重做的决策。": "No decisions to redo.",
    "上一组": "Previous",
    "下一组": "Next",
    "下一未完成组": "Next unfinished",
    "组内决策进度": "Group decision progress",
    "已决策 {decided}/{total}": "Decided {decided}/{total}",
    "进度按完整分组计算，与当前筛选项无关":
        "Progress uses the complete group and ignores the current filters",
    "无分组": "No group",
    "重命名": "Rename",
    "保护本组": "Protect group",
    "宫格": "Layout",
    "人物": "Person",
    "全部人物": "All people",
    "机位": "Viewpoint",
    "机位筛选": "Viewpoint filter",
    "全部机位": "All viewpoints",
    "未知机位": "Unknown viewpoint",
    "多机位": "Multiple cameras",
    "按序列号优先，否则型号筛选；无序列号的同型号机身无法区分":
        "Filter by serial, falling back to model; same-model bodies without serials cannot be distinguished",
    "人物聚类": "Cluster people",
    "聚类中…": "Clustering…",
    "运行 AI 评分": "Run AI scoring",
    "评分中…": "Scoring…",
    "撤销 Ctrl+Z": "Undo Ctrl+Z",
    "评分设置": "Scoring settings",
    "焦点热区": "Focus hotspot",
    "同步缩放 Z": "Sync zoom Z",
    "比较集 C": "Compare set C",
    "暗房 F": "Darkroom F",
    "退出暗房 Esc": "Exit darkroom Esc",
    "导出选片报告": "Export report",
    "导出 XMP": "Export XMP",
    "XMP 预检失败": "XMP precheck failed",
    "XMP 预检": "XMP precheck",
    "没有已决策照片可导出。": "No decided photos are available to export.",
    "XMP 预检结果": "XMP precheck results",
    "JPEG 独立 sidecar 不被 Lightroom 读取；RAW sidecar 仅应用星级与色标，拒绝旗标需用 Lightroom 决策交接。":
        "Lightroom ignores standalone sidecars for JPEG, and applies only rating and label from RAW sidecars; "
        "use the Lightroom decision handoff for reject flags.",
    "已决策照片：{count}": "Decided photos: {count}",
    "已有 sidecar：{count}": "Existing sidecars: {count}",
    "字段冲突：{count}": "Field conflicts: {count}",
    "无写入权限：{count}": "Not writable: {count}",
    "XMP 冲突策略": "XMP conflict policy",
    "选择 sidecar 写入策略：": "Choose a sidecar write strategy:",
    "合并（保留其他元数据）": "Merge (preserve other metadata)",
    "跳过已有 sidecar": "Skip existing sidecars",
    "覆盖（自动备份）": "Overwrite (create backup)",
    "另存为 .new.xmp": "Save as .new.xmp",
    "XMP 导出失败": "XMP export failed",
    "写入 {written}，跳过 {skipped}，备份 {backups}，错误 {errors}":
        "Written {written}, skipped {skipped}, backups {backups}, errors {errors}",
    "XMP 导出结果": "XMP export results",
    "导出 Lightroom 决策": "Export Lightroom decisions",
    "Lightroom 决策导出": "Lightroom decision export",
    "Lightroom 决策导出失败": "Lightroom decision export failed",
    "插件已生成：{path}\n\n{instructions}": "Plugin generated: {path}\n\n{instructions}",
    "先在 Lightroom 导入照片，再在增效工具管理器添加插件，"
    "通过“图库→增效工具额外信息→应用 PhotoCull 决策”执行。"
    "仅更新目录；自动写入 XMP 若已启用由 Lightroom 自身控制。":
        "Import photos into Lightroom first, then add the plugin in Plug-in Manager. "
        "Run it via Library > Plug-in Extras > Apply PhotoCull Decisions. "
        "Only the catalog is updated; Lightroom controls automatic XMP writing if enabled.",
    "先在 Lightroom 导入照片；JPEG 的独立 XMP sidecar 不会被 Lightroom 读取，"
    "且 Rating=-1 不等于 Lightroom 拒绝旗标。建议使用 Lightroom 决策交接。":
        "Import photos into Lightroom first. Lightroom does not read standalone JPEG XMP sidecars, "
        "and Rating=-1 is not Lightroom's reject flag. Use the Lightroom decision handoff instead.",
    "组内缩略图": "Group thumbnails",
    "AI 理由与置信度": "AI reasons & confidence",
    "保留 P": "Keep P",
    "淘汰 X": "Reject X",
    "待定 M": "Maybe M",
    "星级": "Rating",
    "无色标": "No color label",
    "整组保留": "Keep group",
    "整组淘汰": "Reject group",
    "添加来源": "Add sources",
    "调整关系": "Edit relation",
    "时间偏移": "Time offset",
    "对齐建议": "Suggest alignment",
    "清空": "Clear",
    "来源": "Source",
    "机身": "Camera",
    "机位": "Camera label",
    "设置机位": "Set camera label",
    "清除机位": "Clear camera label",
    "机位名称：": "Camera label:",
    "来源包含多个机身，请先拆分来源。": "This source contains multiple camera bodies; split it first.",
    "序列号": "Serial",
    "文件": "Files",
    "时间范围": "Time range",
    "关系": "Relation",
    "分类视图": "Classification",
    "主维度": "Primary dimension",
    "日期": "Date",
    "设备": "Device",
    "镜头": "Lens",
    "闪光": "Flash",
    "分类汇总": "Summary",
    "分列视图": "Columns",
    "交错视图（按时间）": "Interleaved by time",
    "全部": "All",
    "重置筛选": "Reset filters",
    "全部照片（按时间交错）": "All photos (interleaved by time)",
    "清除分类筛选，按有效拍摄时间显示全部照片":
        "Clear classification filters and show all photos by effective capture time",
    "预览与统计": "Preview & statistics",
    "导入规则": "Import rules",
    "HDR 分组": "HDR grouping",
    "全景分组": "Panorama grouping",
    "景深分组": "Focus-stack grouping",
    "相机对焦点：{point}": "Camera focus point: {point}",
    "相机对焦点：{point} · 对焦框 {count}":
        "Camera focus point: {point} · AF boxes: {count}",
    "对焦框": "AF boxes",
    "人脸框": "Face boxes",
    "叠加人物聚类检测到的人脸框；闭眼时显示红框":
        "Overlay face boxes from people clustering; closed eyes are drawn in red",
    "对焦框 {count}": "AF boxes: {count}",
    "对焦信息缺失": "AF info missing",
    "对焦点命中人脸": "AF point on face",
    "对焦点偏离人脸": "AF point off face",
    "对焦框覆盖眼部": "AF box covers eye landmarks",
    "对焦框未覆盖检测到的眼部": "AF box misses detected eye landmarks",
    "对焦框覆盖检测到的眼部关键点": "AF box covers detected eye landmarks",
    "对焦框未覆盖检测到的眼部关键点": "AF box misses eye landmarks", 
    "检测到眼部关键点，但对焦框未覆盖": "Eye landmarks detected but outside AF boxes",
    "画面未检测到人脸": "No face detected in frame",
    "对焦点中心落在人脸框内": "AF point center is inside a face box",
    "对焦点中心不在任何人脸框内": "AF point center is outside every face box",
    "人物聚类未在此照片检测到人脸": "People clustering found no face in this photo",
    "缺少人脸聚类结果，无法比对对焦点与人脸":
        "Missing face clustering result; cannot compare the AF point with faces",
    "对焦点坐标不可用": "AF point coordinates unavailable",
    "相机标签：{point}，未提供对焦框坐标":
        "Camera label: {point}; AF box coordinates not provided",
    "坐标为该照片的归一化位置（0–1）": "Coordinates are normalized to this photo (0–1)",
    "在画面上叠加相机对焦点框；无坐标时只显示标签，不猜测位置":
        "Overlay camera AF boxes; without coordinates only the label is shown, no guessing",
    "关闭后相关照片仍按普通连拍规则处理":
        "When disabled, matching photos are still grouped as ordinary bursts.",
    "分组识别规则已保存；预检与下次分组会立即采用。":
        "Grouping rules saved; precheck and future grouping will use them.",
    "规则预设": "Rule preset",
    "保存规则": "Save rules",
    "删除规则": "Delete rules",
    "来源关系": "Source relation",
    "目标路径模板": "Destination template",
    "命名": "Naming",
    "复制到": "Copy to",
    "启用": "Enabled",
    "浏览…": "Browse…",
    "RAW+JPEG 配对": "Pair RAW+JPEG",
    "跨卡去重": "Cross-card dedupe",
    "导入后自动分组": "Group after import",
    "预检": "Precheck",
    "开始导入": "Start import",
    "权重预设": "Weight preset",
    "默认": "Default",
    "人像": "Portrait",
    "活动": "Event",
    "风光": "Landscape",
    "延时": "Timelapse",
    "应用预设": "Apply preset",
    "维度": "Dimension",
    "开关": "On/off",
    "权重": "Weight",
    "清晰度": "Clarity",
    "闭眼": "Closed eyes",
    "查重": "Duplicates",
    "曝光": "Exposure",
    "运动模糊": "Motion blur",
    "构图提示": "Composition hints",
    "美感（实验）": "Aesthetic (experimental)",
    "清晰度 z-score 权重": "Clarity z-score weight",
    "睁眼权重": "Open-eye weight",
    "重复扣分": "Duplicate penalty",
    "曝光异常扣分": "Bad exposure penalty",
    "运动模糊扣分": "Motion blur penalty",
    "三分法加分": "Rule-of-thirds bonus",
    "美感加分（实验）": "Aesthetic bonus (experimental)",
    "从决策学习权重": "Learn from decisions",
    "恢复默认": "Restore defaults",
    "取消": "Cancel",
    "仅保存": "Save only",
    "保存并重新评分": "Save & rescore",
    "管理人物": "Manage people",
    "人物管理": "People",
    "可重命名、合并同一人的多个簇，或删除误检；不修改照片与决策。":
        "Rename people, merge clusters of the same person, or remove false detections. "
        "Photos and decisions are untouched.",
    "重命名人物": "Rename person",
    "新名称": "New name",
    "重命名失败": "Rename failed",
    "名称为空或人物不存在。": "The name is empty or the person no longer exists.",
    "合并所选": "Merge selected",
    "合并人物": "Merge people",
    "合并到哪个人物？": "Merge into which person?",
    "合并完成": "Merge complete",
    "合并失败": "Merge failed",
    "已合并 {merged} 位人物，移动 {moved} 个人脸。":
        "Merged {merged} people and moved {moved} faces.",
    "删除人物": "Delete person",
    "删除所选 {count} 位人物及其人脸记录？照片与决策不受影响。":
        "Delete the selected {count} people and their face records? "
        "Photos and decisions are unaffected.",
    "已删除": "Deleted",
    "已删除 {count} 位人物、{faces} 个人脸记录。":
        "Deleted {count} people and {faces} face records.",
    "关闭": "Close",
    "自动命名": "Auto-name",
    "撤销自动命名": "Undo auto-name",
    "已撤销 {count} 位人物的自动命名。": "Reverted auto names for {count} people.",
    "跨项目复用命名（仅本机）": "Reuse names across projects (local only)",
    "命名会写入本机全局记忆，其他项目聚类时可自动回填同一人的姓名。":
        "Names are stored in local memory so other projects can fill in the same person automatically.",
    "自动命名完成": "Auto-naming complete",
    "已按命名记忆回填 {count} 位人物。":
        "Filled in {count} names from naming memory.",
    "{name}（{photos} 张照片，{faces} 个人脸）": "{name} ({photos} photos, {faces} faces)",
    "命名记忆…": "Name memory…",
    "命名记忆（仅本机）": "Name memory (local only)",
    "本机记忆用于跨项目自动回填姓名；不同模型的人脸向量互相隔离，这里的删除只影响本机，不修改照片。":
        "Local memory fills in names across projects; vectors from different models stay "
        "isolated. Deleting here only affects this machine.",
    "本机暂无跨项目命名记忆。": "No cross-project name memory on this machine yet.",
    "{name}（{samples} 个人脸样本）": "{name} ({samples} face samples)",
    "{name}（{samples} 个人脸样本）· 模型 {fingerprint}":
        "{name} ({samples} face samples) · model {fingerprint}",
    "{name}（{samples} 个人脸样本）· 旧模板（未记录模型）":
        "{name} ({samples} face samples) · legacy (model not recorded)",
    "存储位置：{path}": "Location: {path}",
    "重命名姓名": "Rename name",
    "新姓名": "New display name",
    "重命名失败": "Rename failed",
    "姓名不能为空、不能是默认“人物 N”，且不能与已有姓名重复。":
        "Name cannot be empty, a default 'Person N', or already in use.",
    "遗忘所选": "Forget selected",
    "已遗忘": "Forgotten",
    "已遗忘 {count} 位人物的姓名。": "Forgot {count} names.",
    "清空全部": "Clear all",
    "清空命名记忆": "Clear name memory",
    "确定清空本机全部命名记忆？项目内命名不受影响。":
        "Clear all local name memory? Project names are unaffected.",
    "已清空": "Cleared",
    "已清空本机命名记忆（{count} 位人物）。": "Cleared local name memory ({count} people).",
    "没有可匹配的默认名人物": "No default-named person matches naming memory",
    "尚无已命名人物，先手动命名一次": "No named people yet — name someone first",
    "没有可撤销的自动命名": "No auto-naming to undo",
    "最近一批自动命名已被手动修改，无需回退": "The latest auto-naming was edited manually; nothing to undo",
    "目标人物不存在": "Target person does not exist",
    "未选择可合并的来源人物": "No source people selected to merge",
    "已合并": "Merged",
    "人物不存在": "Person does not exist",
    "OpenCV 人脸检测模型不可用": "OpenCV face detector unavailable",
    "未配置 ArcFace ONNX 模型；请用 people --model 指定本地模型，或放到 .cullcache/models/arcface.onnx":
        "No ArcFace ONNX model configured; pass --model or place it at .cullcache/models/arcface.onnx",
    "本地 ArcFace + DBSCAN 完成；噪声人脸未强行归类，请人工核对人物筛选":
        "Local ArcFace + DBSCAN finished; noise faces were left unassigned — review person filters",
    "人物聚类不可用": "People clustering unavailable",
    "人物聚类完成": "People clustering complete",
    "人物聚类失败": "People clustering failed",
    "AI 评分完成": "AI scoring complete",
    "AI 评分失败": "AI scoring failed",
    "扫描 {scanned} 张，人脸 {faces} 个，人物 {people} 位，未归类噪声 {noise} 个。":
        "Scanned {scanned}; faces {faces}; people {people}; unassigned noise {noise}.",
    "其中 {count} 位按命名记忆自动回填姓名。": "Auto-filled {count} names from naming memory.",
    "可在上方“人物”下拉只看某位人物；不会自动改变决策。":
        "Use the Person filter above to view one person; decisions are not changed.",
    "照片 {photos}，成功 {scored}，预览失败 {preview_failed}，重复提示 {duplicates}，闭眼 {closed_eyes}":
        "Photos {photos}; scored {scored}; preview failed {preview_failed}; "
        "duplicates {duplicates}; closed eyes {closed_eyes}",
    "选择来源文件夹（可重复添加）": "Choose source folder (add more than once)",
    "该来源已添加。": "This source is already added.",
    "扫描中…": "Scanning…",
    "扫描完成：{sources} 个来源，{files} 个文件，{units} 个拍摄单元。":
        "Scan complete: {sources} sources, {files} files, {units} shoot units.",
    "扫描失败": "Scan failed",
    "尚未选择来源。点击“添加来源”开始扫描。":
        "No sources yet — add a source folder to start scanning.",
    "来源：{summary}": "Source: {summary}",
    "检测到 {count} 个来源：{parts} → 关系：{relation}（{reason}）":
        "Detected {count} sources: {parts} → relation: {relation} ({reason})",
    "未知": "Unknown",
    "缺失": "Missing",
    "未知机型": "Unknown camera",
    "单来源": "Single source",
    "{name}（{model}，序列号 {serial}，{files} 文件）":
        "{name} ({model}, serial {serial}, {files} files)",
    "调整来源关系": "Edit source relation",
    "合并策略：": "Merge strategy:",
    "手动指定": "Set manually",
    "{name} 偏移秒数（仅用于排序/合并视图，不写 EXIF）：":
        "Offset seconds for {name} (sorting/merge view only, EXIF untouched):",
    "{name} 时间偏移 {value}s（仅排序，不改原图时间）":
        "{name} time offset {value}s (sorting only, originals untouched)",
    "请至少添加两个带拍摄时间的来源。": "Add at least two sources with capture time.",
    "相关峰不够明确，请改用“时间偏移”手动设置。":
        "The correlation peak is unclear; set the offset manually instead.",
    "确认时间对齐": "Confirm time alignment",
    "以 {reference} 为基准。\n{reason}\n\n应用该偏移？":
        "Reference: {reference}.\n{reason}\n\nApply this offset?",
    "已应用建议：{name} 偏移 {value}s（仅排序，不改原图时间）":
        "Applied: {name} offset {value}s (sorting only, originals untouched)",
    "导入前在此查看分组统计。": "Grouping statistics appear here before import.",
    "共 0 张": "0 photos",
    "已清空来源。": "Sources cleared.",
    "共 {count} 张（交错显示）": "{count} photos (interleaved)",
    "排序": "Sort",
    "大小": "File size",
    "升序": "Ascending",
    "降序": "Descending",
    "排序影响照片顺序与分类顺序，同分类内仍按时间排列":
        "Sorting changes photo and category order; photos inside a category stay ordered by time",
    "分类": "Type",
    "数量": "Count",
    "总大小": "Total size",
    "{count} 张": "{count} photos",
    "共 {count} 张，按「{dim}」分为 {groups} 组":
        "{count} photos in {groups} groups by “{dim}”",
    "当前筛选无匹配照片。": "No photos match the current filters.",
    "{key}（{count}）": "{key} ({count})",
    "无数据": "No data",
    "共 {total} 张，按「{dim}」分列显示 {shown}/{keys} 类{more}；每列最多 {rows} 张预览":
        "{total} photos, {shown}/{keys} categories in columns by “{dim}”{more}; "
        "up to {rows} previews per column",
    "（最多显示 6 列，其余类未展开）": " (max 6 columns; other categories collapsed)",
    "<b>{label}</b><br>{count} 张 · {size}<br>{start} → {end}<br>"
    "设备：{devices}<br>镜头：{lenses}<br>闪光：{flash_yes}/{total} 张有闪光":
        "<b>{label}</b><br>{count} photos · {size}<br>{start} → {end}<br>"
        "Camera: {devices}<br>Lens: {lenses}<br>Flash: {flash_yes}/{total} photos used flash",
    "有闪光": "Flash fired",
    "无闪光": "No flash",
    "闪光未知": "Flash unknown",
    "（外接：{type}）": " (external: {type})",
    "外接闪光灯": "External flash",
    "（已确认非外接）": " (confirmed not external)",
    "<b>{label}</b><br>{count} 张 · {size}<br>{start} → {end}<br>"
    "设备：{devices}<br>镜头：{lenses}<br>闪光：{flash_yes}/{total} 张有闪光；外接 {external}，未知 {unknown}":
        "<b>{label}</b><br>{count} photos · {size}<br>{start} → {end}<br>"
        "Camera: {devices}<br>Lens: {lenses}<br>Flash: {flash_yes}/{total} fired; "
        "external {external}, unknown {unknown}",
    "未知镜头": "Unknown lens",
    "预设：{name}": "Preset: {name}",
    "保存规则预设": "Save rule preset",
    "预设名称：": "Preset name:",
    "已保存规则预设「{name}」。": "Saved rule preset “{name}”.",
    "删除规则预设": "Delete rule preset",
    "请先在“规则预设”下拉中选择一个已保存的预设。":
        "Select a saved preset in the Rule preset dropdown first.",
    "删除预设「{name}」？": "Delete preset “{name}”?",
    "已删除规则预设「{name}」。": "Deleted rule preset “{name}”.",
    "已恢复上次导入草稿，正在重新扫描…": "Restored the last import draft; rescanning…",
    "请先添加并扫描来源。": "Add and scan sources first.",
    "导入预检": "Import precheck",
    "文件 {files} 个，拍摄单元 {units} 个，RAW+JPEG 配对 {pairs} 组":
        "Files {files}; shoot units {units}; RAW+JPEG pairs {pairs}",
    "预计重复 {duplicates}，时间不可靠 {unreliable}，镜头信息缺失 {lens}，闪光信息缺失 {flash}":
        "Est. duplicates {duplicates}; unreliable time {unreliable}; "
        "missing lens {lens}; missing flash {flash}",
    "预计分组：场景 {scenes}，连拍 {bursts}，延时 {delays}，组照 {composites}（HDR/全景/景深）":
        "Est. groups: scenes {scenes}; bursts {bursts}; timelapse {delays}; "
        "composites {composites} (HDR/pano/DOF)",
    "不可读 {count}": "Unreadable {count}",
    "{name}：{model}，{files} 文件，关系 {relation}":
        "{name}: {model}, {files} files, relation {relation}",
    "复制落盘：{path}，目录模板 {template}，命名 {naming}":
        "Copy to disk: {path}; folder template {template}; naming {naming}",
    "保持原名": "Keep original name",
    "说明：原地索引，不移动/重命名原图。":
        "Note: index in place; originals are not moved or renamed.",
    "选择复制目标目录": "Choose copy destination",
    "复制落盘：来源原图不移动，冲突自动加序号":
        "Copy to disk: originals stay in place; conflicts get numbered suffixes",
    "原地索引，不移动原图；规则写入导入会话。":
        "Index in place; rules are saved to the import session.",
    "确认导入": "Confirm import",
    "开始导入？": "Start import?",
    "导入": "Import photos",
    "已启用复制落盘，请选择目标目录。": "Copy to disk is enabled; choose a destination folder.",
    "导入中（后台索引）…": "Importing (background indexing)…",
    "新增 {imported}，已存在跳过 {skipped}，重复 {duplicates}，配对 {paired}{copied}。":
        "New {imported}; skipped existing {skipped}; duplicates {duplicates}; paired {paired}{copied}.",
    "，复制 {copied}": "; copied {copied}",
    "分组：{summary}": "Groups: {summary}",
    "未分组": "Ungrouped",
    "导入完成：{text}": "Import complete: {text}",
    "导入完成": "Import complete",
    "导入失败": "Import failed",
    "导入中…": "Importing…",
    "连拍": "Burst",
    "场景": "Scene",
    "组照": "Composite",
    "关闭维度后不写对应理由、不计分；权重保存后需重新评分才生效。美感为实验性启发式，默认关闭。":
        "Disabled dimensions add no reasons or scores; saved weights apply after re-scoring. "
        "Aesthetic is an experimental heuristic and is off by default.",
    "只填入权重，保存后重新评分才生效": "Only fills in weights; re-score after saving",
    "从决策学习权重": "Learn weights from decisions",
    "根据项目内保留/淘汰记录，建议一组个性化权重":
        "Suggest personalized weights from this project's keep/reject decisions",
    "睁眼权重": "Open-eye weight",
    "重复扣分": "Duplicate penalty",
    "三分法加分": "Rule-of-thirds bonus",
    "学习权重": "Learn weights",
    "缺少项目信息，无法分析决策。": "No project context; cannot analyze decisions.",
    "样本：保留 {keep} / 淘汰 {reject}，置信度 {confidence}":
        "Samples: {keep} kept / {reject} rejected; confidence {confidence}",
    "{dim}：{old} → {new}": "{dim}: {old} → {new}",
    "（当前权重与你的决策一致，无需调整）":
        "(Current weights already match your decisions; no changes needed)",
    "建议权重": "Suggested weights",
    "应用建议并保存？": "Apply the suggestion and save?",
    "已应用建议": "Suggestion applied",
    "建议权重已填入。点击“保存并重新评分”后生效；可随时恢复默认。":
        "Suggested weights are filled in. Click “Save & rescore” to apply; you can restore defaults anytime.",
    "你的保留/淘汰样本与当前权重基本一致，建议保持不变。":
        "Your keep/reject samples already match the current weights; keeping them unchanged is recommended.",
    "根据你的决策差异生成建议权重；应用后需重新评分生效。":
        "Suggested weights were derived from your decision differences; re-score after applying.",
}
_REVERSE = {english: chinese for chinese, english in TRANSLATIONS.items()}

# 运行时拼接的文案无法整串精确匹配，用模式翻译；{0} 等来自正则分组。
DYNAMIC_TRANSLATIONS = [
    (re.compile(r"^已撤销 (\d+) 个自动命名$"), "Reverted {0} auto names."),
    (re.compile(r"^按命名记忆（相似度 ≥ ([\d.]+)）自动回填姓名$"),
     "Filled names from naming memory (similarity ≥ {0})."),
    (re.compile(r"^ArcFace 模型不存在：(.+)$"), "ArcFace model not found: {0}"),
    (re.compile(r"^YuNet 五点检测模型不存在：(.+)$"), "YuNet five-point model not found: {0}"),
    (re.compile(r"^人脸模型初始化失败：(.+)$"), "Face model initialization failed: {0}"),
    (re.compile(r"^扫描失败：(.+)$"), "Scan failed: {0}"),
    (re.compile(r"^导入失败：(.+)$"), "Import failed: {0}"),
    (re.compile(r"^样本不足：至少各需 5 张保留与淘汰（当前保留 (\d+)、淘汰 (\d+)）$"),
     "Not enough samples: need at least 5 keep and 5 reject (currently {0} keep, {1} reject)."),
]


def normalize_language(value: str | None) -> str:
    return "en_US" if value and value.lower().startswith("en") else DEFAULT_LANGUAGE


def set_language(value: str | None) -> str:
    global _CURRENT_LANGUAGE
    _CURRENT_LANGUAGE = normalize_language(value)
    return _CURRENT_LANGUAGE


def current_language() -> str:
    return _CURRENT_LANGUAGE


def tr(text: str, language: str | None = None) -> str:
    target = normalize_language(language or _CURRENT_LANGUAGE)
    if target == "en_US":
        return TRANSLATIONS.get(text, text)
    return _REVERSE.get(text, text)


def tr_dynamic(text: str, language: str | None = None) -> str:
    """翻译运行时拼接的提示（含数字/路径）；未收录时原样返回。"""
    target = normalize_language(language or _CURRENT_LANGUAGE)
    if target != "en_US" or not text:
        return text
    exact = TRANSLATIONS.get(text)
    if exact:
        return exact
    for pattern, english in DYNAMIC_TRANSLATIONS:
        match = pattern.match(text)
        if match:
            return english.format(*match.groups())
    return text


def retranslate_tree(root, language: str | None = None) -> None:
    """翻译核心控件的固定文案；未收录的动态文本保持原样。"""
    from PySide6.QtWidgets import (
        QAbstractButton, QComboBox, QGroupBox, QLabel, QTabWidget, QTableWidget, QWidget,
    )

    target = normalize_language(language or _CURRENT_LANGUAGE)
    for widget in [root, *root.findChildren(QWidget)]:
        if isinstance(widget, (QLabel, QAbstractButton, QGroupBox)):
            widget.setText(tr(widget.text(), target))
        if isinstance(widget, QComboBox):
            for index in range(widget.count()):
                widget.setItemText(index, tr(widget.itemText(index), target))
        elif isinstance(widget, QTabWidget):
            for index in range(widget.count()):
                widget.setTabText(index, tr(widget.tabText(index), target))
        elif isinstance(widget, QTableWidget):
            for index in range(widget.columnCount()):
                item = widget.horizontalHeaderItem(index)
                if item:
                    item.setText(tr(item.text(), target))
        if widget.toolTip():
            widget.setToolTip(tr(widget.toolTip(), target))
