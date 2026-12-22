"""PhotoCull CLI：MVP 闭环（预检 → 导入 → 分组 → 评分 → 决策 → XMP 导出）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from . import db
from .actions import apply_decisions, next_unfinished_group, redo_last, undo_last
from .config import project_root, db_path, cache_dir, redact_text
from .grouping import (
    GROUP_RULES_DEFAULT, GROUP_RULES_SETTING, list_ungrouped, load_group_rules,
    regroup, rename_group, set_group_protected, timeline,
)
from .importer import (
    estimate_time_offset, import_sources, offset_from_reference_photos, precheck, scan_source,
)
from .people import (
    GLOBAL_AUTO_NAME_THRESHOLD, ArcFaceBackend, apply_auto_names, clear_global_memory,
    cluster_project, delete_person, forget_global_name, global_memory_path, list_people,
    load_global_templates, merge_people, rename_person, undo_auto_names,
    validate_face_samples, validate_name_holdout,
)
from .report import build_report
from .scoring import group_ranking, score_project, suggest_weights
from .xmp import export_decisions, export_lightroom_plugin, precheck_export


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _project(conn, root: Path) -> int:
    return db.ensure_project(conn, root.name, root)


_OPEN_CONNS: list = []


def _open(args):
    root = project_root(args.root)
    conn = db.connect(Path(args.db) if args.db else db_path(root))
    _OPEN_CONNS.append(conn)
    return conn, root, _project(conn, root)


def _align_scans(scans) -> None:
    """显式请求时，将互相关建议写入扫描对象的偏移设置。"""
    for target in scans[1:]:
        suggestion = estimate_time_offset(scans[0], target)
        print(f"[偏移建议] {suggestion.reason}；置信度 {suggestion.confidence:.0%}")
        if suggestion.matches >= 3 and suggestion.confidence >= 0.35:
            target.time_offset_sec = suggestion.offset_sec


def _apply_camera_labels(conn, project_id: int, scans, assignments) -> None:
    rows = conn.execute(
        "SELECT path, camera_label FROM sources WHERE project_id = ? ORDER BY id",
        (project_id,),
    ).fetchall()
    saved = {str(Path(row["path"]).resolve()): row["camera_label"] for row in rows}
    for scan in scans:
        scan.camera_label = saved.get(str(scan.root.resolve()))
    if assignments is None:
        return

    by_root = {scan.root.resolve(): scan for scan in scans}
    labels = {}
    for item in assignments:
        if "=" not in item:
            raise ValueError(f"机位标签需 来源路径=机位名称 形式: {item}")
        source, label = item.rsplit("=", 1)
        source_root = Path(source).resolve()
        if source_root not in by_root:
            raise ValueError(f"机位标签指定的来源未匹配: {source}")
        labels[source_root] = label.strip() or None
    for root, scan in by_root.items():
        scan.camera_label = labels.get(root)
        scan.camera_label_explicit = True


def cmd_precheck(args) -> int:
    scans = [scan_source(p) for p in args.sources]
    conn, _root, project_id = _open(args)
    _apply_camera_labels(conn, project_id, scans, args.camera_label)
    if args.align:
        _align_scans(scans)
    raw_rules = getattr(args, 'group_rules', None)
    group_rules = (json.loads(raw_rules) if isinstance(raw_rules, str) else raw_rules)
    if raw_rules is None:
        group_rules = load_group_rules(conn, project_id)
    pc = precheck(scans, args.preset,
                  group_rules if group_rules is not None else load_group_rules(conn, project_id))
    print(f"来源 {pc.sources} 个，文件 {pc.files} 个，拍摄单元 {pc.units} 个")
    print(f"RAW+JPEG 配对 {pc.pairs} 组，预计重复 {pc.duplicates} 个")
    print(f"时间不可靠 {pc.unreliable_time}，镜头信息缺失 {pc.missing_lens}，"
          f"闪光信息缺失 {pc.missing_flash}，不可读 {pc.unreadable}")
    print(f"预计分组：场景 {pc.estimated_scenes}，连拍 {pc.estimated_bursts}，"
          f"延时 {pc.estimated_delays}，组照 {pc.estimated_composites}")
    for rel in pc.relations:
        print(f"  - {rel['path']} | 机位 {rel['camera_label'] or '未指定'} "
              f"| {rel['camera_model'] or '未知机型'} "
              f"| 序列号 {rel['camera_serial'] or '缺失'} | {rel['files']} 文件"
              f" | 关系 {rel['cards']}（{rel['relation'] or '单来源'}）")
    return 0


def cmd_import(args) -> int:
    scans = [scan_source(p) for p in args.sources]
    conn, root, project_id = _open(args)
    _apply_camera_labels(conn, project_id, scans, args.camera_label)
    if args.align:
        _align_scans(scans)
    group_rules = getattr(args, 'group_rules', None)
    if isinstance(group_rules, str):
        group_rules = json.loads(group_rules)
    pc = precheck(scans, args.preset,
                  group_rules if group_rules is not None else load_group_rules(conn, project_id))
    print(f"[预检] 文件 {pc.files}，单元 {pc.units}，配对 {pc.pairs}，"
          f"预计重复 {pc.duplicates}，时间不可靠 {pc.unreliable_time}，"
          f"镜头缺失 {pc.missing_lens}，闪光缺失 {pc.missing_flash}")
    print(f"[预检] 预计场景 {pc.estimated_scenes}，连拍 {pc.estimated_bursts}，"
          f"延时 {pc.estimated_delays}，组照 {pc.estimated_composites}")
    if not args.yes:
        if args.copy_to:
            print(f"复制目标：{Path(args.copy_to).resolve()}  模板：{args.template}")
            if args.name:
                print(f"重命名模板：{args.name}")
        print("未执行导入。确认无误后追加 --yes 执行（默认原地索引；指定 --copy-to 时复制副本）。")
        return 0

    rules = {'group_rules': group_rules} if group_rules is not None else {}
    if args.rules:
        rules.update(json.loads(Path(args.rules).read_text(encoding="utf-8")))
    if args.rule:
        for item in args.rule:
            if "=" not in item:
                raise SystemExit(f"规则需 key=value 形式: {item}")
            k, v = item.split("=", 1)
            rules[k] = v
    try:
        res = import_sources(
            conn, project_id, scans, rules=rules, merge_strategy=args.merge,
            copy_to=args.copy_to, template=args.template, name_template=args.name,
        )
    except RuntimeError as exc:
        print(f"导入失败：{exc}")
        return 1
    print(f"导入完成：新增 {res.imported}，已存在跳过 {res.skipped_existing}，"
          f"重复 {res.duplicates}，配对 {res.paired}"
          + (f"，复制 {res.copied}" if res.copied else "")
          + f"；项目库 {db_path(root)}")
    if args.group:
        print(json.dumps(regroup(conn, project_id, args.preset,
                                 rules.get('group_rules')), ensure_ascii=False))
    return 0


def cmd_protect(args) -> int:
    conn, root, project_id = _open(args)
    ok = set_group_protected(conn, project_id, args.group, not args.off)
    if not ok:
        print(f"分组不存在: {args.group}")
        return 1
    row = conn.execute("SELECT type, confidence, protected FROM groups WHERE id = ?",
                       (args.group,)).fetchone()
    state = "已保护" if row["protected"] else "已取消保护"
    follow = ("重分组时将保留该组" if row["protected"]
              else "重分组时可能被自动算法重建")
    print(f"分组 #{args.group}（{row['type']}，置信度 {row['confidence'] or 0:.2f}）"
          f"{state}；{follow}")
    if row["protected"] and (row["confidence"] or 0) < 0.5:
        print("提示：该组为低置信组照，保护后请人工核对成员是否正确。")
    return 0


def cmd_rename(args) -> int:
    conn, root, project_id = _open(args)
    ok = rename_group(conn, project_id, args.group, args.name)
    if not ok:
        print(f"分组不存在: {args.group}")
        return 1
    row = conn.execute("SELECT name FROM groups WHERE id = ?", (args.group,)).fetchone()
    print(f"分组 #{args.group} 名称已设为：{row['name'] or '（空）'}")
    return 0


def cmd_offset(args) -> int:
    suggestion = offset_from_reference_photos(args.ref_photo, args.target_photo)
    print(f"[偏移建议] {suggestion.reason}；置信度 {suggestion.confidence:.0%}")
    if suggestion.offset_sec == 0 and suggestion.matches == 0:
        return 1
    if not args.apply:
        return 0

    conn, root, project_id = _open(args)
    target = str(Path(args.apply).resolve())
    cur = conn.execute(
        "UPDATE sources SET time_offset_sec = ? WHERE project_id = ? AND path = ?",
        (suggestion.offset_sec, project_id, target),
    )
    conn.commit()
    if not cur.rowcount:
        found = conn.execute(
            "SELECT path FROM sources WHERE project_id = ? AND path LIKE ?",
            (project_id, target.rstrip("\\/") + "%"),
        ).fetchone()
        if not found:
            print(f"未找到来源：{target}（可先执行 import）")
            return 1
        conn.execute(
            "UPDATE sources SET time_offset_sec = ? WHERE project_id = ? AND path = ?",
            (suggestion.offset_sec, project_id, found["path"]),
        )
        conn.commit()
        target = found["path"]
    print(f"已写入来源偏移：{target} → {suggestion.offset_sec}s"
          "（仅排序，不改原图时间；重分组后生效）")
    return 0


def cmd_group(args) -> int:
    conn, root, project_id = _open(args)
    if args.reset_group_rules:
        db.set_setting(conn, GROUP_RULES_SETTING, json.dumps(GROUP_RULES_DEFAULT))
    result = regroup(conn, project_id, args.preset)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    ungrouped = list_ungrouped(conn, project_id)
    print(f"未分组照片：{len(ungrouped)} 张")
    return 0


def cmd_groups(args) -> int:
    conn, root, project_id = _open(args)
    rows = timeline(conn, project_id)
    if not rows:
        print("暂无分组，先执行 import/group。")
        return 0
    for r in rows:
        tag = "*" if r["protected"] else " "
        print(f"{tag}#{r['id']:<4} {r['type']:<12} {r['frames']:>3} 帧 "
              f"{_fmt_ts(r['start_ts'])} → {_fmt_ts(r['end_ts'])} "
              f"置信度 {r['confidence'] or 0:.2f}  {r['name'] or ''}")
    return 0


def cmd_score(args) -> int:
    conn, root, project_id = _open(args)

    def progress(i, total):
        print(f"  评分 {i}/{total}", end="\r", flush=True)

    counts = score_project(conn, project_id, cache_dir(root), force=args.force,
                           progress=progress)
    print()
    print(f"评分完成：照片 {counts['photos']}，成功 {counts['scored']}，"
          f"预览失败 {counts['preview_failed']}，重复提示 {counts['duplicates']}，"
          f"闭眼 {counts['closed_eyes']}")
    return 0


def cmd_learn_weights(args) -> int:
    conn, root, project_id = _open(args)
    result = suggest_weights(conn, project_id)
    samples = result["samples"]
    print(f"样本：保留 {samples['keep']}，淘汰 {samples['reject']}；"
          f"置信度 {result['confidence']:.0%}")
    if not result["ok"]:
        print(result["reason"])
        return 0
    print(result["reason"])
    for dim, new in result["weights"].items():
        old = result["base"][dim]
        delta = result["deltas"].get(dim, 0.0)
        marker = "  ← 建议调整" if abs(new - old) >= 0.005 else ""
        print(f"  {dim:<12} {old:.2f} → {new:.2f}  差异 {delta:+.2f}{marker}")
    if args.apply:
        db.set_setting(conn, "score_weights",
                       json.dumps(result["weights"], ensure_ascii=False))
        print("已保存建议权重；执行 score --force 后生效。")
    elif result["changes"]:
        print("提示：当前仅显示建议，未修改设置。加 --apply 应用。")
    return 0


def cmd_people(args) -> int:
    conn, root, project_id = _open(args)
    if args.memory_list:
        templates = load_global_templates()
        if not templates:
            print("本机全局命名记忆为空。")
            return 0
        for template in templates:
            fingerprint = template.get("model_fingerprint") or ""
            tag = f"模型 {fingerprint[:24]}" if fingerprint else "旧记录（无模型指纹，不参与自动命名）"
            print(f"{template['name']}：{template['sample_count']} 个人脸样本（{tag}）")
        print(f"存储位置：{global_memory_path()}")
        return 0
    if args.memory_forget:
        if forget_global_name(args.memory_forget):
            print(f"已从全局命名记忆移除「{args.memory_forget}」。")
            return 0
        print(f"全局命名记忆中不存在「{args.memory_forget}」。")
        return 1
    if args.memory_clear:
        count = clear_global_memory()
        print(f"已清空全局命名记忆（{count} 位人物）。项目内命名模板不受影响。")
        return 0
    if args.no_global:
        db.set_setting(conn, "name_memory_global", "0")
        print("本项目已关闭跨项目命名复用；已有命名仍保留在本项目。")
        return 0
    if args.use_global:
        db.set_setting(conn, "name_memory_global", "1")
        print("本项目已开启跨项目命名复用。")
        return 0
    if args.rename is not None:
        person_id = args.rename
        if not args.name:
            print("重命名需要 --name 指定新名称。")
            return 1
        if not rename_person(conn, project_id, person_id, args.name):
            print(f"重命名失败：人物 #{person_id} 不存在或名称为空。")
            return 1
        print(f"已重命名人物 #{person_id} 为「{args.name.strip()}」。")
        return 0
    if args.merge:
        if args.into is None:
            print("合并需要 --into 指定目标人物。")
            return 1
        result = merge_people(conn, project_id, args.merge, args.into)
        if not result["ok"]:
            print(f"合并失败：{result['reason']}")
            return 1
        print(f"已合并 {result['merged']} 位人物，移动 {result['moved']} 个人脸到 #{args.into}。")
        return 0
    if args.delete is not None:
        result = delete_person(conn, project_id, args.delete)
        if not result["ok"]:
            print(f"删除失败：{result['reason']}")
            return 1
        print(f"已删除人物 #{args.delete} 及 {result['faces']} 个人脸记录；照片未受影响。"
              "如需重新识别，请加 --force 重新聚类。")
        return 0
    if args.undo_auto_name:
        result = undo_auto_names(conn, project_id)
        if not result["reverted"]:
            print(f"未撤销：{result['reason']}。")
            return 0
        print(f"已撤销最近一批自动命名，恢复为：{'、'.join(result['names'])}")
        return 0
    if args.auto_name:
        result = apply_auto_names(conn, project_id)
        if not result["renamed"]:
            print(f"自动命名完成：{result['reason']}。")
            return 0
        for item in result["names"]:
            print(f"人物 #{item['person_id']} → {item['name']}（相似度 {item['similarity']}）")
        print(f"自动命名完成：{result['renamed']} 位人物按命名记忆回填姓名。")
        return 0
    if args.list:
        people = list_people(conn, project_id)
        if not people:
            print("暂无人物聚类；先执行 people --model <本地 ArcFace ONNX>。")
            return 0
        for person in people:
            print(f"#{person['id']:<4} {person['name']}：{person['photo_count']} 张照片，"
                  f"{person['face_count']} 个人脸")
        return 0
    if args.model:
        model = str(Path(args.model).resolve())
        db.set_setting(conn, "arcface_model", model)
    else:
        model = None
    if args.detector_model:
        detector_model = str(Path(args.detector_model).resolve())
        db.set_setting(conn, "face_detector_model", detector_model)
    else:
        detector_model = None
    result = cluster_project(
        conn, project_id, cache_dir(root), force=args.force,
        eps=args.epsilon, min_samples=args.min_samples, model_path=model,
        detector_path=detector_model,
    )
    if result["state"] == "unavailable":
        print(f"人物聚类不可用：{result['reason']}（不阻塞手动选片）")
        return 2
    print(f"人物聚类完成：扫描 {result['scanned']}，人脸 {result['faces']}，"
          f"人物 {result['people']}，无人脸 {result['no_face']}，"
          f"失败 {result['failed']}，未归类噪声 {result['noise']}")
    print("提示：聚类仅供‘只看人物’筛选，不会自动淘汰照片；请人工核对。")
    return 0


def _face_validation_input(args):
    conn, root, _project_id = _open(args)
    manifest = Path(args.manifest).resolve()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    model = args.model or db.get_setting(conn, "arcface_model")
    if not model:
        candidate = cache_dir(root) / "models" / "arcface.onnx"
        model = candidate if candidate.is_file() else None
    detector = args.detector_model or db.get_setting(conn, "face_detector_model")
    if not detector:
        candidate = cache_dir(root) / "models" / "face_detection_yunet_2023mar.onnx"
        detector = candidate if candidate.is_file() else None
    backend = ArcFaceBackend(
        model, detector, scale_factor=args.scale_factor, flip_tta=args.flip_tta,
    )
    if not backend.available():
        print(f"真实模型验收不可用：{backend.unavailable_reason}")
        return None
    return root, manifest, payload, backend, model, detector


def _write_face_validation(result, args, root, manifest, payload, model, detector,
                           default_name: str) -> Path:
    result["arcface_model"] = str(model)
    result["detector_model"] = str(detector)
    with Path(model).open("rb") as handle:
        result["arcface_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    with Path(detector).open("rb") as handle:
        result["detector_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    result["manifest"] = str(manifest)
    result["description"] = payload.get("description", "")
    output = Path(args.output) if args.output else cache_dir(root) / "reports" / default_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def cmd_people_validate(args) -> int:
    context = _face_validation_input(args)
    if context is None:
        return 2
    root, manifest, payload, backend, model, detector = context
    result = validate_face_samples(
        backend, _payload_samples(payload, manifest), eps=args.epsilon,
        min_detection_rate=args.min_detection_rate,
        min_aligned_rate=args.min_aligned_rate,
    )
    output = _write_face_validation(
        result, args, root, manifest, payload, model, detector, "people-validation.json"
    )
    print(f"检出率 {result['detection_rate']:.0%}，五点对齐率 {result['aligned_rate']:.0%}，"
          f"同人最低相似度 {result['same_min']}，跨人最高相似度 {result['different_max']}，"
          f"间隔 {result['margin']}，聚类一致 {result['cluster_consistent']}")
    print(f"验收{'通过' if result['passed'] else '未通过'}；报告：{output}")
    return 0 if result["passed"] else 3


def cmd_people_validate_names(args) -> int:
    context = _face_validation_input(args)
    if context is None:
        return 2
    root, manifest, payload, backend, model, detector = context
    result = validate_name_holdout(
        backend, _payload_samples(payload, manifest),
        train_per_identity=args.train_per_identity, threshold=args.threshold,
        min_accuracy=args.min_accuracy, unknown_identities=args.unknown_identities,
    )
    output = _write_face_validation(
        result, args, root, manifest, payload, model, detector,
        "people-naming-validation.json",
    )
    print(f"留出验收：{result['known_identities']} 个已知身份，测试 {result['tested']}，"
          f"正确 {result['correct']}，未命名 {result['unassigned']}，错配 {result['wrong']}，"
          f"准确率 {result['accuracy']:.0%}，阈值 {result['threshold']}")
    if result["unknown_tested"]:
        print(f"陌生人拒识：{result['unknown_identities']} 个身份，测试 "
              f"{result['unknown_tested']}，误接受 {result['false_accepted']}，"
              f"误接受率 {result['false_accept_rate']:.0%}")
    print(f"命名验收{'通过' if result['passed'] else '未通过'}；报告：{output}")
    return 0 if result["passed"] else 3


def _payload_samples(payload: dict, manifest: Path) -> list[dict]:
    return [
        {"path": str((manifest.parent / item["path"]).resolve()), "identity": item["identity"]}
        for item in payload["samples"]
    ]


def cmd_decide(args) -> int:
    if not args.photo and not args.group:
        raise SystemExit("请指定 --photo 或 --group")
    conn, root, project_id = _open(args)
    photo_ids = [args.photo]
    if args.group:
        rows = conn.execute(
            "SELECT photo_id FROM group_members WHERE group_id = ? ORDER BY position",
            (args.group,),
        ).fetchall()
        if not rows:
            raise SystemExit(f"分组不存在或为空: {args.group}")
        photo_ids = [r["photo_id"] for r in rows]
    changed = apply_decisions(conn, project_id, photo_ids, args.state, args.rating,
                              args.label, args.reason)
    print(f"已更新 {len(photo_ids)} 张（实际变化 {changed}），状态={args.state}")
    return 0


def cmd_undo(args) -> int:
    conn, root, project_id = _open(args)
    count = undo_last(conn, project_id)
    if count:
        print(f"已撤销 {count} 张照片的决策")
    else:
        print("没有可撤销的操作")
    return 0


def cmd_redo(args) -> int:
    conn, root, project_id = _open(args)
    count = redo_last(conn, project_id)
    print(f"已重做 {count} 张照片的决策" if count else "没有可重做的决策")
    return 0


def cmd_next(args) -> int:
    conn, root, project_id = _open(args)
    row = next_unfinished_group(conn, project_id)
    if not row:
        print("所有分组均已处理完成")
        return 0
    print(f"下一未完成组：#{row['id']} {row['type']} {row['frames']} 帧 {row['name'] or ''}")
    return 0


def cmd_group_info(args) -> int:
    conn, root, project_id = _open(args)
    group = conn.execute(
        "SELECT * FROM groups WHERE id = ? AND project_id = ?", (args.id, project_id)
    ).fetchone()
    if not group:
        raise SystemExit(f"分组不存在: {args.id}")
    ranking = group_ranking(conn, args.id)
    peak = max(ranking, key=lambda x: x["score"]) if ranking else None
    print(f"#{group['id']} {group['type']} {group['name'] or ''} "
          f"置信度 {group['confidence'] or 0:.2f}")
    for item in ranking:
        mark = "*" if peak and item["photo_id"] == peak["photo_id"] else " "
        reasons = item["reasons"]
        why = reasons.get("clarity", {}).get("reason", "")
        if reasons.get("duplicate"):
            why += "；" + reasons["duplicate"]["reason"]
        print(f"{mark} {item['position']:>2}. photo {item['photo_id']:<5} "
              f"得分 {item['score']:>6.3f} 状态 {item['state']:<7} "
              f"星级 {item['rating']} | {why}")
        print(f"      {item['path']}")
    if peak:
        print(f"\nAI 推荐峰值帧：photo {peak['photo_id']}（{peak['reasons'].get('clarity', {}).get('reason', '')}）")
    return 0


def cmd_export(args) -> int:
    conn, root, project_id = _open(args)
    pre = precheck_export(conn, project_id)
    print(f"[预检] 已决策 {pre['decided']}，将写入 {pre['will_write']}，"
          f"已有 sidecar {pre['existing_sidecars']}，冲突 {pre['conflicts']}，"
          f"无权限 {pre['unwritable']}")
    print("提示：JPEG 独立 sidecar 不被 Lightroom 读取；Rating=-1 不等于 Lightroom 拒绝旗标，"
          "建议用 Lightroom 决策交接。")
    if args.dry_run:
        for e in pre["entries"]:
            flag = "冲突" if e["conflict"] else "ok"
            print(f"  {flag:<4} {e['path']} → {e['sidecar']}")
        return 0
    if not args.yes:
        print("未写入。确认后追加 --yes；冲突策略用 --action merge|skip|overwrite|copy。")
        return 0
    summary = export_decisions(conn, project_id, action=args.action, dry_run=False)
    print(f"导出完成：单元 {summary['units']}，写入 {summary['written']}，"
          f"跳过 {summary['skipped']}，备份 {summary['backups']}，错误 {summary['errors']}")
    for err in summary["error_details"]:
        print(f"  错误 {err['path']}: {err['error']}")
    return 0


def cmd_export_lightroom(args) -> int:
    conn, root, project_id = _open(args)
    path = export_lightroom_plugin(conn, project_id, root)
    print(path)
    return 0


def cmd_report(args) -> int:
    conn, root, project_id = _open(args)
    path = build_report(conn, project_id, root, args.out)
    print(f"选片报告已生成：{path}")
    return 0


def cmd_status(args) -> int:
    conn, root, project_id = _open(args)
    photos = conn.execute(
        "SELECT COUNT(*) c FROM photos WHERE project_id = ?", (project_id,)
    ).fetchone()["c"]
    groups = conn.execute(
        "SELECT type, COUNT(*) c FROM groups WHERE project_id = ? GROUP BY type", (project_id,)
    ).fetchall()
    states = conn.execute(
        "SELECT d.state, COUNT(*) c FROM decisions d JOIN photos p ON p.id = d.photo_id"
        " WHERE p.project_id = ? GROUP BY d.state", (project_id,)
    ).fetchall()
    scored = conn.execute(
        "SELECT COUNT(*) c FROM ai_scores s JOIN photos p ON p.id = s.photo_id"
        " WHERE p.project_id = ?", (project_id,)
    ).fetchone()["c"]
    print(f"项目：{root}  |  照片 {photos}  |  已评分 {scored}")
    print("分组：" + ("，".join(f"{r['type']} {r['c']}" for r in groups) or "无"))
    print("决策：" + ("，".join(f"{r['state']} {r['c']}" for r in states) or "无"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="photocull", description="本地优先连拍选片工具 (MVP)")
    parser.add_argument("--root", default=".", help="项目根目录（缓存库位于 .cullcache/）")
    parser.add_argument("--db", default=None, help="自定义数据库路径")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("precheck", help="导入前预检")
    p.add_argument("sources", nargs="+")
    p.add_argument("--align", action="store_true",
                   help="显示并应用互相关偏移建议（预检不写数据库）")
    p.add_argument("--camera-label", action="append", default=None,
                   help="指定来源机位，格式 来源路径=机位名称；可重复指定，空名称清除")
    p.add_argument("--preset", default="auto",
                   choices=["auto", "portrait", "sports", "event", "landscape", "timelapse"])
    p.add_argument("--group-rules", default=None,
                   help='覆盖项目组照识别 JSON，如 {"hdr":false,"pano":true,"focus_stack":true}')
    p.set_defaults(func=cmd_precheck)

    p = sub.add_parser("import", help="导入来源（原地索引）")
    p.add_argument("sources", nargs="+")
    p.add_argument("--yes", action="store_true", help="确认执行")
    p.add_argument("--merge", choices=["backup", "split", "overflow", "multi_cam", "unknown"],
                   help="手动指定来源关系，覆盖自动判断")
    p.add_argument("--rules", help="导入规则 JSON 文件")
    p.add_argument("--rule", action="append", help="导入规则覆盖 key=value")
    p.add_argument("--copy-to", default=None,
                   help="复制到目标目录（默认原地索引；复制不修改来源）")
    p.add_argument("--template", default="{shoot_date}/{camera}/{lens}",
                   help="目标子目录模板，支持 {shoot_date}/{year}/{month}/{day}/{camera}/{lens}")
    p.add_argument("--name", default=None,
                   help="重命名模板，如 {shoot_date}_{stem}；默认保留原文件名")
    p.add_argument("--group", action="store_true", help="导入后立即分组")
    p.add_argument("--align", action="store_true",
                   help="按互相关建议设置其他来源相对首个来源的时间偏移")
    p.add_argument("--camera-label", action="append", default=None,
                   help="指定来源机位，格式 来源路径=机位名称；可重复指定，空名称清除")
    p.add_argument("--preset", default="auto")
    p.add_argument("--group-rules", default=None,
                   help='导入并分组时使用的组照 JSON，如 {"hdr":false,"pano":true,"focus_stack":true}')
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("group", help="自动分组/重新分组")
    p.add_argument("--preset", default="auto",
                   choices=["auto", "portrait", "sports", "event", "landscape", "timelapse"])
    p.add_argument("--reset-group-rules", action="store_true",
                   help="恢复 HDR/全景/景深识别默认开启并保存到项目设置")
    p.set_defaults(func=cmd_group)

    p = sub.add_parser("groups", help="查看时间轴分组")
    p.set_defaults(func=cmd_groups)

    p = sub.add_parser("protect", help="保护/取消保护分组（重分组时保留）")
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--off", action="store_true", help="取消保护")
    p.set_defaults(func=cmd_protect)

    p = sub.add_parser("rename", help="重命名场景或分组")
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--name", required=True, help="新名称；空字符串表示清除")
    p.set_defaults(func=cmd_rename)

    p = sub.add_parser("offset", help="按两张基准照片计算双机位时间偏移")
    p.add_argument("--ref-photo", required=True, help="基准来源（卡1）中的照片")
    p.add_argument("--target-photo", required=True, help="待对齐来源（卡2）中的照片")
    p.add_argument("--apply", default=None,
                   help="将建议写入该来源目录（sources.path）；省略则只显示建议")
    p.set_defaults(func=cmd_offset)

    p = sub.add_parser("score", help="运行检测与评分")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("learn-weights", help="从保留/淘汰决策学习个性化权重建议")
    p.add_argument("--apply", action="store_true", help="保存建议权重（需重新评分生效）")
    p.set_defaults(func=cmd_learn_weights)

    p = sub.add_parser("people", help="本地人物聚类（ArcFace + DBSCAN）或列出人物")
    p.add_argument("--list", action="store_true", help="只列出已有人物与照片数")
    p.add_argument("--rename", type=int, default=None, help="重命名人物 ID，需配合 --name")
    p.add_argument("--name", default=None, help="人物新名称")
    p.add_argument("--merge", type=int, nargs="+", default=None,
                   help="要合并的来源人物 ID（需配合 --into）")
    p.add_argument("--into", type=int, default=None, help="合并目标人物 ID")
    p.add_argument("--delete", type=int, default=None, help="删除人物 ID 及其人脸记录，照片不受影响")
    p.add_argument("--auto-name", action="store_true",
                   help="用已命名人物的命名记忆给默认名人物回填姓名")
    p.add_argument("--undo-auto-name", action="store_true",
                   help="撤销最近一批自动命名（手动改过的名称不受影响）")
    p.add_argument("--no-global", action="store_true", help="本项目关闭跨项目命名复用")
    p.add_argument("--use-global", action="store_true", help="本项目开启跨项目命名复用")
    p.add_argument("--memory-list", action="store_true", help="列出本机全局命名记忆")
    p.add_argument("--memory-forget", default=None, help="从全局命名记忆移除指定姓名")
    p.add_argument("--memory-clear", action="store_true", help="清空全局命名记忆")
    p.add_argument("--model", default=None, help="本地 ArcFace ONNX 模型路径并保存到设置")
    p.add_argument("--detector-model", default=None,
                   help="本地 YuNet ONNX 五点检测模型；不指定且无默认模型时回退 Haar")
    p.add_argument("--force", action="store_true", help="重新扫描全部照片")
    p.add_argument("--epsilon", type=float, default=0.45, help="DBSCAN 余弦距离阈值")
    p.add_argument("--min-samples", type=int, default=2, help="DBSCAN 最小人脸样本数")
    p.set_defaults(func=cmd_people)

    p = sub.add_parser("people-validate", help="用真实样例验收五点对齐、同人/跨人相似度与聚类")
    p.add_argument("--manifest", required=True,
                   help="JSON 清单：samples=[{path, identity}]，相对路径以清单目录为基准")
    p.add_argument("--model", default=None, help="ArcFace ONNX；默认读取设置或项目 models 目录")
    p.add_argument("--detector-model", default=None, help="YuNet ONNX；默认读取设置或项目 models 目录")
    p.add_argument("--scale-factor", type=float, default=1 / 128.0,
                   help="实验用输入归一化比例；默认 1/128，不改变正常聚类配置")
    p.add_argument("--flip-tta", action="store_true",
                   help="实验用水平翻转 TTA：原图与镜像向量平均后归一化")
    p.add_argument("--epsilon", type=float, default=0.45, help="验收聚类的 DBSCAN 余弦距离阈值")
    p.add_argument("--min-detection-rate", type=float, default=1.0,
                   help="最低检出率；独立人像集可用 0.9，难例保留在报告中")
    p.add_argument("--min-aligned-rate", type=float, default=1.0, help="最低五点对齐率")
    p.add_argument("--output", default=None, help="验收 JSON 输出路径")
    p.set_defaults(func=cmd_people_validate)

    p = sub.add_parser("people-validate-names", help="独立人像留出法验收自动命名准确率与误配")
    p.add_argument("--manifest", required=True,
                   help="JSON 清单：samples=[{path, identity}]，相对路径以清单目录为基准")
    p.add_argument("--model", default=None, help="ArcFace ONNX；默认读取设置或项目 models 目录")
    p.add_argument("--detector-model", default=None, help="YuNet ONNX；默认读取设置或项目 models 目录")
    p.add_argument("--scale-factor", type=float, default=1 / 128.0,
                   help="实验用输入归一化比例；默认 1/128，不改变正常聚类配置")
    p.add_argument("--flip-tta", action="store_true",
                   help="实验用水平翻转 TTA：原图与镜像向量平均后归一化")
    p.add_argument("--train-per-identity", type=int, default=2, help="每个身份用于命名记忆的照片数")
    p.add_argument("--unknown-identities", type=int, default=0,
                   help="指定数量身份不建模板，全部照片用于陌生人误接受测试")
    p.add_argument("--threshold", type=float, default=GLOBAL_AUTO_NAME_THRESHOLD,
                   help="自动命名最低余弦相似度，默认使用全局记忆阈值")
    p.add_argument("--min-accuracy", type=float, default=0.8, help="最低留出集准确率")
    p.add_argument("--output", default=None, help="验收 JSON 输出路径")
    p.set_defaults(func=cmd_people_validate_names)

    p = sub.add_parser("decide", help="设置单张或整组决策")
    p.add_argument("--photo", type=int)
    p.add_argument("--group", type=int)
    p.add_argument("--state", required=True,
                   choices=["pending", "keep", "reject", "maybe"])
    p.add_argument("--rating", type=int, choices=range(0, 6))
    p.add_argument("--label", choices=["Red", "Yellow", "Green", "Blue", "Purple"])
    p.add_argument("--reason", default=None)
    p.set_defaults(func=cmd_decide)

    p = sub.add_parser("undo", help="撤销最近一次决策")
    p.set_defaults(func=cmd_undo)

    p = sub.add_parser("redo", help="重做最近撤销的决策")
    p.set_defaults(func=cmd_redo)

    p = sub.add_parser("next", help="跳到下一未完成组")
    p.set_defaults(func=cmd_next)

    p = sub.add_parser("group-info", help="查看组内排名与 AI 理由")
    p.add_argument("--id", type=int, required=True)
    p.set_defaults(func=cmd_group_info)

    p = sub.add_parser("export", help="导出 XMP sidecar")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--action", default="merge",
                   choices=["merge", "skip", "overwrite", "copy"])
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("export-lightroom", help="生成 Lightroom 决策插件")
    p.set_defaults(func=cmd_export_lightroom)

    p = sub.add_parser("report", help="生成选片报告 (HTML)")
    p.add_argument("--out", default=None, help="输出路径（默认 .cullcache/reports/）")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("status", help="项目概览")
    p.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("PHOTOCULL_DEBUG"):
            raise
        print(f"错误：{redact_text(str(exc))}", file=sys.stderr)
        return 1
    finally:
        for conn in _OPEN_CONNS:
            conn.close()
        _OPEN_CONNS.clear()


if __name__ == "__main__":
    sys.exit(main())
