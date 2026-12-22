"""后台线程：扫描、导入、预览生成、评分（避免阻塞 UI）。"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from .. import db
from ..config import cache_dir
from ..grouping import GROUP_RULES_DEFAULT, regroup
from ..importer import import_sources, precheck, scan_source
from ..people import cluster_project
from ..preview import ensure_preview, ensure_proxy
from ..scoring import score_project


class ScanWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, paths: list[str], parent=None):
        super().__init__(parent)
        self.paths = paths

    def run(self) -> None:
        try:
            self.done.emit([scan_source(p) for p in self.paths])
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"扫描失败：{exc}")


class ImportWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, db_file: str, project_root: str, project_name: str,
                 scans: list, rules: dict, merge: str | None, do_group: bool,
                 preset: str, parent=None, *, copy_to: str | None = None,
                 template: str = "{shoot_date}/{camera}/{lens}",
                 name_template: str | None = None):
        super().__init__(parent)
        self.db_file = db_file
        self.project_root = project_root
        self.project_name = project_name
        self.scans = scans
        self.rules = rules
        self.merge = merge
        self.do_group = do_group
        self.preset = preset
        self.copy_to = copy_to
        self.template = template
        self.name_template = name_template

    def run(self) -> None:
        try:
            conn = db.connect(self.db_file)
            project_id = db.ensure_project(conn, self.project_name, self.project_root)
            res = import_sources(conn, project_id, self.scans, rules=self.rules,
                                 merge_strategy=self.merge, copy_to=self.copy_to,
                                 template=self.template, name_template=self.name_template)
            group_rules = self.rules.get('group_rules')
            if group_rules is not None:
                db.set_setting(conn, 'group_rules', json.dumps(group_rules, ensure_ascii=False))
            grouped = regroup(conn, project_id, self.preset) if self.do_group else None
            pc = precheck(self.scans, self.preset, group_rules or GROUP_RULES_DEFAULT)
            conn.close()
            self.done.emit({
                "project_id": project_id,
                "imported": res.imported,
                "skipped": res.skipped_existing,
                "duplicates": res.duplicates,
                "paired": res.paired,
                "copied": res.copied,
                "precheck": pc.to_dict(),
                "grouped": grouped,
            })
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"导入失败：{exc}")


class PreviewWorker(QThread):
    loaded = Signal(object)

    def __init__(self, items: list[tuple[int, str]], cache_root: str, parent=None):
        super().__init__(parent)
        self.items = items
        self.cache_root = cache_root

    def run(self) -> None:
        result = {}
        for photo_id, path in self.items:
            if self.isInterruptionRequested():
                return
            preview, err = ensure_preview(path, Path(self.cache_root))
            result[photo_id] = (str(preview) if preview else None, err)
        self.loaded.emit(result)


class ProxyWorker(QThread):
    """对比页专用：生成较大代理图，兼顾清晰度与加载速度。"""

    loaded = Signal(object)

    def __init__(self, items: list[tuple[int, str]], cache_root: str, parent=None):
        super().__init__(parent)
        self.items = items
        self.cache_root = cache_root

    def run(self) -> None:
        result = {}
        for photo_id, path in self.items:
            if self.isInterruptionRequested():
                return
            proxy, err = ensure_proxy(path, Path(self.cache_root))
            result[photo_id] = (str(proxy) if proxy else None, err)
        self.loaded.emit(result)


class ThumbWorker(QThread):
    loaded = Signal(object)

    def __init__(self, paths: list[tuple[int, str]], cache_root: str, parent=None):
        super().__init__(parent)
        self.paths = paths
        self.cache_root = cache_root

    def run(self) -> None:
        out = []
        for photo_id, path in self.paths:
            if self.isInterruptionRequested():
                return
            preview, err = ensure_preview(path, Path(self.cache_root), 320)
            out.append((photo_id, str(preview) if preview else None, err))
        self.loaded.emit(out)


class PeopleWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, db_file: str, project_id: int, root: str, parent=None):
        super().__init__(parent)
        self.db_file = db_file
        self.project_id = project_id
        self.root = root

    def run(self) -> None:
        try:
            conn = db.connect(self.db_file)
            result = cluster_project(conn, self.project_id, cache_dir(Path(self.root)))
            conn.close()
            self.done.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"人物聚类失败：{exc}")


class ScoreWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, db_file: str, project_id: int, root: str, force: bool = False,
                 parent=None):
        super().__init__(parent)
        self.db_file = db_file
        self.project_id = project_id
        self.root = root
        self.force = force

    def run(self) -> None:
        try:
            conn = db.connect(self.db_file)
            counts = score_project(conn, self.project_id, cache_dir(Path(self.root)),
                                   force=self.force)
            conn.close()
            self.done.emit(counts)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"评分失败：{exc}")
