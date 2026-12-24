"""XMP sidecar：字段映射、合并保留、冲突预检、备份、写读往返。"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .config import RAW_EXT, XMP_NS

ET.register_namespace("x", XMP_NS["x"])
ET.register_namespace("rdf", XMP_NS["rdf"])
ET.register_namespace("xmp", XMP_NS["xmp"])
ET.register_namespace("xmpDM", "http://ns.adobe.com/xap/1.0/DynamicMedia/")
ET.register_namespace("cull", XMP_NS["cull"])
ET.register_namespace("dc", "http://purl.org/dc/elements/1.1/")

_A = "{http://ns.adobe.com/xap/1.0/}"
_DM = "{http://ns.adobe.com/xap/1.0/DynamicMedia/}"
_C = "{https://photocull.local/ns/1.0/}"
RATING = _A + "Rating"
LABEL = _A + "Label"
# Lightroom 自身写 sidecar 时同时写 Rating 与 xmpDM:pick；但实测导入只应用星级与色标，
# 旗标仍需 Lightroom 决策交接插件，这里保留 pick 以便其它工具读取完整语义
PICK = _DM + "pick"
CULL_STATE = _C + "State"

VALID_LABELS = {"Red", "Yellow", "Green", "Blue", "Purple"}
PACKET_HEAD = '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
PACKET_TAIL = '\n<?xpacket end="w"?>'

TEMPLATE = (
    PACKET_HEAD
    + '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
      ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
      '  <rdf:Description rdf:about=""\n'
      '    xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
      '    xmlns:cull="https://photocull.local/ns/1.0/"/>\n'
      ' </rdf:RDF>\n'
      '</x:xmpmeta>'
    + PACKET_TAIL
)


@dataclass
class Decision:
    photo_id: int
    state: str
    rating: int
    color_label: str | None


def sidecar_path(photo_path: str | Path) -> Path:
    """RAW 用 Adobe 约定的同名 sidecar（IMG.ARW → IMG.xmp）；其它格式用 IMG.JPG.xmp。"""
    path = Path(photo_path)
    if path.suffix.lower() in RAW_EXT:
        return path.with_suffix(".xmp")
    return Path(str(path) + ".xmp")


def target_values(decision: Decision) -> dict:
    """把选片决策映射为 XMP 属性（待定同时清除旗标并写 cull:State）。"""
    attrs: dict[str, str] = {}
    if decision.state == "reject":
        attrs[RATING] = "-1"
        attrs[PICK] = "-1"
    elif decision.state == "keep":
        attrs[RATING] = str(max(0, min(5, decision.rating)))
        attrs[PICK] = "1"
    elif decision.state == "maybe":
        if decision.rating > 0:
            attrs[RATING] = str(decision.rating)
        attrs[PICK] = "0"
        attrs[CULL_STATE] = "maybe"
    if decision.color_label:
        label = decision.color_label.strip().capitalize()
        if label in VALID_LABELS:
            attrs[LABEL] = label
    return attrs


def read_xmp(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        root = ET.fromstring(path.read_text(encoding="utf-8"))
    except Exception:
        return {"_invalid": True}
    desc = root.find(".//{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description")
    if desc is None:
        return {}
    data = {}
    if RATING in desc.attrib:
        try:
            data["rating"] = int(desc.attrib[RATING])
        except ValueError:
            data["rating"] = None
    if LABEL in desc.attrib:
        data["label"] = desc.attrib[LABEL]
    if PICK in desc.attrib:
        try:
            data["pick"] = int(desc.attrib[PICK])
        except ValueError:
            data["pick"] = None
    if CULL_STATE in desc.attrib:
        data["cull_state"] = desc.attrib[CULL_STATE]
    return data


def _build_root(existing_text: str | None) -> ET.Element:
    if existing_text:
        return ET.fromstring(existing_text)
    return ET.fromstring(TEMPLATE)


def _ensure_description(root: ET.Element) -> ET.Element:
    rdf = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description"
    desc = root.find(f".//{rdf}")
    if desc is not None:
        return desc
    rdf_ns = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    rdf_el = root.find(f".//{{{rdf_ns}}}RDF")
    if rdf_el is None:
        rdf_el = ET.SubElement(root, f"{{{rdf_ns}}}RDF")
    return ET.SubElement(rdf_el, f"{{{rdf_ns}}}Description", {"rdf:about": ""})


def build_xmp(existing_text: str | None, decision: Decision) -> str:
    root = _build_root(existing_text)
    desc = _ensure_description(root)
    attrs = target_values(decision)
    for key in (RATING, LABEL, PICK, CULL_STATE):
        desc.attrib.pop(key, None)
    for key, value in attrs.items():
        desc.attrib[key] = value
    body = ET.tostring(root, encoding="unicode")
    if body.startswith("<?xml"):
        body = body.split("?>", 1)[1].lstrip()
    return PACKET_HEAD + body + PACKET_TAIL


def _backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    bak = path.with_name(path.name + ".bak")
    if bak.exists():
        bak = path.with_name(f"{path.name}.{int(time.time())}.bak")
    shutil.copy2(path, bak)
    return bak


def write_xmp(photo_path: str | Path, decision: Decision, action: str = "merge",
              dry_run: bool = False) -> dict:
    """写入单个 sidecar。action: merge / skip / overwrite / copy。"""
    sidecar = sidecar_path(photo_path)
    if action == "copy":
        sidecar = sidecar.with_name(sidecar.name.replace(".xmp", ".new.xmp"))
    result = {"sidecar": str(sidecar), "written": False, "backup": None, "skipped": False}

    existing_text = None
    if sidecar.exists():
        existing_text = sidecar.read_text(encoding="utf-8", errors="replace")
        if action == "skip":
            result["skipped"] = True
            return result
        if action == "merge":
            try:
                ET.fromstring(existing_text)
            except ET.ParseError:
                raise ValueError(f"已有 sidecar 解析失败，跳过以免破坏: {sidecar}")
    elif action == "overwrite":
        existing_text = None

    if action == "overwrite":
        content = build_xmp(None, decision)
    else:
        content = build_xmp(existing_text, decision)

    if dry_run:
        result["written"] = True
        return result

    sidecar.parent.mkdir(parents=True, exist_ok=True)
    if sidecar.exists():
        result["backup"] = str(_backup(sidecar))
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, sidecar)
    result["written"] = True
    return result


@dataclass
class ExportEntry:
    photo_id: int
    path: str
    sidecar: str
    exists: bool
    conflict: bool
    writable: bool
    existing: dict
    state: str
    rating: int
    label: str | None

    def to_dict(self) -> dict:
        return {
            "photo_id": self.photo_id,
            "path": self.path,
            "sidecar": self.sidecar,
            "exists": self.exists,
            "conflict": self.conflict,
            "writable": self.writable,
            "existing": self.existing,
            "state": self.state,
            "rating": self.rating,
            "label": self.label,
        }


def collect_decisions(conn, project_id: int) -> list[Decision]:
    rows = conn.execute(
        "SELECT p.id, d.state, d.rating, d.color_label FROM photos p"
        " JOIN decisions d ON d.photo_id = p.id"
        " WHERE p.project_id = ? AND d.state != 'pending' ORDER BY p.path",
        (project_id,),
    ).fetchall()
    return [
        Decision(r["id"], r["state"], r["rating"] or 0, r["color_label"]) for r in rows
    ]


def precheck_export(conn, project_id: int) -> dict:
    rows = conn.execute(
        "SELECT p.id, p.path, p.pair_path, d.state, d.rating, d.color_label"
        " FROM photos p JOIN decisions d ON d.photo_id = p.id"
        " WHERE p.project_id = ? AND d.state != 'pending' ORDER BY p.path",
        (project_id,),
    ).fetchall()

    entries: list[ExportEntry] = []
    for r in rows:
        decision = Decision(r["id"], r["state"], r["rating"] or 0, r["color_label"])
        expected = target_values(decision)
        sidecar = sidecar_path(r["path"])
        existing = read_xmp(sidecar) if sidecar.exists() else {}
        conflict = False
        if existing and not existing.get("_invalid"):
            if "rating" in existing and str(existing["rating"]) != expected.get(RATING):
                conflict = True
            if "label" in existing and existing["label"] != expected.get(LABEL):
                conflict = True
            if "pick" in existing and str(existing["pick"]) != expected.get(PICK):
                conflict = True
            if existing.get("cull_state") and existing["cull_state"] != expected.get(CULL_STATE):
                conflict = True
        writable = os.access(sidecar.parent, os.W_OK) if sidecar.parent.exists() else False
        entries.append(ExportEntry(
            photo_id=r["id"], path=r["path"], sidecar=str(sidecar),
            exists=sidecar.exists(), conflict=conflict, writable=writable,
            existing=existing, state=r["state"], rating=decision.rating,
            label=decision.color_label,
        ))

    conn.execute("DELETE FROM xmp_conflicts WHERE photo_id IN"
                 " (SELECT id FROM photos WHERE project_id = ?)", (project_id,))
    for e in entries:
        if e.conflict or not e.writable:
            conn.execute(
                "INSERT OR REPLACE INTO xmp_conflicts(photo_id, existing_rating, existing_label, action)"
                " VALUES (?,?,?,NULL)",
                (e.photo_id, e.existing.get("rating"), e.existing.get("label")),
            )
    conn.commit()
    return {
        "decided": len(entries),
        "will_write": sum(1 for e in entries if not e.conflict),
        "conflicts": sum(1 for e in entries if e.conflict),
        "existing_sidecars": sum(1 for e in entries if e.exists),
        "unwritable": sum(1 for e in entries if not e.writable),
        "entries": [e.to_dict() for e in entries],
    }


def export_decisions(conn, project_id: int, action: str = "merge", dry_run: bool = False,
                     progress=None) -> dict:
    if action not in {"merge", "skip", "overwrite", "copy"}:
        raise ValueError(f"未知冲突策略: {action}")
    rows = conn.execute(
        "SELECT p.id, p.path, p.pair_path, d.state, d.rating, d.color_label"
        " FROM photos p JOIN decisions d ON d.photo_id = p.id"
        " WHERE p.project_id = ? AND d.state != 'pending' ORDER BY p.path",
        (project_id,),
    ).fetchall()

    summary = {"units": len(rows), "written": 0, "skipped": 0, "errors": 0, "backups": 0}
    errors: list[dict] = []
    for i, r in enumerate(rows, start=1):
        decision = Decision(r["id"], r["state"], r["rating"] or 0, r["color_label"])
        targets = [r["path"]] + ([r["pair_path"]] if r["pair_path"] else [])
        for target in targets:
            try:
                res = write_xmp(target, decision, action=action, dry_run=dry_run)
                if res["skipped"]:
                    summary["skipped"] += 1
                elif res["written"]:
                    summary["written"] += 1
                if res["backup"]:
                    summary["backups"] += 1
            except Exception as exc:  # noqa: BLE001
                summary["errors"] += 1
                errors.append({"path": target, "error": str(exc)})
        if progress and (i % 20 == 0 or i == len(rows)):
            progress(i, len(rows))
    summary["error_details"] = errors
    return summary


def export_lightroom_plugin(conn, project_id: int, root: str | Path) -> Path:
    rows = conn.execute(
        "SELECT p.path, p.pair_path, d.state, d.rating, d.color_label FROM photos p"
        " JOIN decisions d ON d.photo_id = p.id"
        " WHERE p.project_id = ? AND d.state != 'pending' ORDER BY p.path",
        (project_id,),
    ).fetchall()
    if not rows:
        raise ValueError("没有已决策照片可导出。")

    def lua_string(value: str) -> str:
        # 用十进制 UTF-8 字节转义，路径不能注入 Lua；兼容中文与控制字符。
        return '"' + ''.join(f"\\{byte:03d}" for byte in value.encode('utf-8')) + '"'

    entries = []
    for row in rows:
        for target in [row['path']] + ([row['pair_path']] if row['pair_path'] else []):
            path = str(Path(target).resolve())
            entries.append("{ path = %s, rating = %d, color = %s, pick = %d }" % (
                lua_string(path), max(0, min(5, row['rating'] or 0)),
                lua_string((row['color_label'] or 'none').lower()),
                {'keep': 1, 'reject': -1, 'maybe': 0}[row['state']],
            ))
    base = Path(root) / '.cullcache' / 'lightroom'
    base.mkdir(parents=True, exist_ok=True)
    bundle = Path(tempfile.mkdtemp(prefix='decisions-', dir=base)) / 'PhotoCull.lrplugin'
    bundle.mkdir()
    (bundle / 'Info.lua').write_text('''return {
    LrSdkVersion = 6.0,
    LrSdkMinimumVersion = 4.0,
    LrToolkitIdentifier = 'local.photocull.decisions',
    LrPluginName = 'PhotoCull Decisions',
    LrLibraryMenuItems = {
        { title = '应用 PhotoCull 决策 / Apply PhotoCull decisions', file = 'Apply.lua' },
    },
    VERSION = { major = 1, minor = 0, revision = 0 },
}
''', encoding='utf-8')
    (bundle / 'Decisions.lua').write_text(
        'return {\n' + ',\n'.join(entries) + '\n}\n', encoding='utf-8')
    (bundle / 'Apply.lua').write_text('''local LrApplication = import 'LrApplication'
local LrDialogs = import 'LrDialogs'
local LrPathUtils = import 'LrPathUtils'
local LrTasks = import 'LrTasks'

LrTasks.startAsyncTask(function()
    local catalog = LrApplication.activeCatalog()
    local decisions = dofile(LrPathUtils.child(_PLUGIN.path, 'Decisions.lua'))
    local matches, missing = {}, 0
    for _, decision in ipairs(decisions) do
        local photo = catalog:findPhotoByPath(decision.path)
        if photo then
            table.insert(matches, { photo = photo, decision = decision })
        else
            missing = missing + 1
        end
    end
    if #matches == 0 then
        LrDialogs.message('PhotoCull',
            '未找到匹配照片，请先导入原路径照片。 / No matching photos. Import the original paths first.',
            'warning')
        return
    end
    local answer = LrDialogs.confirm('PhotoCull',
        string.format('更新 %d 张，未找到 %d 张。 / Update %d photos; %d missing.\\n',
            #matches, missing, #matches, missing) ..
        '将更新星级、色标与旗标。待定清除旗标；此操作可在 Lightroom 中撤销。自动 XMP 写入由 Lightroom 设置控制。 / Updates ratings, labels and flags. Maybe clears the flag. Undo is available in Lightroom. Automatic XMP writing follows Lightroom settings.',
        '应用 / Apply', '取消 / Cancel')
    if answer ~= 'ok' then return end
    local ok, err = LrTasks.pcall(function()
        return catalog:withWriteAccessDo('Apply PhotoCull decisions', function()
            for _, item in ipairs(matches) do
                item.photo:setRawMetadata('rating', item.decision.rating > 0 and item.decision.rating or nil)
                item.photo:setRawMetadata('colorNameForLabel', item.decision.color)
                item.photo:setRawMetadata('pickStatus', item.decision.pick)
            end
        end, { timeout = 30 })
    end)
    if not ok then
        LrDialogs.message('PhotoCull', tostring(err), 'critical')
        return
    end
    if err ~= 'executed' then
        LrDialogs.message('PhotoCull',
            '未获得目录写入权限，未应用决策。 / Catalog write access timed out; decisions were not applied.',
            'warning')
        return
    end
    LrDialogs.message('PhotoCull',
        string.format('已应用 %d 张，未找到 %d 张。 / Applied %d photos; %d missing.',
            #matches, missing, #matches, missing), 'info')
end)
''', encoding='utf-8')
    return bundle
