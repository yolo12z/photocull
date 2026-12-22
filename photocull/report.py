"""选片报告：项目统计、分组峰值、决策分布与 AI 理由摘要（自包含 HTML）。"""

from __future__ import annotations

import html
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from .config import EXPOSURE_CLIP_RATIO
from .people import list_people
from .scoring import group_ranking

TYPE_LABELS = {
    "burst": "连拍", "delay": "延时", "hdr": "HDR",
    "pano": "全景", "focus_stack": "景深", "manual": "手动",
}
STATE_LABELS = {"pending": "未决", "keep": "保留", "reject": "淘汰", "maybe": "待定"}


def default_report_path(root: str | Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(root) / ".cullcache" / "reports" / f"report-{stamp}.html"


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


def _esc(value) -> str:
    return html.escape("" if value is None else str(value))


def _bars(state_counts: Counter) -> str:
    total = sum(state_counts.values()) or 1
    rows = []
    for state in ("keep", "reject", "maybe", "pending"):
        count = state_counts.get(state, 0)
        percent = count / total * 100
        rows.append(
            f"<tr><td>{STATE_LABELS.get(state, state)}</td><td>{count}</td>"
            f"<td><div class='bar'><span style='width:{percent:.1f}%'></span></div></td>"
            f"<td>{percent:.1f}%</td></tr>"
        )
    return "".join(rows)


def build_report(conn, project_id: int, root: str | Path,
                 out: str | Path | None = None) -> Path:
    """生成选片报告并返回文件路径。只读数据库，不修改任何照片或决策。"""
    root = Path(root)
    target = Path(out) if out else default_report_path(root)
    project = conn.execute(
        "SELECT name, root_path, created_at FROM projects WHERE id = ?", (project_id,)
    ).fetchone()
    if not project:
        raise ValueError(f"项目不存在: {project_id}")

    photo_count = conn.execute(
        "SELECT COUNT(*) c FROM photos WHERE project_id = ?", (project_id,)
    ).fetchone()["c"]
    scored_count = conn.execute(
        "SELECT COUNT(*) c FROM ai_scores s JOIN photos p ON p.id = s.photo_id"
        " WHERE p.project_id = ?", (project_id,)
    ).fetchone()["c"]
    state_rows = conn.execute(
        "SELECT d.state, COUNT(*) c FROM decisions d JOIN photos p ON p.id = d.photo_id"
        " WHERE p.project_id = ? GROUP BY d.state", (project_id,)
    ).fetchall()
    state_counts = Counter({r["state"]: r["c"] for r in state_rows})
    flash = conn.execute(
        "SELECT"
        " COALESCE(SUM(CASE WHEN flash_info_reliable = 1 AND has_flash = 1 THEN 1 ELSE 0 END), 0) fired,"
        " COALESCE(SUM(CASE WHEN flash_info_reliable = 1 AND has_flash = 0 THEN 1 ELSE 0 END), 0) not_fired,"
        " COALESCE(SUM(CASE WHEN COALESCE(flash_info_reliable, 0) != 1 THEN 1 ELSE 0 END), 0) missing"
        " FROM photos WHERE project_id = ?",
        (project_id,),
    ).fetchone()
    flash_fired, flash_not_fired, flash_missing = (
        flash["fired"], flash["not_fired"], flash["missing"]
    )
    flash_known = flash_fired + flash_not_fired
    flash_fired_pct = flash_fired / flash_known * 100 if flash_known else 0.0
    flash_not_fired_pct = flash_not_fired / flash_known * 100 if flash_known else 0.0

    people = list_people(conn, project_id)
    face_count = conn.execute(
        "SELECT COUNT(*) c FROM face_clusters f JOIN photos p ON p.id = f.photo_id"
        " WHERE p.project_id = ?",
        (project_id,),
    ).fetchone()["c"]
    people_rows = "".join(
        f"<tr><td>{_esc(person['name'])}</td><td>{person['photo_count']}</td>"
        f"<td>{person['face_count']}</td></tr>" for person in people
    ) or "<tr><td colspan='3'>暂无人物聚类结果</td></tr>"

    groups = conn.execute(
        "SELECT id, type, name, start_ts FROM groups"
        " WHERE project_id = ? AND type != 'scene' ORDER BY start_ts",
        (project_id,),
    ).fetchall()

    # AI 理由摘要：直接从 reason_json 统计，兼容没有新列的历史数据
    motion_suspected = composition_tips = exposure_bad = duplicates = closed_eyes = 0
    reason_rows = conn.execute(
        "SELECT s.eye_state, s.reason_json FROM ai_scores s"
        " JOIN photos p ON p.id = s.photo_id WHERE p.project_id = ?",
        (project_id,),
    ).fetchall()
    for row in reason_rows:
        if row["eye_state"] == "closed":
            closed_eyes += 1
        try:
            reasons = json.loads(row["reason_json"] or "{}")
        except json.JSONDecodeError:
            continue
        if reasons.get("motion_blur", {}).get("state") == "suspected":
            motion_suspected += 1
        if reasons.get("composition"):
            composition_tips += 1
        if reasons.get("exposure", {}).get("ratio", 0) >= EXPOSURE_CLIP_RATIO:
            exposure_bad += 1
        if reasons.get("duplicate"):
            duplicates += 1

    group_rows = []
    for group in groups:
        ranking = group_ranking(conn, group["id"])
        peak = max(ranking, key=lambda r: r["score"]) if ranking else None
        states = Counter(r["state"] for r in ranking)
        peak_name = Path(peak["path"]).name if peak else "-"
        peak_score = f"{peak['score']:.3f}" if peak else "-"
        peak_reason = ""
        if peak:
            peak_reason = peak["reasons"].get("clarity", {}).get("reason", "")
        group_rows.append(
            "<tr>"
            f"<td>#{group['id']}</td>"
            f"<td>{TYPE_LABELS.get(group['type'], group['type'])}</td>"
            f"<td>{_esc(group['name'] or '-')}</td>"
            f"<td>{_fmt_ts(group['start_ts'])}</td>"
            f"<td>{len(ranking)}</td>"
            f"<td>{_esc(peak_name) if peak else '-'}</td>"
            f"<td>{peak_score}</td>"
            f"<td>{_esc(peak_reason)}</td>"
            f"<td>{states.get('keep', 0)} / {states.get('reject', 0)}"
            f" / {states.get('pending', 0)}</td>"
            "</tr>"
        )

    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    decision_total = sum(state_counts.values())
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhotoCull 选片报告</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 32px; background: #0f1317; color: #d8dee9;
         font: 14px/1.6 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }}
  .wrap {{ max-width: 1160px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  h2 {{ margin: 30px 0 10px; font-size: 17px; color: #9fd0ff; }}
  .meta {{ color: #8a93a3; margin-bottom: 22px; }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .card {{ background: #171d23; border: 1px solid #232c35; border-radius: 10px;
           padding: 14px 16px; }}
  .card .num {{ font-size: 24px; font-weight: 700; }}
  .card .label {{ color: #8a93a3; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; background: #151b21;
           border: 1px solid #232c35; border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid #202830; }}
  th {{ background: #1a222a; color: #9aa7b8; font-weight: 600; font-size: 12px; }}
  tr:last-child td {{ border-bottom: none; }}
  .bar {{ width: 150px; height: 8px; background: #232c35; border-radius: 4px; }}
  .bar span {{ display: block; height: 100%; background: #4da3ff; border-radius: 4px; }}
  .note {{ margin-top: 24px; color: #8a93a3; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>PhotoCull 选片报告</h1>
  <div class="meta">项目：{_esc(project['name'])}　|　目录：{_esc(project['root_path'])}
    　|　生成时间：{generated}</div>

  <div class="cards">
    <div class="card"><div class="num">{photo_count}</div><div class="label">照片总数</div></div>
    <div class="card"><div class="num">{scored_count}</div><div class="label">已 AI 评分</div></div>
    <div class="card"><div class="num">{len(groups)}</div><div class="label">可对比分组</div></div>
    <div class="card"><div class="num">{decision_total}</div><div class="label">已决策</div></div>
  </div>

  <h2>决策分布</h2>
  <table>
    <tr><th>状态</th><th>数量</th><th>占比</th><th></th></tr>
    {_bars(state_counts)}
  </table>

  <h2>闪光统计</h2>
  <table>
    <tr><th>状态</th><th>数量</th><th>说明</th></tr>
    <tr><td>已触发</td><td>{flash_fired}</td><td>占有闪光信息照片 {flash_fired_pct:.1f}%</td></tr>
    <tr><td>未触发</td><td>{flash_not_fired}</td><td>占有闪光信息照片 {flash_not_fired_pct:.1f}%</td></tr>
    <tr><td>信息缺失</td><td>{flash_missing}</td><td>EXIF 无闪光字段或无法解析，不参与触发比例</td></tr>
  </table>

  <h2>人物聚类（P2）</h2>
  <table>
    <tr><th>人物</th><th>照片数</th><th>人脸数</th></tr>
    {people_rows}
  </table>
  <div class="note">共 {face_count} 个人脸。聚类仅用于筛选，不自动改变决策；噪声人脸不强行归类。</div>

  <h2>检测理由摘要</h2>
  <table>
    <tr><th>指标</th><th>数量</th><th>说明</th></tr>
    <tr><td>疑似运动模糊</td><td>{motion_suspected}</td><td>方向梯度能量差异显著，建议 1:1 复核</td></tr>
    <tr><td>构图提示</td><td>{composition_tips}</td><td>三分法/地平线启发式，仅提示不打分</td></tr>
    <tr><td>曝光异常</td><td>{exposure_bad}</td><td>高光或阴影贴边比例超阈值</td></tr>
    <tr><td>疑似重复</td><td>{duplicates}</td><td>组内哈希相近，建议二选一</td></tr>
    <tr><td>闭眼</td><td>{closed_eyes}</td><td>检测到闭眼或模型不可用降级</td></tr>
  </table>

  <h2>分组与峰值帧</h2>
  <table>
    <tr><th>组</th><th>类型</th><th>名称</th><th>开始</th><th>帧数</th>
        <th>AI 峰值</th><th>得分</th><th>理由</th><th>保留/淘汰/待定</th></tr>
    {''.join(group_rows) or "<tr><td colspan='9'>暂无分组</td></tr>"}
  </table>

  <div class="note">AI 结果仅为辅助建议，最终保留/淘汰由人工决定。
  报告只读取本地数据库，不修改原图与 sidecar。</div>
</div>
</body>
</html>
"""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_text, encoding="utf-8")
    return target
