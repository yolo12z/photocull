"""共享业务操作：决策写入、撤销重做与下一未完成组。"""

from __future__ import annotations

import json


def decision_snapshot(conn, photo_id: int) -> dict:
    row = conn.execute(
        "SELECT state, rating, color_label, reason FROM decisions WHERE photo_id = ?",
        (photo_id,),
    ).fetchone()
    return dict(row, exists=True) if row else {
        "state": "pending", "rating": 0, "color_label": None, "reason": None, "exists": False,
    }


def _restore_decision(conn, photo_id: int, snapshot: dict) -> None:
    if not snapshot.get("exists", True):
        conn.execute("DELETE FROM decisions WHERE photo_id = ?", (photo_id,))
        return
    conn.execute(
        "INSERT INTO decisions(photo_id, state, rating, color_label, reason) VALUES (?,?,?,?,?)"
        " ON CONFLICT(photo_id) DO UPDATE SET state=excluded.state, rating=excluded.rating,"
        " color_label=excluded.color_label, reason=excluded.reason,"
        " updated_at=datetime('now','localtime')",
        (photo_id, snapshot['state'], snapshot['rating'], snapshot['color_label'],
         snapshot.get('reason')),
    )


def apply_decisions(conn, project_id: int, photo_ids: list[int], state: str,
                    rating: int | None = None, label: str | None = None,
                    reason: str | None = None) -> int:
    changes = []
    for pid in dict.fromkeys(photo_ids):
        old = decision_snapshot(conn, pid)
        new = {
            "state": state, "rating": old['rating'] if rating is None else rating,
            "color_label": old['color_label'] if label is None else label,
            "reason": old['reason'] if reason is None else reason, "exists": True,
        }
        if old == new:
            continue
        _restore_decision(conn, pid, new)
        conn.execute(
            "INSERT INTO user_overrides(photo_id, old_state, new_state, reason) VALUES (?,?,?,?)",
            (pid, old['state'], new['state'], reason),
        )
        changes.append({"photo_id": pid, "old": old, "new": new})
    if changes:
        conn.execute("DELETE FROM undo_log WHERE project_id=? AND op_type='decision_redo'",
                     (project_id,))
        conn.execute(
            "INSERT INTO undo_log(project_id, op_type, payload_json) VALUES (?,?,?)",
            (project_id, 'decision', json.dumps({"changes": changes}, ensure_ascii=False)),
        )
    conn.commit()
    return len(changes)


def undo_last(conn, project_id: int) -> int:
    row = conn.execute(
        "SELECT id, payload_json FROM undo_log WHERE project_id=? AND op_type='decision'"
        " ORDER BY id DESC LIMIT 1", (project_id,),
    ).fetchone()
    if not row:
        return 0
    payload = json.loads(row['payload_json'])
    changes = payload.get('changes', [])
    for change in reversed(changes):
        # 旧日志缺少理由时，保留撤销前的理由，不伪造历史值。
        change['new'] = decision_snapshot(conn, change['photo_id'])
        old = change['old']
        if 'reason' not in old:
            old['reason'] = change['new']['reason']
        _restore_decision(conn, change['photo_id'], old)
    conn.execute("UPDATE undo_log SET op_type='decision_redo', payload_json=? WHERE id=?",
                 (json.dumps(payload, ensure_ascii=False), row['id']))
    conn.commit()
    return len(changes)


def redo_last(conn, project_id: int) -> int:
    row = conn.execute(
        "SELECT id, payload_json FROM undo_log WHERE project_id=? AND op_type='decision_redo'"
        " ORDER BY id ASC LIMIT 1", (project_id,),
    ).fetchone()
    if not row:
        return 0
    changes = json.loads(row['payload_json']).get('changes', [])
    for change in changes:
        _restore_decision(conn, change['photo_id'], change['new'])
    conn.execute("UPDATE undo_log SET op_type='decision' WHERE id=?", (row['id'],))
    conn.commit()
    return len(changes)


def next_unfinished_group(conn, project_id: int) -> dict | None:
    row = conn.execute(
        "SELECT g.id, g.type, g.name, g.start_ts, COUNT(m.photo_id) AS frames"
        " FROM groups g JOIN group_members m ON m.group_id = g.id"
        " LEFT JOIN decisions d ON d.photo_id = m.photo_id"
        " WHERE g.project_id = ? AND g.type != 'scene'"
        " AND COALESCE(d.state, 'pending') = 'pending'"
        " GROUP BY g.id ORDER BY g.start_ts LIMIT 1", (project_id,),
    ).fetchone()
    return dict(row) if row else None
