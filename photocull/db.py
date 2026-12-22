"""SQLite 连接与建表。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema.sql"

# 所有照片查询统一使用别名 p；显式机位名称与 EXIF 标识分开存储。
CAMERA_KEY_SQL = (
    "COALESCE('manual:' || NULLIF(p.camera_label, ''),"
    " NULLIF(p.camera_serial, ''), NULLIF(p.camera_model, ''), 'unknown')"
)


def camera_key(label, serial, model) -> str:
    return f"manual:{label}" if label else (serial or model or "unknown")


def connect(db_file: str | Path) -> sqlite3.Connection:
    db_file = Path(db_file)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    _migrate_person_templates(conn)
    for table in ("photos", "sources"):
        columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if "camera_label" not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN camera_label TEXT")
    photo_columns = {row["name"] for row in conn.execute("PRAGMA table_info(photos)")}
    if "flash_external" not in photo_columns:
        conn.execute("ALTER TABLE photos ADD COLUMN flash_external INTEGER")
    group_columns = {row["name"] for row in conn.execute("PRAGMA table_info(groups)")}
    if "user_confirmed" not in group_columns:
        conn.execute("ALTER TABLE groups ADD COLUMN user_confirmed INTEGER NOT NULL DEFAULT 0")
    conn.commit()
    return conn


def _migrate_person_templates(conn: sqlite3.Connection) -> None:
    """旧库升级：person_templates 增加模型指纹列，并放宽为同名多模型共存。

    旧记录写入空指纹桶，读取侧只认当前模型指纹，因此不会被自动命名复用。
    """
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(person_templates)")}
    if not columns or "model_fingerprint" in columns:
        return
    conn.execute("PRAGMA foreign_keys=OFF")
    try:
        conn.executescript(
            "ALTER TABLE person_templates RENAME TO person_templates_legacy;"
            "CREATE TABLE person_templates ("
            " id                INTEGER PRIMARY KEY AUTOINCREMENT,"
            " project_id        INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,"
            " name              TEXT NOT NULL,"
            " model_fingerprint TEXT NOT NULL DEFAULT '',"
            " centroid_blob     BLOB NOT NULL,"
            " sample_count      INTEGER NOT NULL DEFAULT 0,"
            " updated_at        TEXT NOT NULL DEFAULT (datetime('now','localtime')),"
            " UNIQUE(project_id, name, model_fingerprint));"
            "INSERT INTO person_templates"
            " (project_id, name, model_fingerprint, centroid_blob, sample_count, updated_at)"
            " SELECT project_id, name, '', centroid_blob, sample_count, updated_at"
            " FROM person_templates_legacy;"
            "DROP TABLE person_templates_legacy;"
        )
        conn.commit()
    finally:
        conn.execute("PRAGMA foreign_keys=ON")


def ensure_project(conn: sqlite3.Connection, name: str, root_path: str | Path) -> int:
    root_path = str(Path(root_path).resolve())
    row = conn.execute(
        "SELECT id FROM projects WHERE root_path = ?", (root_path,)
    ).fetchone()
    if row:
        return row["id"]
    cur = conn.execute(
        "INSERT INTO projects(name, root_path) VALUES (?, ?)", (name, root_path)
    )
    conn.commit()
    return cur.lastrowid


def get_setting(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO settings(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()
