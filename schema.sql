-- PhotoCull 数据模型 (SQLite, WAL)
-- 说明：与产品规格第十二节一致；photos.exif_json 为 MVP 实现扩展（分组/检测需要曝光三要素与焦距），
-- 仅新增列，不删减任何规格字段。

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    root_path     TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    settings_json TEXT
);

CREATE TABLE IF NOT EXISTS photos (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id          INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path                TEXT NOT NULL,
    pair_path           TEXT,
    file_hash           TEXT,
    size                INTEGER,
    mtime               REAL,
    camera_serial       TEXT,
    camera_label        TEXT,
    lens                TEXT,
    timestamp           REAL,
    timestamp_reliable  INTEGER NOT NULL DEFAULT 1,
    width               INTEGER,
    height              INTEGER,
    orientation         INTEGER,
    preview_cache_path  TEXT,
    status              TEXT NOT NULL DEFAULT 'indexed',
    camera_model        TEXT,
    lens_model          TEXT,
    lens_id             TEXT,
    lens_info_reliable  INTEGER NOT NULL DEFAULT 1,
    has_flash           INTEGER,
    flash_mode          INTEGER,
    flash_external      INTEGER,
    flash_info_reliable INTEGER NOT NULL DEFAULT 0,
    shoot_date          TEXT,
    exif_json           TEXT,                 -- 扩展：focal/exposure/f_number/iso 等原始值
    created_at          TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    UNIQUE (project_id, path)
);

CREATE INDEX IF NOT EXISTS idx_photos_project_ts ON photos(project_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_photos_serial     ON photos(project_id, camera_serial);

CREATE TABLE IF NOT EXISTS groups (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id      INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    type            TEXT NOT NULL CHECK (type IN ('scene','burst','delay','hdr','pano','focus_stack','manual')),
    parent_scene_id INTEGER REFERENCES groups(id) ON DELETE SET NULL,
    start_ts        REAL,
    end_ts          REAL,
    auto_generated  INTEGER NOT NULL DEFAULT 1,
    confidence      REAL,
    protected       INTEGER NOT NULL DEFAULT 0,
    user_confirmed  INTEGER NOT NULL DEFAULT 0 CHECK (user_confirmed IN (0,1)),
    name            TEXT
);

CREATE INDEX IF NOT EXISTS idx_groups_project_type ON groups(project_id, type);

CREATE TABLE IF NOT EXISTS group_members (
    group_id INTEGER NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (group_id, photo_id)
);

CREATE INDEX IF NOT EXISTS idx_members_photo ON group_members(photo_id);

CREATE TABLE IF NOT EXISTS decisions (
    photo_id    INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    state       TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending','keep','reject','maybe')),
    rating      INTEGER NOT NULL DEFAULT 0 CHECK (rating BETWEEN -1 AND 5),
    color_label TEXT,
    reason      TEXT,
    updated_at  TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS ai_scores (
    photo_id          INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    clarity           REAL,
    eye_state         TEXT,     -- open / closed / no_face / unavailable
    duplicate_of      INTEGER,
    af_state          TEXT,     -- hit_eye / miss / unavailable
    exposure_state    TEXT,     -- ok / highlight_clip / shadow_clip / both
    motion_blur_state TEXT,
    composition_json  TEXT,
    reason_json       TEXT,
    model_version     TEXT,
    updated_at        TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS user_overrides (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id   INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    old_state  TEXT,
    new_state  TEXT,
    reason     TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS undo_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id   INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    op_type      TEXT NOT NULL,
    payload_json TEXT,
    created_at   TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS manual_group_ops (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id   INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    op_type      TEXT NOT NULL,
    payload_json TEXT,
    created_at   TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS xmp_conflicts (
    photo_id       INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    existing_rating INTEGER,
    existing_label  TEXT,
    action          TEXT
);

CREATE TABLE IF NOT EXISTS people (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS face_clusters (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id      INTEGER REFERENCES people(id) ON DELETE SET NULL,
    photo_id       INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    bbox_json      TEXT,
    embedding_blob BLOB
);

CREATE INDEX IF NOT EXISTS idx_face_person_photo ON face_clusters(person_id, photo_id);

-- 命名记忆：保存已命名人物的中心向量，重聚类时按相似度自动回填姓名。
-- model_fingerprint 为生成向量的模型指纹；不同 backbone 的向量互不比较，
-- 升级前无指纹的旧记录保留为空串，不参与自动命名。
CREATE TABLE IF NOT EXISTS person_templates (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id        INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name              TEXT NOT NULL,
    model_fingerprint TEXT NOT NULL DEFAULT '',
    centroid_blob     BLOB NOT NULL,
    sample_count      INTEGER NOT NULL DEFAULT 0,
    updated_at        TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    UNIQUE(project_id, name, model_fingerprint)
);

-- 自动命名留痕：每批自动回填记一条，支持一键撤销最近一批。
CREATE TABLE IF NOT EXISTS person_name_history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    person_id     INTEGER NOT NULL,
    old_name      TEXT,
    new_name      TEXT NOT NULL,
    source        TEXT NOT NULL DEFAULT 'project',
    batch_id      TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE INDEX IF NOT EXISTS idx_name_history_batch
    ON person_name_history(project_id, batch_id);

-- 人脸扫描状态独立保存，区分“未扫描 / 无人脸 / 预览失败”，避免把无人脸当成未处理。
CREATE TABLE IF NOT EXISTS photo_face_status (
    photo_id      INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    state         TEXT NOT NULL,
    face_count    INTEGER NOT NULL DEFAULT 0,
    model_version TEXT,
    source_mtime  REAL,
    source_size   INTEGER,
    updated_at    TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS sources (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id      INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path            TEXT NOT NULL,
    source_type     TEXT,                 -- folder / card / drive
    camera_model    TEXT,
    camera_serial   TEXT,
    camera_label    TEXT,
    card_role       TEXT DEFAULT 'unknown' CHECK (card_role IN ('backup','split','overflow','multi_cam','unknown')),
    file_count      INTEGER,
    time_start      REAL,
    time_end        REAL,
    time_offset_sec INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS import_sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id      INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    created_at      TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    merge_strategy  TEXT,
    time_offset_json TEXT,
    rule_preset_json TEXT,
    precheck_json   TEXT
);

CREATE TABLE IF NOT EXISTS source_photo_map (
    photo_id       INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    source_id      INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    original_path  TEXT,
    is_duplicate_of INTEGER,
    PRIMARY KEY (photo_id, source_id)
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);
