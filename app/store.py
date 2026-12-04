"""One SQLite transaction per saved scene. Listing and export never read BLOBs."""
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.scenes import FRUITS, counts

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "journal.sqlite3"
FIELDS = "id, created_at, filename, mode, width, height"


@contextmanager
def connect(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS scenes (
                id TEXT PRIMARY KEY NOT NULL, created_at TEXT NOT NULL,
                filename TEXT NOT NULL, mode TEXT NOT NULL CHECK(mode IN ('demo','model')),
                width INTEGER NOT NULL, height INTEGER NOT NULL, image BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS detections (
                scene_id TEXT NOT NULL REFERENCES scenes(id), idx INTEGER NOT NULL,
                class_id INTEGER NOT NULL CHECK(class_id BETWEEN 1 AND 4),
                confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
                x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                PRIMARY KEY(scene_id, idx)
            );
        """)
        with db:
            yield db


def save(path, scene):
    with connect(path) as db:
        inserted = db.execute("""
            INSERT INTO scenes(id, created_at, filename, mode, width, height, image)
            VALUES (:id, :created_at, :filename, :mode, :width, :height, :image)
            ON CONFLICT(id) DO NOTHING
        """, {**scene, "created_at": datetime.now(timezone.utc).isoformat()})
        if inserted.rowcount:
            db.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?)", (
                (scene["id"], i, d["class_id"], d["confidence"], *d["xyxy"])
                for i, d in enumerate(scene["detections"])
            ))


def history(path, mode):
    with connect(path) as db:
        return [dict(row) for row in db.execute(
            f"SELECT {FIELDS} FROM scenes WHERE mode = ? ORDER BY created_at DESC", (mode,))]


def _load(db, scene_id, include_image):
    fields = FIELDS + (", image" if include_image else "")
    row = db.execute(f"SELECT {fields} FROM scenes WHERE id = ?", (scene_id,)).fetchone()
    if row is None:
        raise ValueError("Запись отсутствует. Обновите журнал.")
    detections = []
    for c, p, *box in db.execute("""
        SELECT class_id, confidence, x1, y1, x2, y2 FROM detections
        WHERE scene_id = ? ORDER BY idx
    """, (scene_id,)):
        detections.append(dict(class_id=c, class_name=FRUITS[c][0], confidence=p, xyxy=box))
    return dict(row, detections=detections, counts=counts(detections))


def load(path, scene_id):
    with connect(path) as db:
        return _load(db, scene_id, True)


def export(path, ids):
    with connect(path) as db:
        records = [_load(db, key, False) for key in ids]
    return json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False)
