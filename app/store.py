"""One SQLite transaction per saved scene. Listing and export never read BLOBs."""
import csv
import io
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from app.scenes import FRUITS, counts

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "journal.sqlite3"
FIELDS = "id, created_at, filename, mode, width, height, detector, portion"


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
                width INTEGER NOT NULL, height INTEGER NOT NULL, image BLOB NOT NULL,
                detector TEXT NOT NULL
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
            if "detector" not in {r["name"] for r in db.execute("PRAGMA table_info(scenes)")}:
                db.execute("ALTER TABLE scenes ADD COLUMN detector TEXT NOT NULL DEFAULT 'unknown'")
            if "portion" not in {r["name"] for r in db.execute("PRAGMA table_info(scenes)")}:
                db.execute("ALTER TABLE scenes ADD COLUMN portion TEXT NOT NULL DEFAULT '{}'")
            yield db


def save(path, scene):
    with connect(path) as db:
        inserted = db.execute("""
            INSERT INTO scenes(id, created_at, filename, mode, width, height, image, detector, portion)
            VALUES (:id, :created_at, :filename, :mode, :width, :height, :image, :detector, :portion)
            ON CONFLICT(id) DO NOTHING
        """, dict(scene, portion=json.dumps(scene.get("portion", {}), allow_nan=False)))
        if inserted.rowcount:
            db.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?)", (
                (scene["id"], i, d["class_id"], d["confidence"], *d["xyxy"])
                for i, d in enumerate(scene["detections"])
            ))


def update_portion(path, key, portion, filename=None):
    with connect(path) as db:
        updated = db.execute("UPDATE scenes SET portion = ?, filename = COALESCE(?, filename) WHERE id = ? AND mode = 'model'",
                             (json.dumps(portion, allow_nan=False), filename, key))
        if not updated.rowcount:
            raise ValueError("Запись отсутствует.")


def history(path, search="", class_id=None, order="newest"):
    ordering = "ASC" if order == "oldest" else "DESC"
    with connect(path) as db:
        return [dict(row) for row in db.execute(
            f"""SELECT {FIELDS} FROM scenes WHERE mode = 'model'
            AND (? IS NULL OR EXISTS (SELECT 1 FROM detections
                 WHERE scene_id = scenes.id AND class_id = ?))
            ORDER BY created_at {ordering}, id {ordering}""", (class_id, class_id))
                if search.casefold() in row["filename"].casefold()]


def _load(db, scene_id, include_image):
    fields = FIELDS + (", image" if include_image else "")
    row = db.execute(f"SELECT {fields} FROM scenes WHERE mode = 'model' AND id = ?", (scene_id,)).fetchone()
    if row is None:
        raise ValueError("Запись отсутствует. Обновите журнал.")
    detections = []
    for c, p, *box in db.execute("""
        SELECT class_id, confidence, x1, y1, x2, y2 FROM detections
        WHERE scene_id = ? ORDER BY idx
    """, (scene_id,)):
        detections.append(dict(class_id=c, class_name=FRUITS[c][0], confidence=p, xyxy=box))
    result = dict(row, detections=detections, counts=counts(detections))
    result["portion"] = json.loads(result["portion"])
    return result


def load(path, scene_id):
    with connect(path) as db:
        return _load(db, scene_id, True)


def as_csv(records):
    out = io.StringIO(newline="")
    writer = csv.writer(out, delimiter=";")
    writer.writerow(["id", "created_at", "filename", "width", "height", "detector",
                     "total", "apple", "banana", "pear", "orange", "detections", "portion"])
    for record in records:
        objects = record["detections"]
        name = record["filename"]
        # Do not let spreadsheets evaluate untrusted filenames as formulas.
        if name.lstrip().startswith(("=", "+", "-", "@")) or name.startswith(("\t", "\r", "\n")):
            name = "'" + name
        writer.writerow([record["id"], record["created_at"], name, record["width"],
                         record["height"], record["detector"], len(objects),
                         *counts(objects).values(), json.dumps(objects, allow_nan=False),
                         json.dumps(record.get("portion", {}), allow_nan=False)])
    return out.getvalue().encode("utf-8-sig")


def export(path, ids):
    with connect(path) as db:
        return as_csv(_load(db, key, False) for key in ids)
