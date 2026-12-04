import csv
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from app import store
from app.scenes import analyze, counts, preview, read_image, validate


class JournalTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "journal.sqlite3"
        buf = io.BytesIO()
        Image.new("RGB", (60, 40)).save(buf, "PNG")
        self.raw = buf.getvalue()

    def scene(self, name, empty=False):
        objects = [] if empty else [dict(class_id=3, class_name="pear", confidence=.87, xyxy=[2.,4.,15.,20.])]
        with patch("app.pretrained.predict", return_value=objects):
            return analyze(self.raw, name, "pretrained")

    def test_jpeg_exif(self):
        im = Image.new("RGB", (60, 40))
        exif = im.getexif()
        exif[274] = 6
        buf = io.BytesIO()
        im.save(buf, "JPEG", exif=exif)
        self.assertEqual(read_image(buf.getvalue()).size, (40, 60))
        with self.assertRaises(ValueError):
            read_image(buf.getvalue()[:30])

    def test_bananas_and_invalid_boxes(self):
        banana = dict(class_id=2, class_name="banana", confidence=.9, xyxy=[1, 1, 5, 7])
        bunch = [banana, {**banana, "xyxy": [3, 4, 6, 8]}]
        self.assertEqual(counts(validate(bunch, 10, 10))["banana"], 2)
        for bad in ({"class_id": 0}, {"confidence": float("nan")}, {"class_name": "pear"},
                    {"xyxy": [1, 2, 1, 4]}, {"xyxy": [0, 0, 12, 5]}):
            with self.assertRaises(ValueError):
                validate([{**banana, **bad}], 10, 10)

    def test_persistence_and_selected_export(self):
        first = self.scene('груша;"1".png')
        other = self.scene("=evil.jpg", empty=True)
        omitted = self.scene("skip.png")
        for row in (first, other, first, omitted):
            store.save(self.db, row)
        self.assertEqual(len(store.history(self.db)), 3)
        loaded = store.load(self.db, first["id"])
        self.assertEqual(loaded["image"], self.raw)
        self.assertNotEqual(preview(loaded, True).tobytes(), preview(loaded, False).tobytes())
        data = store.export(self.db, [first["id"], other["id"]])
        exported, empty = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter=";")
        self.assertEqual(exported["filename"], first["filename"])
        self.assertEqual(exported["detector"], "YOLO11n-COCO")
        self.assertNotIn("image", exported)
        self.assertEqual(json.loads(exported["detections"]), first["detections"])
        self.assertEqual(exported["pear"], "1")
        self.assertEqual(empty["filename"], "'=evil.jpg")
        self.assertEqual(empty["total"], "0")
        self.assertEqual(empty["detections"], "[]")
        self.assertEqual(store.as_csv([first]), store.export(self.db, [first["id"]]))

    def test_legacy_demo_stays_hidden(self):
        with sqlite3.connect(self.db) as db:
            db.execute("CREATE TABLE scenes (id TEXT PRIMARY KEY, created_at, filename, mode, width, height, image)")
            db.execute("INSERT INTO scenes (id,mode) VALUES ('old', 'demo')")
        store.save(self.db, self.scene("fruit.png"))
        self.assertEqual(len(store.history(self.db)), 1)
        with self.assertRaises(ValueError):
            store.export(self.db, ["old"])
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM scenes").fetchone()[0], 2)

    def test_transaction_rollback(self):
        scene = self.scene("sample.png")
        scene["detections"][-1]["class_id"] = 5
        with self.assertRaises(sqlite3.IntegrityError):
            store.save(self.db, scene)
        self.assertEqual(store.history(self.db), [])

    def ui(self):
        screen = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app/main.py"), default_timeout=15).run()
        self.assertFalse(screen.exception)
        return screen

    def test_model_empty_result_and_failure(self):
        detector = Mock(return_value=[])
        with patch.dict(os.environ, FRUITS_MODE="model", FRUITS_DB=str(self.db)), patch.dict(
            sys.modules, {"ml.detector": SimpleNamespace(predict=detector)}
        ):
            screen = self.ui()
            screen.file_uploader[0].upload("empty.png", self.raw, "image/png").run()
            screen.button[0].click().run()
            detector.assert_called_once()
            self.assertEqual(detector.call_args.args[0].mode, "RGB")
            saved, = store.history(self.db)
            self.assertEqual(store.load(self.db, saved["id"])["counts"],
                             dict(apple=0, pear=0, orange=0, banana=0))
            detector.side_effect = FileNotFoundError("Нет весов")
            screen.file_uploader[0].upload("other.png", self.raw, "image/png").run()
            self.assertFalse(screen.exception)
            self.assertIn("Нет весов", screen.error[0].value)
            self.assertNotIn("result", screen.session_state)
