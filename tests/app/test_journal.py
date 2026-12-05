import csv
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy  # Load native modules before temporary sys.modules patches in UI tests.
import pandas
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import store
from app.nutrition import portion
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
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("CREATE TABLE scenes (id TEXT PRIMARY KEY, created_at, filename, mode, width, height, image)")
            db.execute("INSERT INTO scenes (id,mode) VALUES ('old', 'demo')")
        store.save(self.db, self.scene("fruit.png"))
        self.assertEqual(len(store.history(self.db)), 1)
        with self.assertRaises(ValueError):
            store.export(self.db, ["old"])
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM scenes").fetchone()[0], 2)

    def test_transaction_rollback(self):
        scene = self.scene("sample.png")
        scene["detections"][-1]["class_id"] = 5
        with self.assertRaises(sqlite3.IntegrityError):
            store.save(self.db, scene)
        self.assertEqual(store.history(self.db), [])

    def test_portion_persistence_edit_and_export(self):
        scene = self.scene("pear.png")
        scene["portion"] = portion({"pear": 150})
        store.save(self.db, scene)
        self.assertEqual(store.load(self.db, scene["id"])["portion"], scene["portion"])
        changed = portion({"pear": 200})
        store.update_portion(self.db, scene["id"], changed)
        loaded = store.load(self.db, scene["id"])
        self.assertEqual(loaded["portion"], changed)
        self.assertEqual(loaded["detections"], scene["detections"])
        self.assertEqual(changed["totals"]["kcal"], 114)
        row, = csv.DictReader(io.StringIO(store.export(self.db, [scene["id"]]).decode("utf-8-sig")), delimiter=";")
        self.assertEqual(json.loads(row["portion"]), changed)
        self.assertEqual(len(store.history(self.db)), 1)
        for grams in ({"pear": -1}, {"pear": float("nan")}, {"unknown": 50}):
            with self.assertRaises(ValueError):
                portion(grams)

    def test_history_search_class_and_order(self):
        first = self.scene("ГРУША.png")
        first["created_at"] = "2026-12-04T10:00:00+00:00"
        second = self.scene("empty.png", empty=True)
        second["created_at"] = "2026-12-05T10:00:00+00:00"
        for scene in (first, second):
            store.save(self.db, scene)
        self.assertEqual([r["id"] for r in store.history(self.db)], [second["id"], first["id"]])
        self.assertEqual([r["id"] for r in store.history(self.db, order="oldest")], [first["id"], second["id"]])
        self.assertEqual(len(store.history(self.db, search="груша", class_id=3)), 1)
        self.assertEqual(store.history(self.db, class_id=1), [])
        self.assertEqual(store.load(self.db, first["id"])["portion"], {})

    def test_mass_ui_save_and_edit_without_another_prediction(self):
        detector = Mock(return_value=[dict(class_id=3, class_name="pear", confidence=.87, xyxy=[2.,4.,15.,20.])])
        with patch.dict(os.environ, FRUITS_MODE="model", FRUITS_DB=str(self.db)), patch.dict(
            sys.modules, {"ml.detector": SimpleNamespace(predict=detector)}
        ), patch("app.voice.speak", side_effect=FileNotFoundError("Test audio disabled")):
            screen = self.ui()
            screen.file_uploader[0].upload("pear.png", self.raw, "image/png").run()
            self.assertFalse(screen.exception)
            self.assertEqual(screen.number_input[0].step, 10)
            self.assertEqual(screen.number_input[0].value, 0)
            screen.number_input[0].increment().run()
            self.assertEqual(screen.number_input[0].value, 10)
            screen.text_input[0].set_value('Мои груши; "ужин"').run()
            screen.number_input[0].set_value(150).run()
            screen.button[0].click().run()
            saved, = store.history(self.db)
            self.assertEqual(store.load(self.db, saved["id"])["portion"], portion({"pear": 150}))
            self.assertEqual(saved["filename"], 'Мои груши; _ужин_.png')
            exported, = csv.DictReader(io.StringIO(store.export(self.db, [saved["id"]]).decode("utf-8-sig")), delimiter=";")
            self.assertEqual(exported["filename"], saved["filename"])
            self.assertTrue(screen.button[0].disabled)
            screen.number_input[0].set_value(200).run()
            self.assertFalse(screen.button[0].disabled)
            screen.button[0].click().run()
            self.assertFalse(screen.exception)
            self.assertEqual(store.load(self.db, saved["id"])["portion"], portion({"pear": 200}))
            self.assertEqual(len(store.history(self.db)), 1)
            detector.assert_called_once()

    def ui(self):
        screen = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app/main.py"), default_timeout=15).run()
        self.assertFalse(screen.exception)
        return screen

    def test_model_empty_result_and_failure(self):
        detector = Mock(return_value=[])
        with patch.dict(os.environ, FRUITS_MODE="model", FRUITS_DB=str(self.db)), patch.dict(
            sys.modules, {"ml.detector": SimpleNamespace(predict=detector)}
        ), patch("app.voice.speak", side_effect=FileNotFoundError("Test audio disabled")):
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
