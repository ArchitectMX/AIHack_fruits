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
from app.scenes import SAMPLE, analyze, counts, preview, read_image, validate


class JournalTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "journal.sqlite3"
        self.raw = SAMPLE.read_bytes()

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
        first = analyze(self.raw, "а.png", "demo")
        other = analyze(self.raw, "б.png", "demo")
        for row in (first, other, first):
            store.save(self.db, row)
        self.assertEqual(len(store.history(self.db, "demo")), 2)
        self.assertEqual(store.history(self.db, "model"), [])
        loaded = store.load(self.db, first["id"])
        self.assertEqual(loaded["image"], self.raw)
        self.assertNotEqual(preview(loaded, True).tobytes(), preview(loaded, False).tobytes())
        exported, = json.loads(store.export(self.db, [first["id"]]))
        self.assertEqual(exported["filename"], "а.png")
        self.assertEqual(exported["mode"], "demo")
        self.assertNotIn("image", exported)
        self.assertEqual(exported["detections"], first["detections"])
        self.assertEqual(exported["counts"], counts(first["detections"]))

    def test_transaction_rollback(self):
        scene = analyze(self.raw, "sample.png", "demo")
        scene["detections"][-1]["class_id"] = 5
        with self.assertRaises(sqlite3.IntegrityError):
            store.save(self.db, scene)
        self.assertEqual(store.history(self.db, "demo"), [])

    def ui(self):
        screen = AppTest.from_file(str(SAMPLE.with_name("main.py")), default_timeout=15).run()
        self.assertFalse(screen.exception)
        return screen

    def test_demo_new_session(self):
        with patch.dict(os.environ, FRUITS_MODE="demo", FRUITS_DB=str(self.db)):
            screen = self.ui()
            screen.file_uploader[0].upload("сцена.png", self.raw, "image/png").run()
            self.assertEqual(screen.session_state.scene["filename"], "сцена.png")
            screen.button[0].click().run()
            self.assertTrue(screen.button[0].disabled)
            new = self.ui()
            new.segmented_control[0].set_value("Журнал").run()
            self.assertFalse(new.exception or new.error)
            self.assertIn("сцена.png", new.selectbox[0].options[0])
            self.assertEqual(len(new.get("download_button")), 1)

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
            saved, = store.history(self.db, "model")
            self.assertEqual(store.load(self.db, saved["id"])["counts"],
                             dict(apple=0, pear=0, orange=0, banana=0))
            detector.side_effect = FileNotFoundError("Нет весов")
            screen.file_uploader[0].upload("other.png", self.raw, "image/png").run()
            self.assertFalse(screen.exception)
            self.assertIn("Нет весов", screen.error[0].value)
            self.assertNotIn("scene", screen.session_state)
