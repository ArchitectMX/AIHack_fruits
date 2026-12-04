import unittest

from app.voice import describe, quantity


class VoiceTest(unittest.TestCase):
    def test_russian_quantities(self):
        for kind, count, expected in (
            ("apple", 21, "двадцать одно яблоко"),
            ("pear", 2, "две груши"),
            ("banana", 14, "четырнадцать бананов"),
            ("orange", 122, "сто двадцать два апельсина"),
        ):
            with self.subTest(kind=kind, count=count):
                self.assertEqual(quantity(kind, count), expected)

    def test_locations_follow_the_detections(self):
        apple = {"class_name": "apple", "xyxy": [1, 40, 20, 54]}
        pear = {"class_name": "pear", "xyxy": [71, 40, 99, 60]}
        scene = {"width": 100, "height": 100, "detections": [pear, apple, apple]}
        self.assertEqual(describe(scene), "Всего три фрукта. Слева два яблока. Справа одна груша.")
        scene["detections"] = []
        self.assertEqual(describe(scene), "На фото не удалось распознать фрукты.")

    def test_crowded_scene_is_summarized(self):
        detections = [
            {"class_name": "orange", "xyxy": [x, y, x + 5, y + 5]}
            for x in (4, 38, 72) for y in (4, 38, 72)
        ]
        scene = {"width": 100, "height": 100, "detections": detections}
        self.assertEqual(describe(scene), "Всего девять фруктов. Девять апельсинов.")
