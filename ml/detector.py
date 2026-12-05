"""Adapter from the team's fine-tuned YOLO checkpoint to the app interface."""
from functools import lru_cache
from hashlib import file_digest
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.getenv("FRUITS_MODEL_CONFIG", ROOT / "ml/config.json"))


def model_name():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("model_name", "Модель команды")


@lru_cache(maxsize=1)
def load_model():
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Не найден конфиг модели: {CONFIG_PATH}")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    weights = Path(config["weights"])
    if not weights.is_absolute():
        weights = ROOT / weights
    if not weights.is_file():
        raise FileNotFoundError(
            f"Не найдены веса команды: {weights}. Скопируйте best.pt после обучения."
        )
    with weights.open("rb") as stream:
        actual_sha = file_digest(stream, "sha256").hexdigest()
    if actual_sha != config["sha256"]:
        raise ValueError(
            f"SHA-256 весов не совпал для {weights}. Обновите ml/config.json "
            "после выбора checkpoint."
        )

    from ultralytics import YOLO

    model = YOLO(str(weights))
    raw_names = model.names
    names = {int(idx): str(name).lower() for idx, name in raw_names.items()}
    expected = {0: "apple", 1: "banana", 2: "pear", 3: "orange"}
    if names != expected:
        raise ValueError(f"Неверный порядок классов в весах: {names}; ожидалось {expected}")
    return model, config


def predict(image):
    """Return detections with 1-based app IDs and pixel xyxy on the oriented image."""
    model, config = load_model()
    device = os.getenv("FRUITS_DEVICE", config.get("device", "cpu"))
    results = model.predict(
        image,
        imgsz=int(config.get("imgsz", 640)),
        conf=float(config.get("confidence_threshold", 0.25)),
        iou=float(config.get("nms_iou", 0.7)),
        max_det=int(config.get("max_det", 300)),
        device=device,
        verbose=False,
    )
    result, = results
    boxes = result.boxes.data
    if config.get("cross_class_nms", False) and len(boxes):
        from torchvision.ops import nms
        keep = nms(boxes[:, :4], boxes[:, 4], float(config.get("nms_iou", 0.7)))
        boxes = boxes[keep]
    output = []
    for x1, y1, x2, y2, confidence, raw_id in boxes.tolist():
        class_id = int(raw_id) + 1
        class_name = {1: "apple", 2: "banana", 3: "pear", 4: "orange"}[class_id]
        output.append({
            "class_id": class_id,
            "class_name": class_name,
            "confidence": float(confidence),
            "xyxy": [float(x1), float(y1), float(x2), float(y2)],
        })
    return output
