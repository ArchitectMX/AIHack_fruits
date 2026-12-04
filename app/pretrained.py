"""Local baseline while the team detector is being trained."""
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from app.scenes import FRUITS

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "yolov8m-oiv7.pt"
SHA256 = "21ffa3718c577ac23e708e4c0544c49a20682efa03914d5f816166b54e8fd3fe"


@lru_cache(maxsize=1)
def load_model():
    if not WEIGHTS.is_file():
        raise FileNotFoundError("Нет весов YOLOv8m. Инструкция по загрузке есть в README.")
    with WEIGHTS.open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != SHA256:
            raise ValueError("Контрольная сумма весов YOLOv8m не совпала.")
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    names = {name.lower(): idx for idx, name in model.names.items()}
    mapping = {names[name]: cid for cid, (name, _, _) in FRUITS.items()}
    return model, mapping


def predict(image):
    model, mapping = load_model()
    result, = model.predict(image, classes=list(mapping), conf=0.25, imgsz=640,
                            device="cpu", verbose=False)
    output = []
    for x1, y1, x2, y2, score, raw_id in result.boxes.data.tolist():
        cid = mapping[int(raw_id)]
        output.append(dict(class_id=cid, class_name=FRUITS[cid][0], confidence=score,
                           xyxy=[x1, y1, x2, y2]))
    return output
