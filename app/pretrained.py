"""Local baseline while the team detector is being trained."""
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from app.scenes import FRUITS

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "yolo11n.pt"
SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


@lru_cache(maxsize=1)
def load_model():
    if not WEIGHTS.is_file():
        raise FileNotFoundError("Нет весов YOLO11n. Инструкция по загрузке есть в README.")
    with WEIGHTS.open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != SHA256:
            raise ValueError("Контрольная сумма весов YOLO11n не совпала.")
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    names = {name.lower(): idx for idx, name in model.names.items()}
    mapping = {names[name]: cid for cid, (name, _, _) in FRUITS.items() if name in names}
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
