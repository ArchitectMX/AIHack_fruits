"""Image input and the boundary between the UI and ml.detector."""
import io
import math
from datetime import datetime, timezone
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont, ImageOps, JpegImagePlugin, PngImagePlugin

# Order and IDs are the public 1-based IDs, not YOLO label IDs.
FRUITS = {
    1: ("apple", "Яблоки", "#B43A53"),
    2: ("banana", "Бананы", "#936400"),
    3: ("pear", "Груши", "#427447"),
    4: ("orange", "Апельсины", "#BD500D"),
}



def read_image(raw):
    if len(raw) > 20 * 1024**2:
        raise ValueError("Размер файла превышает 20 МБ.")
    # Use explicit decoders: Ultralytics patches Image.open with HEIF fallback,
    # which can try importing/installing HEIF on corrupt JPEG/PNG input.
    if raw.startswith(b"\xff\xd8"):
        decoder = JpegImagePlugin.JpegImageFile
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        decoder = PngImagePlugin.PngImageFile
    else:
        raise ValueError("Не удалось прочитать фото. Проверьте файл JPEG или PNG.")
    try:
        with decoder(io.BytesIO(raw)) as im:
            if im.width * im.height > 25_000_000:
                raise ValueError("Уменьшите разрешение до 25 мегапикселей.")
            if getattr(im, "is_animated", False):
                raise ValueError("Выберите статичное фото.")
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Не удалось прочитать фото. Проверьте файл JPEG или PNG.") from exc


def validate(predictions, width, height):
    def number(v):
        return type(v) in (int, float) and math.isfinite(v)

    if not isinstance(predictions, list):
        raise ValueError("Модель должна вернуть список объектов.")
    result = []
    for d in predictions:
        if not isinstance(d, dict):
            raise ValueError("Некорректный объект в ответе модели.")
        c, p, box = d.get("class_id"), d.get("confidence"), d.get("xyxy")
        if type(c) is not int or c not in FRUITS or d.get("class_name") != FRUITS[c][0]:
            raise ValueError("Модель вернула неизвестный класс. Проверьте ID от 1 до 4.")
        if not number(p) or not 0 <= p <= 1:
            raise ValueError("Некорректная уверенность модели.")
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(map(number, box)):
            raise ValueError("Некорректный формат рамки.")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Рамка вне границ фото или имеет нулевую площадь.")
        result.append(dict(class_id=c, class_name=FRUITS[c][0], confidence=p, xyxy=list(box)))
    return result


def analyze(raw, filename, mode):
    image = read_image(raw)
    if mode == "pretrained":
        from app.pretrained import predict
        detector = "YOLO11n-COCO"
    elif mode == "model":
        from importlib import import_module
        module = import_module("ml.detector")
        predict = module.predict
        name = getattr(module, "model_name", None)
        detector = name() if callable(name) else "ml.detector"
    else:
        raise ValueError("Неизвестный режим.")
    predictions = validate(predict(image), *image.size)
    return dict(id=uuid4().hex, filename=filename, mode="model", detector=detector,
                created_at=datetime.now(timezone.utc).isoformat(), width=image.width,
                height=image.height, image=raw, detections=predictions)


def counts(detections):
    result = {name: 0 for name, _, _ in FRUITS.values()}
    for d in detections:
        result[d["class_name"]] += 1
    return result


def preview(scene, show_boxes):
    im = read_image(scene["image"])
    im.thumbnail((1400, 940))
    if not show_boxes:
        return im
    draw = ImageDraw.Draw(im)
    size = max(12, round(max(im.size) / 39))
    font = ImageFont.load_default(size=size)
    for d in scene["detections"]:
        name, _, color = FRUITS[d["class_id"]]
        box = [min(dim-1, round(v*dim/full)) for v, dim, full in zip(
            d["xyxy"], im.size*2, (scene["width"], scene["height"])*2)]
        draw.rectangle(box, outline=color, width=max(2, size//6))
        label = f"{name}  {d['confidence']:.0%}"
        w, h = round(draw.textlength(label, font))+size, round(size*1.55)
        x, y = max(0, min(box[0], im.width-w)), max(0, box[1]-h+1)
        draw.rounded_rectangle((x, y, x+w, y+h), radius=size//4, fill=color)
        draw.text((x+w/2, y+h/2), label, font=font, fill="white", anchor="mm")
    return im
