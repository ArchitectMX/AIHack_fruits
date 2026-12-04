"""Describe detections in Russian and render speech locally, without seeing the photo."""
import io
import wave
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from threading import Lock

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/v5_6_ru.pt"
SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
_LOCK = Lock()
FORMS = {
    "apple": ("яблоко", "яблока", "яблок"),
    "banana": ("банан", "банана", "бананов"),
    "pear": ("груша", "груши", "груш"),
    "orange": ("апельсин", "апельсина", "апельсинов"),
    "total": ("фрукт", "фрукта", "фруктов"),
}
POSITIONS = (
    "слева вверху", "вверху", "справа вверху",
    "слева", "в центре", "справа",
    "слева внизу", "внизу", "справа внизу",
)


def number(n, kind):
    # Spell out the count so the voice uses the correct gender.
    small = ("ноль один два три четыре пять шесть семь восемь девять десять "
             "одиннадцать двенадцать тринадцать четырнадцать пятнадцать "
             "шестнадцать семнадцать восемнадцать девятнадцать").split()
    if n >= 1000:
        return str(n)
    words = []
    if n >= 100:
        words.append("сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()[n//100-1])
        n %= 100
    if n >= 20:
        words.append("двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()[n//10-2])
        n %= 10
    if kind == "apple":
        small[1] = "одно"
    elif kind == "pear":
        small[1:3] = ["одна", "две"]
    if n or not words:
        words.append(small[n])
    return " ".join(words)


def quantity(kind, n):
    one, few, many = FORMS[kind]
    ending = n % 10 if not 11 <= n % 100 <= 14 else 0
    noun = one if ending == 1 else few if 2 <= ending <= 4 else many
    return f"{number(n, kind)} {noun}"


def listing(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " и " + items[-1]


def describe(scene):
    objects = scene["detections"]
    if not objects:
        return "На фото не удалось распознать фрукты."
    zones = defaultdict(Counter)
    totals = Counter()
    for obj in objects:
        kind = obj["class_name"]
        x1, y1, x2, y2 = obj["xyxy"]
        col = min(2, int(1.5 * (x1 + x2) / scene["width"]))
        row = min(2, int(1.5 * (y1 + y2) / scene["height"]))
        zones[3 * row + col][kind] += 1
        totals[kind] += 1

    def items(group):
        return listing([quantity(k, group[k]) for k in FORMS if k in group])

    intro = "Всего " + quantity("total", len(objects)) + ". "
    # Avoid long lists of locations on crowded photos.
    if sum(map(len, zones.values())) > 5:
        return intro + items(totals).capitalize() + "."
    parts = [POSITIONS[pos] + " " + items(zones[pos]) for pos in sorted(zones)]
    if len(parts) == 1 and len(totals) == 1:
        return parts[0].capitalize() + "."
    return intro + ". ".join(part.capitalize() for part in parts) + "."


@lru_cache(maxsize=1)
def _model():
    with WEIGHTS.open("rb") as src:
        if file_digest(src, "sha256").hexdigest() != SHA256:
            raise ValueError("Не совпала контрольная сумма Silero.")
        src.seek(0)
        import torch
        return torch.package.PackageImporter(src).load_pickle("tts_models", "model")


@lru_cache(maxsize=32)
def speak(text):
    """Cache by narration, never by image, filename or user."""
    import torch

    with _LOCK, torch.no_grad():
        samples = _model().apply_tts(text=text, speaker="xenia", sample_rate=24000)
    if samples.numel() == 0 or not torch.isfinite(samples).all() or samples.abs().max() == 0:
        raise ValueError("Не удалось получить звук.")
    pcm = (samples.clamp(-1, 1) * 32767).numpy().astype("<i2")
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    return audio.getvalue()


def peaks(audio):
    """Waveform envelope for the seek bar."""
    import numpy as np

    with wave.open(io.BytesIO(audio), "rb") as wav:
        signal = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float)
    levels = [float(np.abs(part).max(initial=0)) for part in np.array_split(signal, 32)]
    maximum = max(levels) or 1
    return [round(100 * (v / maximum)**0.5) for v in levels]
