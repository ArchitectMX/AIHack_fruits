"""Build the four-class training set from DFV16 and team photos."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {"apple": 0, "banana": 1, "pear": 2, "orange": 3}
DFV_CLASS_MAP = {0: 0, 1: 0, 3: 1, 10: 3, 11: 2}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_line(line: str, class_count: int, where: str) -> None:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 YOLO fields in {where}: {line!r}")
    class_id, *coords = parts
    if not class_id.isdigit() or not (0 <= int(class_id) < class_count):
        raise ValueError(f"Unknown class id in {where}: {class_id}")
    x, y, width, height = (float(value) for value in coords)
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError(f"Non-finite box in {where}")
    if (width <= 0 or height <= 0 or x - width / 2 < -1e-5 or y - height / 2 < -1e-5
            or x + width / 2 > 1.00001 or y + height / 2 > 1.00001):
        raise ValueError(f"Out-of-bounds box in {where}: {line!r}")


def canonical_image(source: Path, target: Path) -> tuple[int, int, str]:
    with Image.open(source) as image:
        width, height = image.size
        orientation = image.getexif().get(274, 1)
        if orientation not in (0, 1):
            raise ValueError(f"Apply EXIF orientation before preparing labels: {source} (orientation={orientation})")
        if orientation == 0:
            image.convert("RGB").save(target, quality=95, optimize=True)
            digest = sha256(target)
        else:
            checksum = hashlib.sha256()
            with source.open("rb") as src, target.open("wb") as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    dst.write(chunk)
                    checksum.update(chunk)
            digest = checksum.hexdigest()
    return width, height, digest


def add_sample(output: Path, split: str, source_prefix: str, image_path: Path,
               lines: list[str], source: str, source_split: str, series_id: str,
               manifest: list[dict]) -> None:
    filename = f"{source_prefix}__{image_path.stem}{image_path.suffix.lower()}"
    image_target = output / "images" / split / filename
    label_target = output / "labels" / split / f"{Path(filename).stem}.txt"
    width, height, image_hash = canonical_image(image_path, image_target)
    label_target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    manifest.append({
        "filename": filename, "split": split, "source": source,
        "source_split": source_split, "series_id": series_id,
        "width": width, "height": height, "objects": len(lines),
        "sha256": image_hash,
    })


def find_dfv_root(root: Path) -> Path:
    candidates = [root, root / "01_YOLO_Detection"]
    for candidate in candidates:
        if (candidate / "train/images").is_dir() and (candidate / "train/labels").is_dir():
            return candidate
    raise SystemExit(f"Could not find DFV16 YOLO train/images and train/labels under {root}")


def own_records(root: Path) -> list[tuple[str, Path, Path, str]]:
    images_root, labels_root = root / "images", root / "labels"
    if not images_root.is_dir() or not labels_root.is_dir():
        raise SystemExit(f"Invalid team annotation directory: {root}")
    inventory = {}
    inventory_path = root / "inventory.csv"
    if inventory_path.is_file():
        with inventory_path.open(newline="", encoding="utf-8-sig") as stream:
            inventory = {row["filename"]: row for row in csv.DictReader(stream) if row.get("filename")}

    records: list[tuple[str, Path, Path, str]] = []
    nested = any((images_root / split).is_dir() for split in ("train", "val", "test"))
    if nested:
        for split in ("train", "val", "test"):
            image_dir, label_dir = images_root / split, labels_root / split
            if image_dir.is_dir():
                for image in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
                    meta = inventory.get(image.name, {})
                    records.append((split, image, label_dir / f"{image.stem}.txt",
                                    meta.get("series_id") or f"{split}_{image.stem}"))
    else:
        images = sorted(p for p in images_root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        for image in images:
            meta = inventory.get(image.name, {})
            assigned = (meta.get("split") or "train").strip().lower()
            split = assigned if assigned in {"train", "val", "test"} else "train"
            series = (meta.get("series_id") or f"{split}_{image.stem}").strip()
            records.append((split, image, labels_root / f"{image.stem}.txt", series))

    split_by_series: dict[str, str] = {}
    for split, image, _label, series in records:
        previous = split_by_series.setdefault(series, split)
        if previous != split:
            raise SystemExit(f"Team photo series {series!r} crosses {previous} and {split}: {image.name}")
    if not records:
        raise SystemExit(f"No team images found in {images_root}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own-root", type=Path, default=Path.home() / "Desktop/fruit_annotations_all_106")
    parser.add_argument("--dfv-root", type=Path, default=ROOT / "dataset/sources/dfv16/01_YOLO_Detection")
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/final")
    parser.add_argument("--force", action="store_true", help="Replace an existing output dataset")
    args = parser.parse_args()
    own_root, dfv_root, output = args.own_root.resolve(), find_dfv_root(args.dfv_root.resolve()), args.output.resolve()
    expected_output = (ROOT / "dataset/final").resolve()
    if output != expected_output:
        raise SystemExit(f"Output is fixed to {expected_output}; refusing to replace another folder.")
    if output.exists() and not args.force:
        raise SystemExit(f"Output exists: {output}. Pass --force to rebuild.")

    temporary = output.with_name(output.name + ".building")
    if temporary.exists():
        if not args.force:
            raise SystemExit(f"Temporary build directory exists: {temporary}")
        shutil.rmtree(temporary)
    for split in ("train", "val", "test"):
        (temporary / "images" / split).mkdir(parents=True, exist_ok=True)
        (temporary / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    team_counts: dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}
    for split, image_path, label_path, series_id in own_records(own_root):
        if split not in team_counts:
            raise SystemExit(f"Unsupported team split: {split}")
        if not label_path.is_file():
            raise SystemExit(f"Missing team annotation: {label_path}")
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        for line in lines:
            validate_line(line, 4, str(label_path))
            team_counts[split][int(line.split()[0])] += 1
        add_sample(temporary, split, "team", image_path, lines,
                   "team fruit_annotations_all_106", split, series_id, manifest)

    source_split_names = {"train": "train", "val": "val", "test": "test"}
    external_counts: dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}
    for source_split, split in source_split_names.items():
        image_dir, label_dir = dfv_root / source_split / "images", dfv_root / source_split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise SystemExit(f"Missing DFV16 split folders: {image_dir} and {label_dir}")
        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise SystemExit(f"No DFV16 images in {image_dir}")
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise SystemExit(f"Missing DFV16 annotation: {label_path}")
            lines = []
            for line in label_path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line:
                    continue
                validate_line(line, 16, str(label_path))
                source_class = int(line.split()[0])
                if source_class in DFV_CLASS_MAP:
                    mapped = DFV_CLASS_MAP[source_class]
                    converted = f"{mapped} " + " ".join(line.split()[1:])
                    validate_line(converted, 4, str(label_path))
                    lines.append(converted)
                    external_counts[split][mapped] += 1
            add_sample(temporary, split, "dfv16", image_path, lines,
                       "Duhok-FruitVeg16 CC BY 4.0", source_split,
                       f"dfv16_{source_split}_{image_path.stem}", manifest)

    seen_hashes: dict[str, tuple[str, str]] = {}
    duplicates = 0
    for row in manifest:
        previous = seen_hashes.get(row["sha256"])
        if previous and previous[0] != row["split"]:
            raise SystemExit(f"Exact image leakage across splits: {previous[1]} and {row['filename']}")
        duplicates += bool(previous)
        seen_hashes[row["sha256"]] = (row["split"], row["filename"])

    with (temporary / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    totals: dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}
    for row in manifest:
        labels = (temporary / "labels" / row["split"] / f"{Path(row['filename']).stem}.txt").read_text().splitlines()
        for line in labels:
            totals[row["split"]][int(line.split()[0])] += 1
    names = list(CLASSES)
    summary = {
        "classes": CLASSES,
        "images_per_split": dict(Counter(row["split"] for row in manifest)),
        "boxes_per_split": {split: {names[class_id]: count for class_id, count in counts.items()}
                            for split, counts in totals.items()},
        "team_boxes_per_split": {split: {names[class_id]: count for class_id, count in counts.items()}
                                 for split, counts in team_counts.items()},
        "external_dfv16_boxes_per_split": {split: {names[class_id]: count for class_id, count in counts.items()}
                                            for split, counts in external_counts.items()},
        "team_images_per_split": {split: sum(row["source"].startswith("team") and row["split"] == split for row in manifest)
                                  for split in ("train", "val", "test")},
        "empty_target_images_per_split": {split: sum(row["split"] == split and row["objects"] == 0 for row in manifest)
                                           for split in ("train", "val", "test")},
        "exact_duplicate_hashes": int(duplicates),
    }
    (temporary / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (temporary / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        "  0: apple\n  1: banana\n  2: pear\n  3: orange\n", encoding="utf-8")

    if output.exists():
        for filename in ("README.md", "DFV16-LICENSE.txt", "CITATION.cff"):
            preserved = output / filename
            if preserved.is_file():
                shutil.copy2(preserved, temporary / filename)
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Dataset written to {output}")


if __name__ == "__main__":
    main()
