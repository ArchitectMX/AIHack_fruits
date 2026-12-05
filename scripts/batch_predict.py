"""Frozen local inference for a directory of organizer images; no training or tuning."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.scenes import counts, read_image, validate
from ml.detector import CONFIG_PATH, load_model, predict

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('images', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--freeze', type=Path, default=ROOT/'submission/freeze.json')
    args = p.parse_args()
    model, config = load_model()
    frozen = json.loads(args.freeze.read_text())
    if config != frozen['model_config']:
        raise SystemExit('Config differs from frozen submission. Do not tune on organizer data.')
    if os.getenv('FRUITS_DEVICE', config['device']) != config['device']:
        raise SystemExit('Device override differs from frozen submission.')
    for name, expected in frozen['pipeline_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Pipeline differs from frozen submission: {name}')
    if args.output.exists():
        raise SystemExit('Output already exists; choose a new output directory.')
    files = sorted(x for x in args.images.rglob('*') if x.suffix.lower() in {'.jpg','.jpeg','.png'})
    if not files:
        raise SystemExit('No JPEG/PNG files found.')
    args.output.mkdir(parents=True)
    rows, errors = [], []
    for i, file in enumerate(files):
        relative = file.relative_to(args.images).as_posix()
        try:
            raw = file.read_bytes(); image = read_image(raw)
            detections = validate(predict(image), *image.size)
            rows.append(dict(filename=relative, width=image.width, height=image.height,
                             sha256=hashlib.sha256(raw).hexdigest(), detections=detections,
                             counts=counts(detections)))
        except Exception as exc:
            errors.append(dict(filename=relative, error=f'{type(exc).__name__}: {exc}'))
        print(f'{i+1}/{len(files)} {relative}', flush=True)
    (args.output/'predictions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False))
    (args.output/'run.json').write_text(json.dumps(dict(created_at=datetime.now(timezone.utc).isoformat(),
        model_config=config, input_files=len(files), successful=len(rows), errors=errors,
        format='Internal JSON: app IDs 1..4; xyxy pixels after EXIF; includes empty detections. Organizer schema not confirmed.'),ensure_ascii=False,indent=2))
    if errors:
        raise SystemExit('Incomplete run: see run.json. Errors are not zero detections.')

if __name__ == '__main__': main()
