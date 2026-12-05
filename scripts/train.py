"""Start a measured YOLO11 run with absolute dataset paths on Apple Silicon."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['n', 's'], default='n')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    import torch
    import yaml
    from ultralytics import YOLO

    if not torch.backends.mps.is_available():
        raise SystemExit('MPS unavailable. Run in the Mac terminal and check PyTorch before overnight training.')
    config = yaml.safe_load((ROOT / 'fruits.yaml').read_text())
    dataset_root = Path(config.get('path', '.'))
    if not dataset_root.is_absolute():
        dataset_root = (ROOT / dataset_root).resolve()
    for split in ('train', 'val'):
        split_path = Path(config[split])
        if not split_path.is_absolute():
            split_path = dataset_root / split_path
        images = split_path
        labels = dataset_root / 'labels' / images.name
        files = [p for p in images.glob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        if not files:
            raise SystemExit(f'No images in {images}')
        missing = [p.name for p in files if not (labels / (p.stem + '.txt')).is_file()]
        if missing:
            raise SystemExit(f'Missing annotations in {split}, including empty TXT for negatives: {missing[:10]}')
    config['path'] = str(dataset_root)
    config_path = dataset_root / 'training-absolute.yaml'
    config_path.write_text(yaml.safe_dump(config))
    YOLO(str(ROOT / f'weights/yolo11{args.model}.pt')).train(
        data=str(config_path), device='mps', imgsz=640, batch=args.batch,
        workers=0, amp=False, seed=42, epochs=args.epochs, patience=15,
        close_mosaic=10 if args.epochs > 10 else 0, save_period=10,
        project=str(ROOT / 'runs/fruit'), name=args.name,
    )


if __name__ == '__main__':
    main()
