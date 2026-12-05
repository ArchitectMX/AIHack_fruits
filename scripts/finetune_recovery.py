"""Conservative fine-tune from the original team checkpoint, never auto-deploy."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import argparse
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--name',default='yolo11n_recovery_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    args=p.parse_args()
    import torch
    from ultralytics import YOLO
    assert torch.backends.mps.is_available(), 'MPS unavailable'
    data=ROOT/'dataset/recovery_v5/data.yaml'
    weights=ROOT/'models/fruit-yolo11n-dfv16.pt'
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='ee9c28f3becb62f9cf9791b223076b01c5209e64e0dfe2ab4ef8b749e6061c44'
    run=ROOT/'runs/fruit'/args.name
    assert not run.exists()
    run.mkdir(parents=True)
    (run/'origin.json').write_text(json.dumps(dict(weights=str(weights),sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),data=str(data),dataset_summary=json.loads((data.parent/'summary.json').read_text()),purpose='Conservative pilot; evaluate regression before deployment'),indent=2))
    model=YOLO(str(weights))
    model.train(data=str(data),epochs=args.epochs,patience=8,imgsz=640,batch=8,
        device='mps',workers=0,amp=False,optimizer='AdamW',lr0=0.00003,lrf=0.1,
        cos_lr=True,warmup_bias_lr=0.00003,warmup_epochs=2,freeze=10,
        seed=42,deterministic=False,mosaic=0.5,close_mosaic=5,
        hsv_h=0.01,hsv_s=0.25,hsv_v=0.2,fliplr=0.5,
        save=True,save_period=5,plots=True,val=True,cache=False,
        project=str(run.parent),name=run.name,exist_ok=True)
    print('Finished:',run/'weights/best.pt',flush=True)
    print('Site remains on the original checkpoint. Evaluate before deployment.',flush=True)

if __name__=='__main__':main()
