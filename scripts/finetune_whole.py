"""Fine-tune the site checkpoint on reviewed balanced whole fruits."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=ROOT/'models/fruit-yolo11n-dfv16.pt')
    p.add_argument('--data',type=Path,default=ROOT/'dataset/whole_final_v6/data.yaml')
    p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='mps')
    p.add_argument('--name',default='yolo11n_whole_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--resume',type=Path,help='Resume an INTERRUPTED run from last.pt, not a finished stripped checkpoint')
    args=p.parse_args()
    import torch
    from ultralytics import YOLO
    if args.device=='mps' and not torch.backends.mps.is_available():
        raise SystemExit('MPS unavailable here: run from the Mac terminal with the project .venv.')
    weights=(args.resume or args.weights).resolve()
    if not weights.is_file(): raise SystemExit(f'Missing checkpoint: {weights}')
    if not args.data.is_file(): raise SystemExit(f'Missing dataset config: {args.data}. Prepare v6 with scripts/prepare_whole_final.py')
    captured=json.loads((args.data.parent/'start_config.json').read_text())
    if not args.resume and hashlib.sha256(weights.read_bytes()).hexdigest()!=captured['sha256']:
        raise SystemExit('Starting weights differ from the site checkpoint captured at dataset preparation')
    model=YOLO(str(weights))
    if model.names!={0:'apple',1:'banana',2:'pear',3:'orange'}: raise SystemExit(f'Wrong checkpoint classes: {model.names}')
    if args.resume:
        model.train(resume=True,device=args.device,workers=0)
        return
    # New optimizer and small learning rate; preserve the trained four-class head.
    # This is fine-tuning, not resume of the already completed 100-epoch run.
    source_sha=hashlib.sha256(weights.read_bytes()).hexdigest()
    import yaml
    dataset=yaml.safe_load(args.data.read_text())
    base=Path(dataset.get('path','.'))
    if not base.is_absolute(): base=(args.data.resolve().parent/base).resolve()
    dataset['path']=str(base)
    resolved=ROOT/'data/training-resolved.yaml'
    resolved.parent.mkdir(exist_ok=True)
    resolved.write_text(yaml.safe_dump(dataset))
    model.train(data=str(resolved),epochs=args.epochs,patience=10,
                imgsz=args.imgsz,batch=args.batch,device=args.device,workers=0,
                amp=False,optimizer='AdamW',lr0=0.00005,lrf=0.1,cos_lr=True,
                warmup_bias_lr=0.00005,warmup_epochs=2,seed=42,deterministic=False,
                close_mosaic=10 if args.epochs>10 else 0,
                hsv_h=0.01,hsv_s=0.35,hsv_v=0.25,fliplr=0.5,
                save=True,save_period=5,plots=True,val=True,cache=False,
                project=str(ROOT/'runs/fruit'),name=args.name,exist_ok=False)
    run=Path(model.trainer.save_dir)
    (run/'finetune_origin.json').write_text(json.dumps({'weights':str(weights),'sha256':source_sha,'data':str(args.data.resolve()),'notes':'confidence threshold not selected yet; see data config for validation split; no organizer data'},indent=2))
    best=run/'weights/best.pt'
    print('Finished. Best:',best)
    hard_val=args.data.parent/'hard-val.yaml'
    if hard_val.is_file():
        metrics=YOLO(str(best)).val(data=str(hard_val.resolve()),split='val',imgsz=args.imgsz,batch=args.batch,device=args.device,workers=0,conf=0.001,project=str(run),name='hard_val',plots=True)
        print('New hard-source val metrics:',metrics.results_dict)
    print('SHA256:',hashlib.sha256(best.read_bytes()).hexdigest())
    print('App config was not changed; evaluate held-out hard scenes before switching weights.')

if __name__=='__main__': main()
