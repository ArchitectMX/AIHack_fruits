"""Fine-tune the team's checkpoint on hard_v3. Run from any directory."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=ROOT/'runs/fruit/yolo11n_dfv16_4class/weights/best.pt')
    p.add_argument('--data',type=Path,default=ROOT/'dataset/balanced_v4/data.yaml')
    p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='mps')
    p.add_argument('--name',default='yolo11n_balanced_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--resume',type=Path,help='Resume an INTERRUPTED run from last.pt, not a finished stripped checkpoint')
    args=p.parse_args()
    import torch
    from ultralytics import YOLO
    if args.device=='mps' and not torch.backends.mps.is_available():
        raise SystemExit('MPS unavailable here: run from the Mac terminal with the project .venv.')
    weights=(args.resume or args.weights).resolve()
    if not weights.is_file(): raise SystemExit(f'Missing checkpoint: {weights}')
    if not args.data.is_file(): raise SystemExit('Prepare balanced_v4 first: scripts/build_balanced_v4.py')
    model=YOLO(str(weights))
    if model.names!={0:'apple',1:'banana',2:'pear',3:'orange'}: raise SystemExit(f'Wrong checkpoint classes: {model.names}')
    if args.resume:
        model.train(resume=True,device=args.device,workers=0)
        return
    # New optimizer and small learning rate; preserve the trained four-class head.
    # This is fine-tuning, not resume of the already completed 100-epoch run.
    source_sha=hashlib.sha256(weights.read_bytes()).hexdigest()
    model.train(data=str(args.data.resolve()),epochs=args.epochs,patience=10,
                imgsz=args.imgsz,batch=args.batch,device=args.device,workers=0,
                amp=False,optimizer='AdamW',lr0=0.0001,lrf=0.1,cos_lr=True,
                warmup_bias_lr=0.0001,warmup_epochs=2,seed=42,deterministic=False,
                close_mosaic=10 if args.epochs>10 else 0,
                hsv_h=0.01,hsv_s=0.35,hsv_v=0.25,fliplr=0.5,
                save=True,save_period=5,plots=True,val=True,cache=False,
                project=str(ROOT/'runs/fruit'),name=args.name,exist_ok=False)
    run=Path(model.trainer.save_dir)
    (run/'finetune_origin.json').write_text(json.dumps({'weights':str(weights),'sha256':source_sha,'data':str(args.data.resolve()),'notes':'confidence threshold not selected yet; see data config for validation split; no organizer data'},indent=2))
    best=run/'weights/best.pt'
    print('Finished. Best:',best)
    if args.data.resolve()==ROOT/'dataset/balanced_v4/data.yaml':
        import subprocess, sys
        subprocess.run([sys.executable,str(ROOT/'scripts/score_v3.py'),str(best)],check=True)
    hard_val=args.data.parent/'hard-val.yaml'
    if hard_val.is_file():
        metrics=YOLO(str(best)).val(data=str(hard_val.resolve()),split='val',imgsz=args.imgsz,batch=args.batch,device=args.device,workers=0,conf=0.001,project=str(run),name='hard_val',plots=True)
        print('New hard-source val metrics:',metrics.results_dict)
    print('SHA256:',hashlib.sha256(best.read_bytes()).hexdigest())
    print('App config was not changed; evaluate held-out hard scenes before switching weights.')

if __name__=='__main__': main()
