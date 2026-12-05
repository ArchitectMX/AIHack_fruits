import sys,json,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from app.scenes import read_image
from ml.detector import load_model
model,config=load_model()
import argparse
parser=argparse.ArgumentParser(description='Compare inference settings on a labeled development set; this consumes it for selection.')
parser.add_argument('--data',type=Path,required=True,help='Root with images/test and labels/test')
args=parser.parse_args()
root=args.data
files=sorted((root/'images/test').glob('*.jpg'))
images=[read_image(p.read_bytes()) for p in files]
gts=[]
for p,im in zip(files,images):
 rows=[]
 for l in (root/'labels/test'/f'{p.stem}.txt').read_text().splitlines():
  k,cx,cy,w,h=map(float,l.split()); rows.append([int(k),(cx-w/2)*im.width,(cy-h/2)*im.height,(cx+w/2)*im.width,(cy+h/2)*im.height])
 gts.append(rows)
def score(preds,threshold,agnostic=False):
 stats=np.zeros((4,4),int);negfp=0; exact=0
 for gt,raw in zip(gts,preds):
  raw=raw[raw[:,4]>=threshold]
  if agnostic:
   kept=[]
   for row in sorted(raw,key=lambda r:-r[4]):
    good=True
    for other in kept:
     inter=np.maximum(0,np.minimum(row[2:4],other[2:4])-np.maximum(row[:2],other[:2])).prod()
     union=(row[2]-row[0])*(row[3]-row[1])+(other[2]-other[0])*(other[3]-other[1])-inter
     if inter/max(union,1e-9)>.7:good=False;break
    if good:kept.append(row)
   raw=np.array(kept).reshape(-1,6)
  if not gt:negfp+=len(raw)
  ok=True
  for k in range(4):
   a=[r[1:] for r in gt if r[0]==k];b=sorted([r for r in raw if int(r[5])==k],key=lambda r:-r[4]);matched=set();tp=0
   for row in b:
    best=(-1,0)
    for j,box in enumerate(a):
     if j in matched:continue
     inter=np.maximum(0,np.minimum(row[2:4],box[2:4])-np.maximum(row[:2],box[:2])).prod()
     union=(row[2]-row[0])*(row[3]-row[1])+(box[2]-box[0])*(box[3]-box[1])-inter
     iou=inter/max(union,1e-9)
     if iou>best[1]:best=(j,iou)
    if best[1]>=.5:matched.add(best[0]);tp+=1
   stats[k]+=[tp,len(b)-tp,len(a)-tp,abs(len(b)-len(a))]
   ok=ok and len(b)==len(a)
  exact+=ok
 fs=[2*t/(2*t+fp+fn) if 2*t+fp+fn else 0 for t,fp,fn,e in stats]
 return dict(macro_f1=float(np.mean(fs)),class_f1=fs,stats=stats.tolist(),mae=float(stats[:,3].sum()/(4*len(files))),negative_fp=negfp,exact_counts=exact)
allreports=[]
for size,aug in [(640,False),(960,False),(640,True)]:
 start=time.time();preds=[]
 for i,im in enumerate(images):
  r=model.predict(im,imgsz=size,conf=.05,iou=.7,max_det=300,device='cpu',augment=aug,verbose=False)[0]
  preds.append(r.boxes.data.cpu().numpy())
  if i%40==0:print(size,aug,i,flush=True)
 # Predictions remain in memory; no photos are copied.
 for th in [.25,.35,.45,.55]:
  for ag in [False,True]:
   result=dict(imgsz=size,augment=aug,threshold=th,agnostic_nms=ag,seconds=time.time()-start,**score(preds,th,ag));allreports.append(result)
 print(json.dumps(sorted(allreports,key=lambda r:-r['macro_f1'])[:3]),flush=True)
Path('reports/inference-experiment-timur.json').write_text(json.dumps(dict(model_config=config,images=len(files),notes='Development selection on the previously reported test set; no longer an independent test of selected settings. Labels partly AI-generated. No retraining.',variants=allreports),indent=2))
