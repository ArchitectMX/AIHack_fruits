"""Fixed operating point, greedy one-to-one matching in original normalized coordinates."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
import torch
from PIL import Image
root=Path(__file__).resolve().parents[1]
data=root/'dataset/hard_v3'
weights=Path(sys.argv[1]) if len(sys.argv)>1 else root/'runs/fruit/yolo11n_dfv16_4class/weights/best.pt'
model=YOLO(str(weights))
stats=np.zeros((4,4),int)
files=sorted((data/'images/val').glob('*.jpg'))
for p in files:
    gt=np.loadtxt(data/'labels/val'/(p.stem+'.txt'),ndmin=2)
    with Image.open(p) as im:
        pred=model.predict(im.convert('RGB'),imgsz=640,device='cpu',conf=.25,iou=.7,verbose=False)[0].boxes
    for k in range(4):
        a=gt[gt[:,0]==k,1:]
        b=pred.xyxyn[pred.cls==k]
        mat=box_iou(b,torch.tensor(np.column_stack((a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2)))).numpy()
        hits=0
        for row in mat:
            if row.size and row.max()>=.5:
                hits+=1
                mat[:,row.argmax()]=-1
        stats[k]+=[hits,len(b),len(a),abs(len(b)-len(a))]
sha=hashlib.sha256(weights.read_bytes()).hexdigest()
report=dict(sha256=sha,images=len(files),imgsz=640,confidence=.25,match_iou=.5,nms_iou=.7,classes={})
for k,(tp,n,g,err) in enumerate(stats.tolist()):
    report['classes'][model.names[k]]=dict(tp=tp,predictions=n,labels=g,F1=2*tp/max(n+g,1),MAE=err/len(files))
report['macro_f1']=float(np.mean([v['F1'] for v in report['classes'].values()]))
report['mae']=stats[:,3].sum()/(4*len(files))
(data/f'score-{sha[:12]}.json').write_text(json.dumps(report,indent=2))
print(report)
