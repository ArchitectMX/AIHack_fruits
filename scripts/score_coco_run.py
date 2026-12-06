"""Score a frozen batch run against COCO labels without tuning or training."""
import argparse,json,sys,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from ultralytics.utils.metrics import box_iou,ap_per_class
from ultralytics.engine.validator import BaseValidator
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.scenes import read_image
from ml.detector import load_model
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
d=json.loads(a.annotations.read_text());run=json.loads((a.run/'run.json').read_text());preds=json.loads((a.run/'predictions.json').read_text());assert not run['errors']
cats={c['id']:c['name'] for c in d['categories']};assert cats=={1:'apple',2:'banana',3:'pear',4:'orange'}
byname={Path(r['filename']).name:r for r in preds};gt=defaultdict(list)
for r in d['annotations']:gt[r['image_id']].append(r)
model,config=load_model();assert config==run['model_config']
validator=SimpleNamespace(iouv=torch.linspace(.5,.95,10))
groups=defaultdict(list);counts_rows=[]
for i,im in enumerate(d['images']):
 row=byname[Path(im['file_name']).name];img=read_image((a.annotations.parent/im['file_name']).read_bytes());assert img.size==(im['width'],im['height'])
 g=gt[im['id']];boxes=torch.tensor([[x,y,x+w,y+h] for z in g for x,y,w,h in [z['bbox']]],dtype=torch.float32).reshape(-1,4);tc=torch.tensor([z['category_id']-1 for z in g])
 # Working-point matching: confidence ordered, class-aware, one GT per detection.
 ds=sorted(row['detections'],key=lambda x:-x['confidence']);stat=np.zeros((4,4),int)
 for k in range(4):
  bb=[z['xyxy'] for z in ds if z['class_id']==k+1];gb=boxes[tc==k];mat=box_iou(torch.tensor(bb).reshape(-1,4),gb).numpy();used=set();tp=0
  for rr in mat:
   choices=[(float(v),j) for j,v in enumerate(rr) if j not in used]
   if choices:
    val,j=max(choices)
    if val>=.5:used.add(j);tp+=1
  stat[k]=[tp,len(bb)-tp,len(gb)-tp,abs(len(bb)-len(gb))]
 low=model.predict(img,imgsz=config['imgsz'],conf=.001,iou=config['nms_iou'],max_det=config['max_det'],device=config['device'],verbose=False)[0].boxes.data.cpu()
 tp=BaseValidator.match_predictions(validator,low[:,5],tc,box_iou(boxes,low[:,:4])).numpy()
 item=(stat,tp,low[:,4].numpy(),low[:,5].numpy(),tc.numpy())
 groups['all'].append(item);groups['augmented' if 'parent_image_id' in im else 'original'].append(item)
 groups['source: '+im.get('dataset','unknown')].append(item)
 counts_rows.append(dict(filename=row['filename'],ground_truth=dict(Counter(cats[z['category_id']] for z in g)),predicted=row['counts']))
 if i%50==0:print(f'{i}/{len(d["images"])}',flush=True)
report={'model_config':config,'annotation_sha256':hashlib.sha256(a.annotations.read_bytes()).hexdigest(),'match_iou':.5,'map_confidence_floor':.001,'map_note':'mAP uses raw class-aware model NMS before additional cross-class post-NMS; operating point uses frozen batch predictions.','notes':'No training, threshold search or manual prediction edits. Dataset includes 80 augmented variants of 287 originals and known external sources used in project training; independence from training is not established. Original and augmented results are separated.','groups':{}}
for name,items in groups.items():
 stats=sum((x[0] for x in items),np.zeros((4,4),int));cls={}
 for k,(t,fp,fn,e) in enumerate(stats.tolist()):
  cls[cats[k+1]]=dict(tp=t,fp=fp,fn=fn,precision=t/(t+fp) if t+fp else 0,recall=t/(t+fn) if t+fn else 0,f1=2*t/(2*t+fp+fn) if 2*t+fp+fn else 0,count_mae=e/len(items))
 ap=ap_per_class(*[np.concatenate([x[j] for x in items]) for j in [1,2,3,4]],plot=False)[5]
 report['groups'][name]=dict(images=len(items),instances=int(sum(stats[:,0]+stats[:,2])),classes=cls,macro_f1=float(np.mean([x['f1'] for x in cls.values()])),count_mae_per_class=float(stats[:,3].sum()/(4*len(items))),mAP50=float(ap[:,0].mean()),mAP50_95=float(ap.mean()))
report['count_mae_formula']='sum_i sum_c abs(predicted_i,c - labeled_i,c) / (4*N)'
(a.run/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');(a.run/'counts.json').write_text(json.dumps(counts_rows,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report['groups']['all'],indent=2))
