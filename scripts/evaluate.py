"""mAP before working threshold; per-class P/R/F1 and count MAE at app settings."""
import argparse,json,sys,time,platform,os
from pathlib import Path
import numpy as np
import torch
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.scenes import read_image,validate
from ml.detector import load_model,predict

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--images',type=Path,required=True)
 p.add_argument('--labels',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--dataset-name',required=True)
 args=p.parse_args()
 if os.getenv('FRUITS_DEVICE','cpu')!='cpu':raise SystemExit('This report is CPU-only; remove FRUITS_DEVICE override')
 model,config=load_model()
 files=sorted(p for p in args.images.glob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png'})
 assert files
 # Resolve an explicit temporary data config; never depend on Ultralytics global datasets_dir.
 tmp=ROOT/'data/evaluation.yaml';tmp.parent.mkdir(exist_ok=True)
 assert args.images.parent.name=='images' and args.labels.parent.name=='labels'
 tmp.write_text(yaml.safe_dump(dict(path=str(args.images.parents[1].resolve()),train='images/'+args.images.name,val='images/'+args.images.name,names=['apple','banana','pear','orange'])))
 metrics=model.val(data=str(tmp),imgsz=config['imgsz'],batch=8,device='cpu',workers=0,
    conf=.001,iou=.7,max_det=300,plots=False,save_json=False,verbose=False,project=str(ROOT/'data/evaluation_runs'),name=args.dataset_name,exist_ok=True)
 stats=np.zeros((4,4),int);latencies=[]
 for index,file in enumerate(files):
  image=read_image(file.read_bytes());w,h=image.size
  gt=[]
  for line in (args.labels/(file.stem+'.txt')).read_text().splitlines():
   if not line.strip():continue
   k,cx,cy,bw,bh=map(float,line.split());gt.append((int(k),[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]))
  start=time.perf_counter();pred=validate(predict(image),w,h);latencies.append(time.perf_counter()-start)
  for k in range(4):
   a=[box for c,box in gt if c==k]; b=sorted((d for d in pred if d['class_id']==k+1),key=lambda d:-d['confidence'])
   matched=set();tp=0
   for d in b:
    x1,y1,x2,y2=d['xyxy'];best=(-1,0.)
    for j,(u1,v1,u2,v2) in enumerate(a):
     if j in matched:continue
     inter=max(0,min(x2,u2)-max(x1,u1))*max(0,min(y2,v2)-max(y1,v1));union=(x2-x1)*(y2-y1)+(u2-u1)*(v2-v1)-inter;iou=inter/union if union else 0
     if iou>best[1]:best=(j,iou)
    if best[1]>=.5:matched.add(best[0]);tp+=1
   stats[k]+=[tp,len(b),len(a),abs(len(b)-len(a))]
  if index%100==0:print(f'Operating point {index}/{len(files)}',flush=True)
 classes={}
 for k,(tp,predicted,labels,err) in enumerate(stats.tolist()):
  precision=tp/predicted if predicted else 0.;recall=tp/labels if labels else 0.
  classes[model.names[k]]=dict(tp=tp,fp=predicted-tp,fn=labels-tp,precision=precision,recall=recall,f1=2*tp/(predicted+labels) if predicted+labels else 0.,count_mae=err/len(files),predicted=predicted,labels=labels)
 report=dict(dataset=args.dataset_name,images=len(files),model_config=config,match_iou=.5,nms_iou=.7,max_det=300,map_confidence_floor=.001,
   mAP50=float(metrics.box.map50),mAP50_95=float(metrics.box.map),classes=classes,
   macro_f1=float(np.mean([v['f1'] for v in classes.values()])),count_mae_per_class=float(stats[:,3].sum()/(4*len(files))),
   count_mae_formula='sum over N images and 4 classes of abs(predicted_count - labeled_count) / (4*N)',
   mean_inference_seconds=float(np.mean(latencies)),device='cpu',hardware=platform.machine(),torch=torch.__version__,
   notes='Evaluation at configured app settings. Independence and annotation quality depend on the input dataset; not organizer results. mAP uses raw model output before optional cross-class post-NMS; working-point P/R/F1/count use app predict().')
 args.output.parent.mkdir(exist_ok=True,parents=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
