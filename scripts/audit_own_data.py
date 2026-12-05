"""Audit confirmed own dataset quotas; never count external photos as own."""
from pathlib import Path
from collections import Counter
import json, hashlib
ROOT=Path(__file__).resolve().parents[1]

def main():
 images=ROOT/'dataset/final/images/train'; labels=ROOT/'dataset/final/labels/train'
 if not images.is_dir() or not labels.is_dir():raise SystemExit('Local own-data collection missing; cannot audit quotas')
 files=sorted(images.glob('team__*'));classes=Counter();seen=set();negative=0
 for p in files:
  digest=hashlib.sha256(p.read_bytes()).hexdigest()
  if digest in seen:raise ValueError(f'Exact duplicate {p.name}')
  seen.add(digest);lines=(labels/(p.stem+'.txt')).read_text().splitlines();negative+=not bool(lines)
  classes.update(int(l.split()[0]) for l in lines)
 checks={'total_images_ge_200':len(files)>=200,'positive_images_ge_160':len(files)-negative>=160,
         'negative_images_ge_40':negative>=40,'train_images_ge_150':len(files)>=150,
         'train_negatives_ge_30':negative>=30,'own_val_images_ge_50':False,'own_val_negatives_ge_10':False}
 for k,name in enumerate(['apple','banana','pear','orange']):
  checks[name+'_all_boxes_ge_60']=classes[k]>=60;checks[name+'_train_boxes_ge_40']=classes[k]>=40;checks[name+'_val_boxes_ge_15']=False
 report=dict(confirmed_own_images=len(files),positive_images=len(files)-negative,negative_images=negative,
    split_images={'train':len(files),'val':0},train_boxes={name:classes[k] for k,name in enumerate(['apple','banana','pear','orange'])},
    own_validation_boxes={name:0 for name in ['apple','banana','pear','orange']},
    series='own_20261204_kitchen_session; one series, entirely in train',checks=checks,
    all_quotas_met=all(checks.values()),notes='Confirmed local 106-photo collection only. Exact duplicates absent; near-neighbor eligibility not certified. Do not manufacture held-out val from photos already used for training.')
 out=ROOT/'reports/own-data-audit.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
