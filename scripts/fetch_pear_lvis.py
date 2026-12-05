"""Download LVIS pear images and merge complete COCO labels for the other fruits."""
from fetch_v3 import S,local,requests,ThreadPoolExecutor
from collections import defaultdict
import json,zipfile
P=S/'lvis_pears'
P.mkdir(exist_ok=True)
def main():
 z=zipfile.ZipFile(S/'lvis.zip');d=json.load(z.open(z.namelist()[0]))
 cat=next(c['id'] for c in d['categories'] if c['name']=='pear')
 labels=defaultdict(list)
 for a in d['annotations']:
  if a['category_id']==cat:labels[a['image_id']].append(a['bbox'])
 images={i['id']:i for i in d['images'] if i['id'] in labels and cat not in i['not_exhaustive_category_ids']}
 del d
 records={}
 for i,m in images.items():
  records[str(i)]={'meta':m,'boxes':[[2,*b] for b in labels[i]],'source':'LVIS v1 train; COCO annotations for apple banana orange'}
 for split in ['train','val']:
  z=zipfile.ZipFile(S/'coco.zip');d=json.load(z.open(f'annotations/instances_{split}2017.json'))
  cmap={c['id']:{'apple':0,'banana':1,'orange':3}[c['name']] for c in d['categories'] if c['name'] in ['apple','banana','orange']}
  for a in d['annotations']:
   key=str(a['image_id'])
   if key in records and a['category_id'] in cmap:
    if a['iscrowd']:records.pop(key);continue
    records[key]['boxes'].append([cmap[a['category_id']],*a['bbox']])
  del d
 def fetch(pair):
  i,r=pair;p=P/(i+'.jpg')
  if not p.exists():
   if not hasattr(local,'s'):local.s=requests.Session()
   url=r['meta']['coco_url'].replace('http://images.cocodataset.org/','https://s3.amazonaws.com/images.cocodataset.org/')
   try:
    a=local.s.get(url,timeout=30);a.raise_for_status();p.write_bytes(a.content)
   except requests.RequestException:return
 with ThreadPoolExecutor(12) as ex:list(ex.map(fetch,records.items()))
 (P/'manifest.json').write_text(json.dumps(records))
 print('downloaded',sum((P/(i+'.jpg')).exists() for i in records),flush=True)
if __name__=='__main__':main()
