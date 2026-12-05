"""Download a deterministic annotated Open Images subset; no credentials required."""
import csv
import argparse
import json
import random
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'dataset/sources/hard_v2'
NAMES = {'Apple':0, 'Banana':1, 'Pear':2, 'Orange':3}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--split', choices=['val','test'], default='val')
    split=parser.parse_args().split
    s3split='validation' if split=='val' else 'test'
    target=DEST/('oi' if split=='val' else 'oi_test')
    DEST.mkdir(parents=True,exist_ok=True)
    urls={
        'oi-classes.csv':'https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv',
        f'oi-{split}-boxes.csv':f'https://storage.googleapis.com/openimages/v5/{s3split}-annotations-bbox.csv',
        f'oi-{split}-info.csv':f'https://storage.googleapis.com/openimages/2018_04/{s3split}/{s3split}-images-with-rotation.csv',
    }
    for filename,url in urls.items():
        if not (DEST/filename).is_file(): urlretrieve(url,DEST/filename)
    classes = dict(csv.reader((DEST/'oi-classes.csv').open()))
    ids = {mid:NAMES[name] for mid,name in classes.items() if name in NAMES}
    boxes = defaultdict(list)
    excluded = set()
    with (DEST/f'oi-{split}-boxes.csv').open() as f:
        for r in csv.DictReader(f):
            if r['LabelName'] not in ids: continue
            if int(r['IsGroupOf']): excluded.add(r['ImageID']); continue
            boxes[r['ImageID']].append((ids[r['LabelName']],*[float(r[k]) for k in ('XMin','XMax','YMin','YMax')]))
    metadata = {r['ImageID']:r for r in csv.DictReader((DEST/f'oi-{split}-info.csv').open())}
    chosen=set()
    rng=random.Random(42)
    for cls in range(4):
        candidates=sorted(i for i,bs in boxes.items() if i not in excluded and any(b[0]==cls for b in bs))
        rng.shuffle(candidates)
        chosen.update(candidates[:200])
    (target/'images').mkdir(parents=True,exist_ok=True)
    (target/'labels').mkdir(parents=True,exist_ok=True)
    def fetch(i):
        p=target/'images'/f'{i}.jpg'
        if not p.exists(): urlretrieve(f'https://open-images-dataset.s3.amazonaws.com/{s3split}/{i}.jpg',p)
        lines=[]
        for cls,x1,x2,y1,y2 in boxes[i]:
            lines.append(f'{cls} {(x1+x2)/2} {(y1+y2)/2} {x2-x1} {y2-y1}')
        (target/'labels'/f'{i}.txt').write_text('\n'.join(lines)+'\n')
        return {'id':i,'source':f'Open Images {s3split}','url':f'https://open-images-dataset.s3.amazonaws.com/{s3split}/{i}.jpg','metadata':metadata.get(i,{}),'boxes':len(lines)}
    records=[]; errors=[]
    def guarded(i):
        try: return fetch(i)
        except Exception as e: return {'id':i,'error':str(e)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for r in pool.map(guarded,sorted(chosen)):
            (errors if 'error' in r else records).append(r)
            if (len(records)+len(errors))%50==0: print('downloaded',len(records),'errors',len(errors),flush=True)
    (target/'provenance.json').write_text(json.dumps({'records':records,'errors':errors},indent=2))
    print('Finished',len(records),'images; failures',len(errors),flush=True)
    if errors: raise SystemExit('Some images failed; rerun to retry, inspect provenance.json')

if __name__=='__main__': main()
