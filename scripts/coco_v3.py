"""Select COCO train scenes using instance labels and human captions."""
from fetch_v3 import S,C,local,requests,ThreadPoolExecutor
import json,zipfile,re,random
from collections import defaultdict
def select():
    z=zipfile.ZipFile(S/'coco.zip')
    d=json.load(z.open('annotations/instances_train2017.json'))
    imgs={r['id']:r for r in d['images']}
    cats={r['id']:['apple','banana','pear','orange'].index(r['name']) for r in d['categories'] if r['name'] in ('apple','banana','orange')}
    rows=defaultdict(list);bad=set()
    for r in d['annotations']:
        if r['category_id'] not in cats:continue
        i=r['image_id'];x,y,w,h=r['bbox'];W,H=imgs[i]['width'],imgs[i]['height']
        if r['iscrowd'] or min(w,h)<2:bad.add(i)
        rows[i].append([cats[r['category_id']],x/W,(x+w)/W,y/H,(y+h)/H,0,0,0,0])
    del d
    captions=defaultdict(str)
    for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
        if r['image_id'] in rows: captions[r['image_id']]+=' '+r['caption'].lower()
    out={}
    for k,n in [(0,'apple'),(1,'banana'),(3,'orange')]:
        pool=[]
        for i,b in rows.items():
            t=captions[i]
            if i in bad or not any(x[0]==k for x in b) or not re.search(r'\b'+n+r's?\b',t):continue
            if re.search(r'\b(pear|mandarin|tangerine|grapefruit|lemon|plastic|fake|toy|slice|sliced|chopped|drawing|painting|costume)s?\b',t):continue
            if any(re.search(r'\b'+fruit+r's?\b',t) and not any(x[0]==cl for x in b) for cl,fruit in [(0,'apple'),(1,'banana')]):continue
            if k==1 and sum(x[0]==1 for x in b)==1 and re.search('bunch|pile|cluster',t):continue
            pool.append(i)
        random.Random(42).shuffle(pool)
        pool.sort(key=lambda i:not (len(rows[i])>=4 or 'peel' in captions[i]))
        for i in pool[:550]:
            out['c'+str(i)]={'boxes':rows[i],'meta':imgs[i],'caption':captions[i]}
    return out
def fetch(row):
    i,r=row;p=C/(i+'.jpg')
    if p.exists():return
    if not hasattr(local,'s'):local.s=requests.Session()
    try:
        a=local.s.get('https://s3.amazonaws.com/images.cocodataset.org/train2017/'+r['meta']['file_name'],timeout=20)
        a.raise_for_status();p.write_bytes(a.content)
    except requests.RequestException:pass
if __name__=='__main__':
    C.mkdir(exist_ok=True)
    rows=select()
    (S/'coco-selected.json').write_text(json.dumps(rows))
    with ThreadPoolExecutor(24) as ex:list(ex.map(fetch,rows.items()))
    print(len(rows),sum((C/(i+'.jpg')).exists() for i in rows))
