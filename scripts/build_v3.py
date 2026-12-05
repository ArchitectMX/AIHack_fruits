"""Build an immutable local version. COCO train is never used for validation."""
from fetch_v3 import S,C,candidates
from prepare_dataset import validate_line
from prepare_hard_dataset import dhash
from collections import Counter,defaultdict
from pathlib import Path
import csv,hashlib,json,re,os,random
from PIL import Image
import yaml

base=S.parents[1]/'hard_v2'
out=base.with_name('hard_v3')
stage=out.with_suffix('.build')
names=['apple','banana','pear','orange']
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def overlap(a,b):
    _,l,r,t,u,*_=a
    _,x,y,v,w,*_=b
    return max(0,min(r,y)-max(l,x))*max(0,min(u,w)-max(t,v))/min((r-l)*(u-t),(y-x)*(w-v))
def main():
    assert not out.exists() and not stage.exists()
    rows=candidates()
    records=json.loads((S/'coco-selected.json').read_text())
    for m in csv.DictReader((S/'info.csv').open()):
        i=m['ImageID']
        if i not in rows or m['Rotation'] not in ('','0','0.0'):continue
        if re.search(r'lemon|lime\b|grapefruit|mandarin|tangerine|clementine|peach|plastic|fake|toy|painting|prickly|avocado|cactus|sliced|juice|cocktail',m['Title'],re.I):continue
        records[i]=dict(boxes=rows[i],meta=m,caption=m['Title'])
    for split in ('train','val'):
        for kind in ('images','labels'):(stage/kind/split).mkdir(parents=True)
    old=json.loads((base/'manifest.json').read_text())
    hashes=list(map(int,json.loads((S/'basehash.json').read_text()))) if (S/'basehash.json').exists() else [dhash(base/'images'/r['split']/r['filename']) for r in old]
    authors={r['metadata']['AuthorProfileURL'] for r in json.loads((base/'openimages-attribution.json').read_text())}
    stats=defaultdict(Counter)
    accepted={}
    for i,r in sorted(records.items()):
        p=C/(i+'.jpg')
        if not p.exists():continue
        m=r['meta'];oi='ImageID' in m
        if oi and m['AuthorProfileURL'] in authors:continue
        if oi and (S/'reject.txt').exists() and i in (S/'reject.txt').read_text():continue
        try:
            h=dhash(p)
            with Image.open(p) as im:
                im.load()
                if not oi and im.size!=(m['width'],m['height']):continue
        except (OSError,ValueError):continue
        if any((h^a).bit_count()<=6 for a in hashes):continue
        b=r['boxes']
        lines=[f'{k} {(l+x)/2} {(t+y)/2} {x-l} {y-t}' for k,l,x,t,y,*_ in b]
        try:
            for line in lines: validate_line(line,4,i)
        except ValueError:continue
        if len(set(lines))!=len(lines):continue
        group=m.get('AuthorProfileURL') or i
        split='val' if oi and int(digest(group)[:8],16)%5==0 else 'train'
        hashes.append(h)
        os.link(p,stage/'images'/split/p.name)
        (stage/'labels'/split/(i+'.txt')).write_text('\n'.join(lines)+'\n')
        r.update(split=split,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        accepted[i]=r
        for k in set(x[0] for x in b):
            a=[x for x in b if x[0]==k]
            stats[split+'/'+names[k]].update(images=1,boxes=len(a),group4=int(len(a)>=4),
                small=int(any((x[2]-x[1])*(x[4]-x[3])<.01 for x in a)),
                occluded=int(any(x[5]==1 for x in a)),truncated=int(any(x[6]==1 for x in a)),
                overlap=int(any(overlap(x,y)>=.2 for x in a for y in b if x is not y)))
    (stage/'manifest.json').write_text(json.dumps(accepted))
    summary=dict(new=dict(Counter(r['split'] for r in accepted.values())),classes=stats)
    (stage/'summary.json').write_text(json.dumps(summary,indent=2))
    # Replay all team and prior hard frames plus 600 randomly selected DFV scenes.
    train=[r['filename'] for r in old if r['split']=='train']
    dfv=[n for n in train if 'dfv16__' in n]
    replay=sorted(set(train)-set(dfv))+random.Random(42).sample(dfv,600)
    paths=['./../hard_v2/images/train/'+n for n in replay]
    for i,r in accepted.items():
        if r['split']=='train':
            paths.extend(['./images/train/'+i+'.jpg']*(2 if any(x[0]==2 for x in r['boxes']) else 1))
    synth=S/'composites'
    sources=json.loads((synth/'manifest.json').read_text())
    for i in sources:
        for kind,ext in [('images','.jpg'),('labels','.txt')]:
            os.link(synth/(i+ext),stage/kind/'train'/(i+ext))
        paths.append('./images/train/'+i+'.jpg')
    (stage/'composites.json').write_text(json.dumps(sources))
    summary.update(replay=len(replay),synthetic=len(sources),train_entries=len(paths))
    (stage/'summary.json').write_text(json.dumps(summary,indent=2))
    (stage/'train.txt').write_text('\n'.join(paths)+'\n')
    config=dict(train='train.txt',val='images/val',names=names)
    (stage/'data.yaml').write_text(yaml.safe_dump(config))
    stage.rename(out)
    print(summary,len(replay),len(paths))
if __name__=='__main__':main()
