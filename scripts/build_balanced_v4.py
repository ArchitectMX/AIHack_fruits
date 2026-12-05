"""Balance unique real images; preserve hard_v3 validation unchanged."""
from pathlib import Path
from collections import Counter
import sys,json,csv,hashlib,random,re
from PIL import Image
from fetch_v3 import S,C,candidates
from prepare_hard_dataset import dhash
from prepare_dataset import validate_line
import yaml
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'dataset/balanced_v4'
V3=ROOT/'dataset/hard_v3'
NAMES=['apple','banana','pear','orange']
def main():
 assert not OUT.exists(), 'Choose a new version instead of overwriting'
 rows={}
 def add(p,lab,source):
  p=p.resolve();lines=lab.read_text().splitlines();ids={int(l.split()[0]) for l in lines}
  if p.stem.startswith('synthetic_'):return
  rows[str(p)]=dict(image=str(p),label=str(lab.resolve()),ids=sorted(ids),source=source,lines=lines)
 for x in set((V3/x).resolve() for x in (V3/'train.txt').read_text().splitlines()):add(x,x.parents[2]/'labels'/x.parent.name/(x.stem+'.txt'),'prior training')
 final=ROOT/'dataset/final'
 for lab in (final/'labels/train').glob('*.txt'):
  if any(l.split()[0]=='2' for l in lab.read_text().splitlines()):
   p=next(p for p in (final/'images/train').glob(lab.stem+'.*'))
   # prior replay can be a hard link with another filename; pixel dedup below
   add(p,lab,'DFV16/team training pears')
 OUT.mkdir()
 (OUT/'images/train').mkdir(parents=True);(OUT/'labels/train').mkdir(parents=True)
 known=set(json.loads((V3/'manifest.json').read_text()))
 # Reject near-identical copies of any previous frame, including validation and user probes.
 blocked=json.loads((S/'basehash.json').read_text())
 blocked += [dhash(p) for p in (V3/'images/val').glob('*.jpg')]
 new=[]
 annotations=candidates()
 metadata={}
 for m in csv.DictReader((S/'info.csv').open()):
  i=m['ImageID']
  if i not in annotations or i in known or not any(b[0]==2 for b in annotations[i]):continue
  if m['Rotation'] not in ('','0','0.0'):continue
  if int(hashlib.sha256((m.get('AuthorProfileURL') or i).encode()).hexdigest()[:8],16)%5==0:continue
  if re.search('plastic|fake|painting|drawing|cactus|avocado|prickly',m['Title'],re.I):continue
  p=C/(i+'.jpg')
  if p.exists():new.append((p,annotations[i],'Open Images train',m))
 lvis=S/'lvis_pears'
 for i,r in json.loads((lvis/'manifest.json').read_text()).items():
  p=lvis/(i+'.jpg');m=r['meta'];w,h=m['width'],m['height']
  if p.exists():new.append((p,[[k,x/w,(x+bw)/w,y/h,(y+bh)/h] for k,x,y,bw,bh in r['boxes']],'LVIS v1 train',m))
 added=[]
 for n,(p,boxes,source,meta) in enumerate(new):
  try:
   h=dhash(p)
   if any((h^int(v)).bit_count()<=6 for v in blocked):continue
   lines=[f'{k} {(x1+x2)/2} {(y1+y2)/2} {x2-x1} {y2-y1}' for k,x1,x2,y1,y2,*_ in boxes]
   for line in lines:validate_line(line,4,str(p))
  except (ValueError,OSError):continue
  name=f'pear_extra_{n}.jpg';dest=OUT/'images/train'/name
  import os
  os.link(p,dest)
  lab=OUT/'labels/train'/(dest.stem+'.txt');lab.write_text('\n'.join(lines)+'\n')
  add(dest,lab,source);blocked.append(h);added.append(dict(image=name,source=source,metadata=meta))
 # Remove exact pixel-file duplicates from replay aliases.
 dedup={}
 for r in rows.values():
  h=hashlib.sha256(Path(r['image']).read_bytes()).hexdigest()
  dedup.setdefault(h,r)
 allrows=list(dedup.values());rng=random.Random(42);rng.shuffle(allrows)
 selected=[];counts=Counter()
 def take(r):
  selected.append(r)
  counts.update(r['ids'])
 for r in allrows:
  if 2 in r['ids'] or 'own__' in Path(r['image']).name or 'team__' in Path(r['image']).name:take(r)
 target=counts[2]
 chosen={r['image'] for r in selected}
 rest=[r for r in allrows if r['image'] not in chosen]
 # Prioritize dense/overlapping scenes by instance count.
 rest.sort(key=lambda r:-len(r['lines']))
 for r in rest:
  if r['ids'] and any(counts[k]<target for k in r['ids']) and all(counts[k]<target+10 for k in r['ids']):take(r)
 for r in rest:
  if not r['ids'] and sum(not x['ids'] for x in selected)<200:take(r)
 (OUT/'train.txt').write_text('\n'.join(r['image'] for r in selected)+'\n')
 (OUT/'data.yaml').write_text(yaml.safe_dump(dict(train=str(OUT/'train.txt'),val=str((V3/'images/val').resolve()),names=NAMES)))
 (OUT/'manifest.json').write_text(json.dumps(selected))
 (OUT/'new-pears.json').write_text(json.dumps(added))
 summary=dict(real_train_images=len(selected),images_per_class={NAMES[k]:counts[k] for k in range(4)},negative_images=sum(not r['ids'] for r in selected),new_pear_images=len(added),sources=dict(Counter(r['source'] for r in selected)),validation='Unchanged hard_v3 326 images; no synthetic composites or repeated paths in default train list')
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
 from curate_balance_v4 import main as curate
 curate()
if __name__=='__main__':main()
