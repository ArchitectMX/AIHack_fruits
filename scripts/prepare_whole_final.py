"""Build reviewed whole-fruit training set with equal image presence per class."""
from pathlib import Path
from collections import Counter
import hashlib,json,os
import numpy as np
import yaml
from scipy.optimize import milp, Bounds, LinearConstraint
from prepare_dataset import validate_line
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'dataset/whole_final_v6'
NAMES=['apple','banana','pear','orange']

def main():
 rows=json.loads((OUT/'approved.json').read_text())
 for r in rows:
  r['image']=str(ROOT/r['image'])
 blocked={str(ROOT/p) for p in json.loads((OUT/'near_val_excluded.json').read_text())}
 rows=[r for r in rows if r['image'] not in blocked]
 # Remove only prior generated train entries, never source files.
 if (OUT/'manifest.json').exists():
  for old in json.loads((OUT/'manifest.json').read_text()):
   (OUT/'images/train'/old['filename']).unlink(missing_ok=True)
   (OUT/'labels/train'/(Path(old['filename']).stem+'.txt')).unlink(missing_ok=True)
 A=np.array([[int(k in r['ids']) for r in rows] for k in range(4)],dtype=float)
 target=int(A.sum(axis=1).min())
 # Preserve reviewed external variety and team frames. Prefer more objects otherwise.
 cost=np.array([-5 if r['review_index'] in range(310,430) or r['review_index'] in range(707,788) or r['review_index'] in range(1021,1130) or r['review_index']>=1312 else -1 for r in rows],dtype=float)
 # Equal class presence, unique paths, no repeated training examples.
 result=milp(cost,integrality=np.ones(len(rows)),bounds=Bounds(0,1),constraints=LinearConstraint(A,target,target),options={'time_limit':30})
 if result.x is None:raise RuntimeError('No balanced subset found')
 selected=[r for r,x in zip(rows,result.x) if x>.5]
 config=json.loads((OUT/'start_config.json').read_text());weights=ROOT/config['weights']
 assert hashlib.sha256(weights.read_bytes()).hexdigest()==config['sha256']
 manifest=[]; hashes=set()
 for r in selected:
  source=Path(r['image']);digest=hashlib.sha256(source.read_bytes()).hexdigest()
  assert digest not in hashes;hashes.add(digest)
  for line in r['lines']:validate_line(line,4,str(source))
  name=f'{digest[:16]}{source.suffix.lower()}'
  dest=OUT/'images/train'/name;lab=OUT/'labels/train'/(dest.stem+'.txt')
  dest.parent.mkdir(parents=True,exist_ok=True);lab.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():os.link(source,dest)
  lab.write_text('\n'.join(r['lines'])+'\n')
  manifest.append(dict(r,filename=name,sha256=digest,split='train'))
 # Reviewed negative scenes: omit ambiguous fruit candidates.
 negatives=json.loads((OUT/'negative_candidates.json').read_text())
 for i,filename in enumerate(negatives):
  if i in {3,13,48}:continue
  source=ROOT/filename;digest=hashlib.sha256(source.read_bytes()).hexdigest()
  assert digest not in hashes;hashes.add(digest)
  name=f'{digest[:16]}{source.suffix.lower()}';dest=OUT/'images/train'/name
  if not dest.exists():os.link(source,dest)
  (OUT/'labels/train'/(dest.stem+'.txt')).write_text('')
  manifest.append(dict(image=str(source),filename=name,sha256=digest,split='train',ids=[],lines=[],source='DFV16 negative',review='contact sheet'))
 # Keep the original validation partition; no training changes to its examples.
 for split in ['val']:
  for source in (ROOT/f'dataset/final/images/{split}').glob('*'):
   digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest not in hashes
   dest=OUT/'images'/split/source.name;lab=ROOT/f'dataset/final/labels/{split}'/(source.stem+'.txt')
   dest.parent.mkdir(parents=True,exist_ok=True);(OUT/'labels'/split).mkdir(parents=True,exist_ok=True)
   if not dest.exists():os.link(source,dest)
   (OUT/'labels'/split/lab.name).write_text(lab.read_text())
 (OUT/'data.yaml').write_text(yaml.safe_dump(dict(path='.',train='images/train',val='images/val',names=NAMES)))
 (OUT/'start_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
 counts=Counter(k for r in selected for k in r['ids']);boxes=Counter(int(l.split()[0]) for r in selected for l in r['lines'])
 summary=dict(train_images=len(manifest),images_per_class={NAMES[k]:counts[k] for k in range(4)},boxes_per_class={NAMES[k]:boxes[k] for k in range(4)},val_images=len(list((OUT/'images/val').glob('*'))),reviewed_candidates=1375,approved_candidates=len(rows),near_val_excluded=len(blocked),manual_corrected_images=sum(r.get('manual_correction',False) for r in selected),negative_train_images=len(manifest)-len(selected),start_checkpoint=config,notes=['Train contact-sheet visual triage complete; not pixel-level annotation audit','Validation inherited from DFV16; no independent new-domain quality claim','No cut fruit admitted intentionally; no user probe images used','Class image balance is exact; instance counts differ','No training started by this preparation script'])
 (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
