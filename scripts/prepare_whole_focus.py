"""Balance four fruit classes while enforcing at least 80% target-only scenes."""
from pathlib import Path
from collections import Counter
import json,hashlib,os
import numpy as np
import yaml
from scipy.optimize import milp,Bounds,LinearConstraint
from prepare_dataset import validate_line
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'dataset/whole_focus_v7'
NAMES=['apple','banana','pear','orange']

def main():
 rows=json.loads((OUT/'candidates.json').read_text());neg=json.loads((ROOT/'dataset/whole_final_v6/manifest.json').read_text());neg=[r for r in neg if not r['ids']][:40]
 n=len(rows);A=np.array([[int(k in r['ids']) for r in rows]+[-1] for k in range(4)],float)
 ratio=np.array([.8 if not r['pure'] else -.2 for r in rows]+[0])
 # Maximize equal class presence, then favour reviewed external variety.
 cost=np.array([-2 if 'dfv16__' in r['image'] else -3 for r in rows]+[-10000],float)
 lower=np.zeros(n+1);upper=np.ones(n+1);upper[-1]=max(sum(k in r['ids'] for r in rows) for k in range(4))
 B=np.array([[sum(int(l.split()[0])==k for l in r['lines']) for r in rows]+[0] for k in range(4)],float)
 box_ratios=np.array([B[k]-1.2*B[j] for k in range(4) for j in range(4) if k!=j])
 result=milp(cost,integrality=np.ones(n+1),bounds=Bounds(lower,upper),constraints=[LinearConstraint(A,0,0),LinearConstraint(ratio,-np.inf,-.8*len(neg)),LinearConstraint(box_ratios,-np.inf,0)],options={'time_limit':30})
 if result.x is None:raise RuntimeError('No feasible balanced 80/20 subset')
 selected=[r for r,x in zip(rows,result.x[:-1]) if x>.5]+[dict(r,pure=False,composition_reason='negative scene') for r in neg]
 manifest=[];hashes=set()
 if (OUT/'manifest.json').exists():
  for r in json.loads((OUT/'manifest.json').read_text()):
   (OUT/'images/train'/r['filename']).unlink(missing_ok=True);(OUT/'labels/train'/(Path(r['filename']).stem+'.txt')).unlink(missing_ok=True)
 for r in selected:
  source=Path(r['image']);digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest not in hashes;hashes.add(digest)
  for line in r['lines']:validate_line(line,4,str(source))
  name=digest[:16]+source.suffix.lower();dest=OUT/'images/train'/name;lab=OUT/'labels/train'/(dest.stem+'.txt')
  dest.parent.mkdir(parents=True,exist_ok=True);lab.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():os.link(source,dest)
  lab.write_text('\n'.join(r['lines'])+ ('\n' if r['lines'] else ''))
  manifest.append(dict(r,filename=name,sha256=digest))
 val=ROOT/'dataset/whole_final_v6/images/val'
 for p in val.glob('*'):assert hashlib.sha256(p.read_bytes()).hexdigest() not in hashes
 counts=Counter(k for r in selected for k in r['ids']);boxes=Counter(int(l.split()[0]) for r in selected for l in r['lines']);pure=sum(r['pure'] for r in selected)
 assert len(set(counts.values()))==1 and pure/len(selected)>=.8
 (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
 (OUT/'data.yaml').write_text(yaml.safe_dump(dict(path=str(OUT),train='images/train',val=str(val),names=NAMES)))
 (OUT/'start_config.json').write_text((ROOT/'dataset/whole_final_v6/start_config.json').read_text())
 s=dict(train_images=len(selected),target_only_images=pure,target_only_fraction=pure/len(selected),mixed_images=sum(bool(r['ids']) and not r['pure'] for r in selected),negative_images=len(neg),images_per_class={NAMES[k]:counts[k] for k in range(4)},boxes_per_class={NAMES[k]:boxes[k] for k in range(4)},real_banana_additions=sum('Mendeley' in r['source'] for r in selected),val_images=453,notes=['80/20 applies to train; validation inherited unchanged','Pure means no other food classes; furniture, hands and ordinary background allowed','Purity determined by original 16-class labels plus contact-sheet review for other sources; not pixel-level exhaustive audit'])
 (OUT/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2));print(json.dumps(s,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
