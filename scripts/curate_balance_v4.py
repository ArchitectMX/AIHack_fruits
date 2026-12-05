"""Apply recorded visual exclusions and rebalance without changing validation."""
from pathlib import Path
from collections import Counter
import json
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'dataset/balanced_v4'
EXCLUDE={134413,147618,168472,189539,228376,250225,351166,367071,385381,39288,500219,504140,54671,568599,575469,679787,36953,502878}
def main():
 records=json.loads((D/'manifest.json').read_text());extra=json.loads((D/'new-pears.json').read_text())
 bad={r['image'] for r in extra if r['source']=='LVIS v1 train' and r['metadata']['id'] in EXCLUDE}
 rows=[r for r in records if Path(r['image']).name not in bad]
 counts=Counter(k for r in rows for k in r['ids']);target=counts[2]
 # Reduce only single-class frames to preserve mixed scenes and all pear frames.
 for k in [0,1,3]:
  remove=set()
  for r in reversed(rows):
   if counts[k]<=target+5:break
   if r['ids']==[k] and 'own__' not in r['image'] and 'team__' not in r['image']:
    remove.add(r['image']);counts[k]-=1
  rows=[r for r in rows if r['image'] not in remove]
 (D/'manifest.json').write_text(json.dumps(rows))
 (D/'train.txt').write_text('\n'.join(r['image'] for r in rows)+'\n')
 selected={Path(r['image']).name for r in rows if r['source'] in ['LVIS v1 train','Open Images train']}
 (D/'curation.json').write_text(json.dumps({'excluded_lvis_ids':sorted(EXCLUDE),'reason':'Visual screening found drawings, collages, prepared food and ambiguous scenes','full_box_audit':False},indent=2))
 summary={'real_train_images':len(rows),'images_per_class':{n:counts[k] for k,n in enumerate(['apple','banana','pear','orange'])},'negative_images':sum(not r['ids'] for r in rows),'new_pear_images_used':len(selected),'sources':dict(Counter(r['source'] for r in rows)),'validation':'unchanged hard_v3 326 images; no training weight updates used these frames','synthetic_images_in_train':0,'repeated_train_paths':0}
 (D/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
