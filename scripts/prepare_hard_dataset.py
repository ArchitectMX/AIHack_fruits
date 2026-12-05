"""Build hard_v2 without changing final: replay old data plus external diversity."""
import csv
import hashlib
import json
import os
import random
import zipfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from prepare_dataset import validate_line

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'dataset/sources/hard_v2'
OUT=ROOT/'dataset/hard_v2'
NAMES=['apple','banana','pear','orange']


def dhash(path):
    with Image.open(path) as im:
        if im.getexif().get(274,1) not in (0,1):
            raise ValueError(f'Unsupported EXIF rotation; review labels: {path}')
        im.draft('RGB',(128,128))
        a=list(im.convert('L').resize((9,8)).get_flattened_data())
    return sum((a[y*9+x]>a[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))


def link(src,dst):
    # Hard links avoid a second multi-GB image copy. Treat source data as immutable.
    if dst.exists(): raise FileExistsError(dst)
    os.link(src,dst)


def main():
    if OUT.exists(): raise SystemExit(f'{OUT} exists; choose a fresh version instead of overwriting')
    oi=SRC/'oi'
    provenance=json.loads((oi/'provenance.json').read_text())
    if provenance['errors']: raise SystemExit('Resolve failed Open Images downloads first')
    pear=SRC/'pear640'
    if not pear.exists():
        with zipfile.ZipFile(SRC/'pear640.zip') as z:
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()): raise ValueError('Unsafe ZIP')
            z.extractall(pear)
    approved=set(json.loads((ROOT/'training/hard_v2_approved.json').read_text())['approved_ids'])
    external=[]
    for folder in (oi,SRC/'oi_test'):
        meta=json.loads((folder/'provenance.json').read_text())
        if meta['errors']: raise SystemExit('Resolve download errors first')
        for p in sorted((folder/'images').glob('*.jpg')):
            if p.stem not in approved: continue
            external.append({'path':p,'label':folder/'labels'/f'{p.stem}.txt','source':'openimages','group':p.stem})
    pear_groups=set()
    for p in sorted((pear/'images').glob('*.jpg')):
        group='_'.join(p.stem.split('_')[:2])
        label=pear/'labels'/f'{p.stem}.txt'
        if group in pear_groups or not label.is_file(): continue
        pear_groups.add(group)
        external.append({'path':p,'label':label,'source':'pear640','group':group})
    # Group near-identical external pictures before splitting.
    parent=list(range(len(external)))
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    hashes=[]; groupfirst={}
    for i,r in enumerate(external):
        h=dhash(r['path']); hashes.append(h)
        key=(r['source'],r['group'])
        if key in groupfirst: parent[root(i)]=root(groupfirst[key])
        else: groupfirst[key]=i
        for j in range(i):
            if (h^hashes[j]).bit_count()<=6: parent[root(i)]=root(j)
    assignments={}
    for i,r in enumerate(external):
        group=root(i)
        # Hash group name, not unstable file iteration order.
        key=external[group]['source']+external[group]['group']
        assignments[group]='val' if int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%5==0 else 'train'
    for split in ('train','val','test'):
        (OUT/'images'/split).mkdir(parents=True)
        (OUT/'labels'/split).mkdir(parents=True)
    manifest=[]; counts=Counter(); boxes=Counter(); seen={}; base_hashes=[]
    def add(p,lines,split,source,group):
        for line in lines: validate_line(line,4,str(p))
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen:
            if seen[digest]!=split: raise ValueError(f'Exact split leakage: {p}')
            return
        seen[digest]=split
        name=f'{source}__{p.stem}{p.suffix.lower()}'
        link(p,OUT/'images'/split/name)
        (OUT/'labels'/split/f'{Path(name).stem}.txt').write_text('\n'.join(lines)+ ('\n' if lines else ''))
        manifest.append({'filename':name,'source':source,'group':str(group),'split':split,'sha256':digest})
        counts[f'{split}/{source}']+=1
        for l in lines: boxes[f'{split}/{NAMES[int(l.split()[0])]}']+=1
    for split in ('train','val','test'):
        for p in sorted((ROOT/'dataset/final/images'/split).iterdir()):
            if p.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
            lines=(ROOT/'dataset/final/labels'/split/f'{p.stem}.txt').read_text().splitlines()
            add(p,lines,split,'base',p.stem)
            base_hashes.append(dhash(p))
    skipped=0
    for i,r in enumerate(external):
        # Reload curation after expensive baseline hashing.
        if r['source']=='openimages' and r['path'].stem not in set(json.loads((ROOT/'training/hard_v2_approved.json').read_text())['approved_ids']): continue
        # Do not let near duplicates of the baseline enter a new split.
        if any((hashes[i]^h).bit_count()<=6 for h in base_hashes): skipped+=1; continue
        lines=r['label'].read_text().splitlines()
        if r['source']=='pear640': lines=['2 '+l.split(' ',1)[1] for l in lines]
        add(r['path'],lines,assignments[root(i)],r['source'],root(i))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    summary={'images':dict(counts),'boxes':dict(boxes),'external_near_base_skipped':skipped,'total_images':len(manifest),'split_policy':'Preserve baseline split; source DSC groups + dHash distance <=6 connected components; 20% hard groups val; test unchanged'}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'data.yaml').write_text('path: '+str(OUT)+'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: apple\n  1: banana\n  2: pear\n  3: orange\n')
    hard_val=[str(OUT/'images'/'val'/r['filename']) for r in manifest if r['split']=='val' and r['source']!='base']
    if not hard_val: raise ValueError('No new held-out hard examples')
    (OUT/'hard-val.txt').write_text('\n'.join(hard_val)+'\n')
    (OUT/'hard-val.yaml').write_text((OUT/'data.yaml').read_text().replace('val: images/val','val: hard-val.txt'))
    approved_records=[]
    for folder in (SRC/'oi',SRC/'oi_test'):
        approved_records.extend(r for r in json.loads((folder/'provenance.json').read_text())['records'] if r['id'] in approved)
    (OUT/'openimages-attribution.json').write_text(json.dumps(approved_records,ensure_ascii=False,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
