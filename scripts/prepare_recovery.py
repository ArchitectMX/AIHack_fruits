"""Conservative recovery: full original replay and explicitly reviewed pear frames."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import yaml
ROOT = Path(__file__).resolve().parents[1]
# Reviewed whole-pear frames, selected by filename (not contact-sheet index).
APPROVED = ['pear_extra_'+str(i) for i in [14,23,36,16,17,29,0,30,24,9,5,20,4]]

def main():
    out = ROOT/'dataset/recovery_v5'
    out.mkdir(exist_ok=True)
    rows = json.loads((ROOT/'dataset/balanced_v4/manifest.json').read_text())
    extra = [r for r in rows if Path(r['image']).stem in APPROVED and r['ids']==[2]]
    assert len(extra)==len(APPROVED), 'Approved source changed'
    train = sorted((ROOT/'dataset/final/images/train').glob('*'))
    train = [p for p in train if p.suffix.lower() in {'.jpg','.jpeg','.png'}]
    train += [Path(r['image']) for r in extra]
    counts = Counter(); boxes = Counter(); hashes = set()
    for p in train:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h not in hashes, f'Duplicate: {p}'
        hashes.add(h)
        lab = p.parents[2]/'labels'/p.parent.name/(p.stem+'.txt')
        lines = [l.split() for l in lab.read_text().splitlines() if l.strip()]
        for l in lines:
            assert len(l)==5 and int(l[0]) in range(4)
            assert all(0<=float(v)<=1 for v in l[1:])
        counts.update(set(int(l[0]) for l in lines)); boxes.update(int(l[0]) for l in lines)
    for folder in ['dataset/final/images/val','dataset/final/images/test','dataset/hard_v3/images/val']:
        for p in (ROOT/folder).glob('*'):
            if p.is_file(): assert hashlib.sha256(p.read_bytes()).hexdigest() not in hashes, f'Leak: {p}'
    (out/'train.txt').write_text('\n'.join(str(p.resolve()) for p in train)+'\n')
    (out/'data.yaml').write_text(yaml.safe_dump(dict(train=str(out/'train.txt'), val=str(ROOT/'dataset/hard_v3/images/val'), names=['apple','banana','pear','orange'])))
    summary=dict(unique_images=len(train),original_replay=len(train)-len(extra),reviewed_additions=len(extra),images_per_class=dict(counts),boxes_per_class=dict(boxes),notes='All new unreviewed sources excluded; original dataset not fully re-audited. No synthetic data or user probes. Hard validation unchanged; image balance not forced by deleting original examples.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
