"""Cache Open Images train candidates, including during sorted CSV download."""
from pathlib import Path
import csv, time, sys, requests, threading, random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
S=Path(__file__).resolve().parents[1]/'dataset/sources/hard_v2'
C=S/'v3'
IDS=['/m/014j1m','/m/09qck','/m/061_f','/m/0cyhj_']
def candidates():
    rows=defaultdict(list)
    import re
    pattern=re.compile(b',/m/(014j1m|09qck|061_f|0cyhj_),')
    with (S/'train.csv').open('rb') as f:
        for line in f:
            if pattern.search(line) and line.endswith(b'\n'):
                r=line.decode().split(',')
                rows[r[0]].append((IDS.index(r[2]),*map(float,r[4:8]),*map(int,r[8:12])))
    return {i:b for i,b in rows.items() if not any(x[7] or x[8] for x in b)}
local=threading.local()
def fetch(i):
    p=C/(i+'.jpg')
    if p.exists():return
    if not hasattr(local,'s'): local.s=requests.Session()
    try:
        r=local.s.get(f'https://open-images-dataset.s3.amazonaws.com/train/{i}.jpg',timeout=15)
        r.raise_for_status()
        p.write_bytes(r.content)
    except requests.RequestException: pass
if __name__=='__main__':
    C.mkdir(exist_ok=True)
    rows=candidates()
    chosen=set()
    for k in range(4):
        pool=[i for i,b in rows.items() if any(x[0]==k for x in b)]
        print(k,len(pool),flush=True)
        pool.sort(key=lambda i: (not (len(rows[i])>=3 or any(x[5] or x[6] for x in rows[i])),i))
        chosen.update(pool[:int(sys.argv[1])])
    with ThreadPoolExecutor(24) as ex:list(ex.map(fetch,sorted(chosen)))
    print('cached',len(list(C.glob('*.jpg'))))
