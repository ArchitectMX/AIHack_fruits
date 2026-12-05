"""Real-model integration check without modifying the user's journal."""
from pathlib import Path
import tempfile,json,subprocess,sys,io,csv
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.scenes import analyze,counts
from app import store

def main():
 with tempfile.TemporaryDirectory() as folder:
  temp=Path(folder);inputs=temp/'images';inputs.mkdir()
  Image.new('RGB',(640,480),'#808080').save(inputs/'empty.png')
  scene=analyze((inputs/'empty.png').read_bytes(),'empty.png','model')
  assert scene['detections']==[], 'Blank image produced false detections'
  db=temp/'journal.sqlite3';store.save(db,scene)
  loaded=store.load(db,scene['id']);assert loaded['image']==scene['image']
  assert len(store.history(db))==1
  row,=list(csv.DictReader(io.StringIO(store.export(db,[scene['id']]).decode('utf-8-sig')),delimiter=';'))
  assert row['total']=='0' and all(row[k]=='0' for k in ['apple','banana','pear','orange'])
  try:analyze(b'broken','broken.jpg','model')
  except ValueError:pass
  else:raise AssertionError('Broken file accepted')
  subprocess.run([sys.executable,str(ROOT/'scripts/batch_predict.py'),str(inputs),'--output',str(temp/'ok')],check=True)
  result=json.loads((temp/'ok/predictions.json').read_text());assert len(result)==1 and result[0]['detections']==[]
  (inputs/'broken.jpg').write_bytes(b'broken')
  failed=subprocess.run([sys.executable,str(ROOT/'scripts/batch_predict.py'),str(inputs),'--output',str(temp/'failed')])
  assert failed.returncode!=0
  metadata=json.loads((temp/'failed/run.json').read_text());assert len(metadata['errors'])==1 and metadata['successful']==1
 print('PASS: real checkpoint, blank detection, SQLite persistence, selected CSV, corrupt input and batch errors')

if __name__=='__main__':main()
