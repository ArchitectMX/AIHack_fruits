"""Freeze chosen weights and pipeline BEFORE organizer data is released."""
from pathlib import Path
import hashlib,json,platform
from datetime import datetime,timezone
import torch,ultralytics,PIL,streamlit
ROOT=Path(__file__).resolve().parents[1]

def main():
 config=json.loads((ROOT/'ml/config.json').read_text());weights=ROOT/config['weights']
 assert hashlib.sha256(weights.read_bytes()).hexdigest()==config['sha256']
 files=['ml/detector.py','app/scenes.py','scripts/batch_predict.py']
 frozen=dict(created_at=datetime.now(timezone.utc).isoformat(),model_config=config,
  pipeline_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
  threshold_selection='Fixed 0.25 from the prior app version; not optimized on the companion development split. No independent team-shot validation is available.',organizer_data_used=False,
  versions=dict(python=platform.python_version(),torch=torch.__version__,ultralytics=ultralytics.__version__,pillow=PIL.__version__,streamlit=streamlit.__version__))
 (ROOT/'submission/freeze.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n');print(config['sha256'])

if __name__=='__main__':main()
