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
  threshold_selection='Confidence 0.45 and cross-class NMS IoU 0.7 selected on 121 team photos. Checked on companion dev34 and 114 DFV16 validation images. These are development results, not independent test metrics. See reports/inference-experiment-timur.json and reports/inference-confirmation.json.',organizer_data_used=False,
  versions=dict(python=platform.python_version(),torch=torch.__version__,ultralytics=ultralytics.__version__,pillow=PIL.__version__,streamlit=streamlit.__version__))
 (ROOT/'submission/freeze.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n');print(config['sha256'])

if __name__=='__main__':main()
