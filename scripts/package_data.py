"""Create a LOCAL training-data archive for separate authorized transfer; never uploads."""
import argparse,tarfile,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 if args.output.exists():raise SystemExit('Output exists; choose a different filename')
 dataset=ROOT/'dataset/whole_final_v6'
 if not (dataset/'images/train').is_dir():raise SystemExit('Local training images are missing')
 args.output.parent.mkdir(exist_ok=True,parents=True)
 try:
  with tarfile.open(args.output,'w') as archive:
   for name in ['images','labels','README.md','manifest.json','summary.json','start_config.json']:
    archive.add(dataset/name,arcname='whole_final_v6/'+name,recursive=True)
   content=b'path: .\ntrain: images/train\nval: images/val\nnames: [apple, banana, pear, orange]\n';entry=tarfile.TarInfo('whole_final_v6/data.yaml');entry.size=len(content);archive.addfile(entry,io.BytesIO(content))
  print('Local archive:',args.output)
 except BaseException:
  args.output.unlink(missing_ok=True);raise

if __name__=='__main__':main()
