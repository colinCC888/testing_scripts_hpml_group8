"""Run the recorded Pi 5 CPU protocol in an isolated output directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import sys

REPO=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=REPO/'configs/pi5.json')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['audit','pilot','timing','phases','confirm','bandwidth','package','smoke','all'],default='all')
    parser.add_argument('--resume',action='store_true',help='Reuse completed trials only when configuration and source checksums match')
    args=parser.parse_args()
    if platform.system()!='Linux':
        parser.error('Collection requires Linux on the Pi. Use reproduce_results.py for offline analysis on Windows/macOS/Linux.')
    config_path=args.config.expanduser().resolve()
    configuration=json.loads(config_path.read_text())
    destination=args.out.expanduser().resolve()
    if destination==REPO or REPO in destination.parents and destination.parts[-2:-1]==('src',):
        parser.error('Choose a result directory outside the source tree')
    identity={
        'configuration':configuration,
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((REPO/'src').glob('*')) if p.is_file()},
    }
    manifest_path=destination/'run_manifest.json'
    if destination.exists() and any(destination.iterdir()):
        if not args.resume:parser.error('Output directory is not empty; use a new name or --resume with identical configuration/source')
        if not manifest_path.is_file() or json.loads(manifest_path.read_text())['identity']!=identity:
            parser.error('Cannot resume: the run manifest, configuration or source differs')
    destination.mkdir(parents=True,exist_ok=True)
    manifest_path.write_text(json.dumps({'identity':identity,'python':sys.version,'platform':platform.platform()},indent=2)+'\n')
    os.environ['HPML_CONFIG']=str(config_path)
    os.environ['HPML_OUTPUT_DIR']=str(destination)
    os.environ['PYTHONUNBUFFERED']='1'
    sys.path.insert(0,str(REPO/'src'))
    sys.argv=[str(REPO/'src/collector.py'),'--stage',args.stage]
    runpy.run_path(str(REPO/'src/collector.py'),run_name='__main__')

if __name__=='__main__':main()
