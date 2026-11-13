"""Verify the reference archive and rebuild every figure, table and trace."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile

REPO=Path(__file__).resolve().parents[1]

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):digest.update(chunk)
    return digest.hexdigest()

def compare(expected,actual,path='analysis'):
    if isinstance(expected,dict):
        assert expected.keys()==actual.keys(),path+' keys differ'
        for key in expected:compare(expected[key],actual[key],path+'.'+key)
    elif isinstance(expected,list):
        assert len(expected)==len(actual),path+' length differs'
        for i,(left,right) in enumerate(zip(expected,actual)):compare(left,right,f'{path}[{i}]')
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        assert math.isclose(expected,actual,rel_tol=1e-9,abs_tol=1e-10),path+' numerical mismatch'
    else:assert expected==actual,path+' value differs'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=REPO/'results/reproduced')
    args=parser.parse_args()
    out=args.out.expanduser().resolve()
    reference=REPO/'results/reference-2026-10-21'
    if out==reference.resolve() or reference.resolve() in out.parents:
        parser.error('Use a separate output directory; reference results are immutable')
    data=REPO/'data/reference-2026-10-21'
    archive=data/'raw.tar.gz'
    manifest=json.loads((data/'checksums.json').read_text())
    assert sha(archive)==manifest['archive_sha256'],'Raw archive checksum mismatch'
    raw=REPO/'data/extracted/reference-2026-10-21'
    raw.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as tar:
        members=tar.getmembers()
        assert all(member.isfile() for member in members),'Unexpected archive entry type'
        tar.extractall(raw,filter='data')
    for relative,expected in manifest['files'].items():
        assert sha(raw/relative)==expected,'Raw file checksum mismatch: '+relative
    print(f"Verified {len(manifest['files'])} raw files",flush=True)
    subprocess.run([sys.executable,str(REPO/'src/analyze_cpu.py'),'--raw-root',str(raw),'--out',str(out)],check=True)
    compare(json.loads((reference/'analysis.json').read_text()),json.loads((out/'analysis.json').read_text()))
    for name in ['timing_summary.csv','pmu_summary.csv']:
        assert (reference/'tables'/name).read_text()==(out/'tables'/name).read_text(),name+' differs'
    status={'raw_archive_checksum_passed':True,'raw_file_checksums_passed':len(manifest['files']),
        'all_analysis_metrics_match_reference':True,'tables_match_reference':True,
        'png_figures':len(list((out/'figures').glob('*.png'))),
        'svg_figures_and_flamegraph':len(list((out/'figures').glob('*.svg'))),
        'trace_files':len(list((out/'traces').glob('*.json'))),
        'comparison_relative_tolerance':1e-9}
    assert status['png_figures']==8 and status['trace_files']==2
    (out/'reproduction_check.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,indent=2))

if __name__=='__main__':main()
