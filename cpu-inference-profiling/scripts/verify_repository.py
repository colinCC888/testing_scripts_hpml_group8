"""Check reference integrity, Python syntax, document links and file sizes."""
import hashlib
import json
from pathlib import Path
import re
import tarfile

REPO=Path(__file__).resolve().parents[1]

def main():
    data=REPO/'data/reference-2026-10-21'
    manifest=json.loads((data/'checksums.json').read_text())
    digest=hashlib.sha256((data/'raw.tar.gz').read_bytes()).hexdigest()
    assert digest==manifest['archive_sha256']
    count=0
    with tarfile.open(data/'raw.tar.gz') as tar:
        for member in tar:
            assert member.isfile() and member.name in manifest['files']
            assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==manifest['files'][member.name]
            count+=1
    assert count==len(manifest['files'])
    checked=0
    for folder in ['src','scripts','configs','docs']:
        for p in (REPO/folder).rglob('*'):
            if not p.is_file():continue
            text=p.read_text(encoding='utf-8')
            if p.suffix=='.py':
                compile(text,str(p),'exec')
            checked+=1
    for p in [REPO/'README.md',REPO/'README.zh-CN.md',*(REPO/'docs').glob('*.md')]:
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if not target.startswith(('https://','http://','#')):
                assert (p.parent/target.split('#',1)[0]).exists(),str(p)+': '+target
    for p in (REPO/'results/reference-2026-10-21').glob('*.html'):
        for target in re.findall(r'(?:src|href)="([^"]+)"',p.read_text(encoding='utf-8')):
            if not target.startswith(('https://','http://','#')):
                assert (p.parent/target).exists(),str(p)+': '+target
    generated={('data','extracted'),('results','runs'),('results','reproduced'),('results','validation')}
    committed=[p for p in REPO.rglob('*') if p.is_file()
        and p.relative_to(REPO).parts[:2] not in generated
        and not any(x in p.relative_to(REPO).parts for x in ['.git','__pycache__'])]
    assert max(p.stat().st_size for p in committed)<50*1024**2
    assert not any(p.suffix in ['.pyc','.litertlm'] for p in committed)
    report={'raw_files_verified':count,'source_and_document_files_checked':checked,
        'largest_tracked_file_bytes':max(p.stat().st_size for p in committed),
        'tracked_candidate_files':len(committed),'document_links_valid':True,'python_source_compiles':True}
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
