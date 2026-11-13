#!/usr/bin/env python3
"""Download official evaluation splits and write lossless, uniform JSONL pairs.

IWSLT: the *test* split for zh->en (no training examples).
WMT24++: all en->zh_CN segments excluding officially flagged bad sources.
"""
import argparse
import hashlib
import json
from pathlib import Path


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def iwslt_pair(row, index, split):
    translation = row.get('translation', row)
    if not isinstance(translation, dict):
        raise ValueError(f'IWSLT row {index} has unexpected translation structure')
    source, reference = translation.get('zh'), translation.get('en')
    if not isinstance(source, str) or not isinstance(reference, str):
        raise ValueError(f'IWSLT row {index}: missing zh/en text')
    return {'id': f'iwslt2017-{split}-{index:06d}', 'dataset': 'iwslt2017',
            'split': split, 'direction': 'zh-en', 'source': source,
            'reference': reference, 'domain': 'ted'}


def wmt_pair(row):
    if row.get('lp') not in (None, 'en-zh_CN'):
        raise ValueError(f'Unexpected WMT language pair: {row.get("lp")}')
    source, reference = row.get('source'), row.get('target')
    if not isinstance(source, str) or not isinstance(reference, str):
        raise ValueError('WMT row lacks source or post-edited target')
    return {'id': str(row['segment_id']), 'dataset': 'wmt24pp',
            'split': 'official', 'direction': 'en-zh', 'source': source,
            'reference': reference, 'domain': row.get('domain', 'unknown'),
            'document_id': row.get('document_id'),
            'is_bad_source': bool(row.get('is_bad_source', False))}


def choose_iwslt_files(files, split):
    prefix = 'iwslt2017-zh-en/'
    candidates = [f for f in files if f.startswith(prefix) and f.endswith('.parquet')]
    # Hugging Face has used both split directories and legacy split-name files.
    # Prefer one layout; do NOT silently double-count if both coexist.
    sharded = [f for f in candidates if f'/{split}/' in f]
    legacy = [f for f in candidates if f.endswith(f'/iwslt2017-{split}.parquet')]
    matches = sharded or legacy
    if not matches:
        raise RuntimeError(f'No IWSLT {split} parquet files in repository; seen: {candidates[:12]}')
    return sorted(matches)


def prepare(output, split='test', include_bad=False, revision_iwslt=None, revision_wmt=None):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'datasets': {}, 'preparation': 'official sources only; no generated dataset examples'}

    iwslt_repo = 'IWSLT/iwslt2017'
    iwslt_rev = revision_iwslt or api.dataset_info(iwslt_repo).sha
    filenames = choose_iwslt_files(api.list_repo_files(iwslt_repo, repo_type='dataset', revision=iwslt_rev), split)
    iwslt_rows = []
    for filename in filenames:
        local = hf_hub_download(repo_id=iwslt_repo, repo_type='dataset', filename=filename, revision=iwslt_rev)
        for record in pq.read_table(local, columns=['translation']).to_pylist():
            pair = iwslt_pair(record, len(iwslt_rows), split)
            if pair['source'].strip() and pair['reference'].strip():
                iwslt_rows.append(pair)
    ipath = output / f'iwslt2017_zh_en_{split}.jsonl'
    write_jsonl(ipath, iwslt_rows)
    manifest['datasets']['iwslt2017'] = {'repository': iwslt_repo, 'revision': iwslt_rev,
        'files': filenames, 'split': split, 'direction': 'zh-en',
        'saved_rows': len(iwslt_rows), 'path': ipath.name, 'sha256': hash_file(ipath)}

    wmt_repo = 'google/wmt24pp'
    wmt_rev = revision_wmt or api.dataset_info(wmt_repo).sha
    wmt_file = 'en-zh_CN.jsonl'
    wmt_local = hf_hub_download(repo_id=wmt_repo, repo_type='dataset', filename=wmt_file, revision=wmt_rev)
    wmt_rows, filtered, empty = [], 0, 0
    with open(wmt_local, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('is_bad_source', False) and not include_bad:
                filtered += 1
                continue
            pair = wmt_pair(record)
            if not pair['source'].strip() or not pair['reference'].strip():
                empty += 1
                continue
            wmt_rows.append(pair)
    wpath = output / 'wmt24pp_en_zh_CN.jsonl'
    write_jsonl(wpath, wmt_rows)
    manifest['datasets']['wmt24pp'] = {'repository': wmt_repo, 'revision': wmt_rev,
        'files': [wmt_file], 'split': 'official (stored as train in Hugging Face)',
        'direction': 'en-zh', 'exclude_bad_source': not include_bad,
        'filtered_bad_source': filtered, 'filtered_empty': empty,
        'saved_rows': len(wmt_rows), 'path': wpath.name, 'sha256': hash_file(wpath)}

    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_selection(directory, names, limit=0):
    """Validate prepared files and return their selected records, grouped by dataset."""
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    selected = {}
    for name in names:
        entry = manifest['datasets'][name]
        path = (directory/entry['path']).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError('Dataset path escapes its prepared directory')
        if hash_file(path) != entry['sha256']:
            raise ValueError(f'Dataset hash mismatch: {name}')
        pairs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not pairs or len({p['id'] for p in pairs}) != len(pairs):
            raise ValueError(f'Empty dataset or duplicate IDs: {name}')
        for pair in pairs:
            if pair.get('dataset') != name or pair.get('direction') not in ('zh-en','en-zh'):
                raise ValueError(f'Invalid dataset/direction: {name}')
            if not all(isinstance(pair.get(k), str) and pair[k].strip() for k in ('id','source','reference')):
                raise ValueError(f'Missing required text/ID: {name}')
        selected[name] = pairs[:limit] if limit else pairs
    return manifest, selected
