#!/usr/bin/env python3
"""Download official evaluation splits and write lossless, uniform JSONL pairs.

IWSLT: the *test* split for zh->en (no training examples).
WMT24++: all en->zh_CN segments excluding officially flagged bad sources.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile


# Save one JSON object per line; UTF-8 preserves Chinese characters.
# Create the output directory if needed. Existing files are overwritten.
def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


# Convert one Chinese-to-English example to the common evaluation schema.
# source is model input; reference is the expected translation used for scoring.
# Accept a nested translation mapping or a direct language-to-text mapping.
# IDs use the split and accepted-row index, rather than an upstream segment ID.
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


# Convert an English-to-Simplified-Chinese example to the same schema.
# Preserve the official segment ID and document/domain metadata for traceability.
# Reject a conflicting language-pair label; allow a missing label.
# Bad-source and blank-pair filtering happens in prepare(), not here.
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


# Read the official Chinese-to-English archive without extracting files to disk.
# Match the upstream loader: test combines tst2010 through tst2015; validation
# uses dev2010. Training is deliberately excluded from this evaluation reader.
def read_iwslt_zip(archive, split):
    if split == 'test':
        subsets = [f'tst{year}' for year in range(2010, 2016)]
    elif split == 'validation':
        subsets = ['dev2010']
    else:
        raise ValueError(f'Unsupported IWSLT evaluation split: {split}')

    def segments(xml, filename):
        # Segment IDs restart in each document. Use both IDs to align the two
        # languages, rather than assuming the XML files have the same row order.
        result = {}
        for document in ET.fromstring(xml).iter('doc'):
            for segment in document.iter('seg'):
                key = (document.get('docid'), segment.get('id'))
                if None in key or key in result:
                    raise ValueError(f'Missing or duplicate IWSLT segment ID in {filename}: {key}')
                result[key] = ''.join(segment.itertext()).strip()
        if not result:
            raise ValueError(f'No IWSLT segments in {filename}')
        return result

    rows, members = [], []
    with ZipFile(archive) as zipped:
        for subset in subsets:
            translations = {}
            for language in ('zh', 'en'):
                filename = f'zh-en/IWSLT17.TED.{subset}.zh-en.{language}.xml'
                members.append(filename)
                translations[language] = segments(zipped.read(filename), filename)
            source, target = translations['zh'], translations['en']
            if source.keys() != target.keys():
                raise ValueError(f'Unmatched Chinese/English IWSLT segments in {subset}')
            # Keep source-file order and the existing sequential output ID format.
            for key, text in source.items():
                pair = iwslt_pair({'zh': text, 'en': target[key]}, len(rows), split)
                if pair['source'] and pair['reference']:
                    rows.append(pair)
    return rows, members


# Stage 1: download BOTH source datasets, normalize pairs, and save them.
# output is the prepared-data folder; split defaults to the IWSLT test split.
# include_bad controls WMT bad-source filtering. Optional revision arguments
# pin upstream versions; otherwise the current repository commit is resolved.
# The manifest records origins, filtering choices, counts, paths, and hashes.
# This function does not load the model, run inference, or compute scores.
def prepare(output, split='test', include_bad=False, revision_iwslt=None, revision_wmt=None):
    # Defer the download dependency until preparation is requested.
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'datasets': {}, 'preparation': 'official sources only; no generated dataset examples'}

    # IWSLT: Chinese input -> English reference. Listing and downloading use
    # the same resolved revision, so upstream changes cannot mix source versions.
    iwslt_repo = 'IWSLT/iwslt2017'
    iwslt_rev = revision_iwslt or api.dataset_info(iwslt_repo).sha
    filename = 'data/2017-01-trnted/texts/zh/en/zh-en.zip'
    local = hf_hub_download(repo_id=iwslt_repo, repo_type='dataset', filename=filename, revision=iwslt_rev)
    iwslt_rows, archive_members = read_iwslt_zip(local, split)
    # Save nonblank pairs, then hash the exact output bytes for later validation.
    ipath = output / f'iwslt2017_zh_en_{split}.jsonl'
    write_jsonl(ipath, iwslt_rows)
    manifest['datasets']['iwslt2017'] = {'repository': iwslt_repo, 'revision': iwslt_rev,
        'files': [filename], 'archive_members': archive_members,
        'split': split, 'direction': 'zh-en',
        'saved_rows': len(iwslt_rows), 'path': ipath.name, 'sha256': hash_file(ipath)}

    # WMT: English input -> Chinese reference. Its input is already JSONL.
    wmt_repo = 'google/wmt24pp'
    wmt_rev = revision_wmt or api.dataset_info(wmt_repo).sha
    wmt_file = 'en-zh_CN.jsonl'
    wmt_local = hf_hub_download(repo_id=wmt_repo, repo_type='dataset', filename=wmt_file, revision=wmt_rev)
    # Track bad-source exclusions separately from empty source/reference pairs.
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

    # Write the manifest after both datasets are saved. Failure earlier may leave
    # partial output files without a new complete manifest.
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


# Compute SHA-256 in 1 MiB chunks instead of reading the whole file at once.
# This detects changed bytes; it does not assess translation quality.
def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


# Stage 2: load and validate previously prepared files for requested datasets.
# Return (manifest, dataset-name -> list of translation-pair dictionaries).
# A zero limit selects every row; a positive limit takes the first N per dataset.
# Selection is deterministic and does not shuffle or randomly sample.
def load_selection(directory, names, limit=0):
    """Validate prepared files and return their selected records, grouped by dataset."""
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    selected = {}
    for name in names:
        entry = manifest['datasets'][name]
        path = (directory/entry['path']).resolve()
        # Resolve paths, then reject entries that escape the prepared-data folder.
        if not path.is_relative_to(directory.resolve()):
            raise ValueError('Dataset path escapes its prepared directory')
        # Verify the entire file against the manifest before selecting a subset.
        if hash_file(path) != entry['sha256']:
            raise ValueError(f'Dataset hash mismatch: {name}')
        pairs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        # Require a nonempty dataset and unique IDs for unambiguous predictions.
        if not pairs or len({p['id'] for p in pairs}) != len(pairs):
            raise ValueError(f'Empty dataset or duplicate IDs: {name}')
        # Validate ALL records, including those beyond the requested selection limit.
        for pair in pairs:
            if pair.get('dataset') != name or pair.get('direction') not in ('zh-en','en-zh'):
                raise ValueError(f'Invalid dataset/direction: {name}')
            if not all(isinstance(pair.get(k), str) and pair[k].strip() for k in ('id','source','reference')):
                raise ValueError(f'Missing required text/ID: {name}')
        # Apply the limit only after the complete prepared file passes validation.
        selected[name] = pairs[:limit] if limit else pairs
    return manifest, selected
