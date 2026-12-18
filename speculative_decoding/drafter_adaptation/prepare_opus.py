"""Make a small, separate ranking-distillation corpus from OPUS-100 train."""
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = 'Helsinki-NLP/opus-100'
OFFSETS = [10000, 92000, 201300, 405800, 684000, 902100]
SIZES = {('en-zh', 'train'): 96, ('zh-en', 'train'): 32,
         ('en-zh', 'valid'): 16, ('zh-en', 'valid'): 16}


def normalized(text):
    return re.sub(r'\W+', '', text.casefold())


def fetch(endpoint, query=None):
    address = endpoint + ('?' + urlencode(query) if query is not None else '')
    with urlopen(address, timeout=35) as response:
        return json.load(response)


heldout = {normalized(row['source']) for row in map(json.loads, Path('drafter-distill/eval.jsonl').read_text().splitlines())}
source = fetch('https://huggingface.co/api/datasets/' + DATASET)
rows = []
for offset in OFFSETS:
    page = fetch('https://datasets-server.huggingface.co/rows',
                 dict(dataset=DATASET, config='en-zh', split='train', offset=offset, length=100))
    rows.extend(page['rows'])
random.Random(20261130).shuffle(rows)
used_ids = set()
seen = set(heldout)
result = []
for (direction, split), count in SIZES.items():
    lang, other = direction.split('-')
    saved = 0
    for row in rows:
        index = row['row_idx']
        if index in used_ids:
            continue
        pair = row['row']['translation']
        text = pair[lang].strip()
        key = normalized(text)
        lower, upper = (40, 320) if lang == 'en' else (12, 140)
        if key in seen or not lower <= len(text) <= upper or not pair[other].strip():
            continue
        result.append({'id': f'opus100-{index}', 'direction': direction, 'split': split,
                       'source': text, 'reference': pair[other]})
        seen.add(key)
        used_ids.add(index)
        saved += 1
        if saved == count:
            break
    assert saved == count
random.Random(20261131).shuffle(result)
path = Path('drafter-distill/opus.jsonl')
path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in result))
meta = {'dataset': DATASET, 'reported_hub_revision': source['sha'], 'subset': 'en-zh',
        'upstream_split': 'train', 'offsets': OFFSETS,
        'sizes': {f'{d}:{s}': n for (d,s),n in SIZES.items()},
        'normalized_source_exact_dedup': True, 'sha256': sha256(path.read_bytes()).hexdigest()}
Path('drafter-distill/opus-selection.json').write_text(json.dumps(meta, indent=2) + '\n')
