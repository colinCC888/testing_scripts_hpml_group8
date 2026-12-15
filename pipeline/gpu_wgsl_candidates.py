"""Extract candidate WGSL records from a local ML Drift program cache.

Candidate matching is textual and does not establish a GPU job or graph-node link.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import mmap
from pathlib import Path
import struct


def candidates(data, terms):
    matches = defaultdict(list)
    pos = 0
    marker = b'enable f16;'
    while True:
        pos = data.find(marker, pos)
        if pos < 0:
            break
        if pos >= 4:
            size = struct.unpack_from('<I', data, pos - 4)[0]
            if 0 < size <= 1_000_000 and pos + size <= len(data):
                source = data[pos:pos + size]
                if b'@compute' in source and all(term in source for term in terms):
                    try:
                        source.decode('utf-8')
                    except UnicodeDecodeError:
                        pass
                    else:
                        key = hashlib.sha256(source).hexdigest()
                        matches[key].append((pos, size))
        pos += len(marker)
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--term', action='append', required=True, help='text that must occur in candidate shader; repeatable')
    parser.add_argument('--out-dir', required=True, type=Path, help='new output directory')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with args.cache.open('rb') as stream:
        cache_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            found = candidates(data, [term.encode('utf-8') for term in args.term])
            entries = []
            for digest, positions in sorted(found.items()):
                offset, size = positions[0]
                name = f'{digest}.wgsl'
                (args.out_dir / name).write_bytes(data[offset:offset + size])
                entries.append({'sha256': digest, 'path': name,
                                'record_offsets': [position for position, _ in positions], 'bytes': size})
        finally:
            data.close()
    result = {'cache_sha256': cache_sha, 'terms': args.term, 'candidates': entries,
              'status': 'textual_candidates_only',
              'limitation': 'Cache contents may come from a different backend or run; no GPU job or model-node link is established.'}
    (args.out_dir / 'candidates.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'Wrote {len(entries)} candidate shader sources to {args.out_dir}; no job identity established')


if __name__ == '__main__':
    main()
