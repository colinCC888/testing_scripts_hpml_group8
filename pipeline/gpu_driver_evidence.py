"""Extract shader and direct-dispatch records from an instrumented V3DV log."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .gpu_shader_map import CSD_LOG, DISPATCH_LOG, PIPELINE_LOG


def extract(lines, shader):
    """Join same-process Mesa pipeline records; records describe command creation."""
    rows = list(lines)
    pipelines = set()
    for row in rows:
        match = PIPELINE_LOG.search(row)
        if match and match.group(3).lower() == shader:
            pipelines.add((int(match.group(1)), match.group(2).lower()))
    records = Counter()
    for row in rows:
        match, details = CSD_LOG.search(row), DISPATCH_LOG.search(row)
        if not match or not details:
            continue
        pid, cfg5, cfg6, pipeline = match.groups()
        if (int(pid), pipeline.lower()) not in pipelines:
            continue
        values = details.groups()
        entry = {'pid': int(pid), 'cfg5': '0x' + cfg5.lower(), 'cfg6': '0x' + cfg6.lower(),
                 'pipeline': pipeline.lower(), 'local_size': list(map(int, values[:3])),
                 'group_count': list(map(int, values[3:6])) if values[9] == 'direct' else None,
                 'group_base': list(map(int, values[6:9])) if values[9] == 'direct' else None,
                 'kind': values[9]}
        records[json.dumps(entry, sort_keys=True)] += 1
    return {'shader_key': shader, 'pipeline_records': [list(x) for x in sorted(pipelines)],
            'dispatch_records': [{'record': json.loads(value), 'count': count} for value, count in records.items()],
            'scope': 'driver command-creation records; no direct kernel job or LiteRT graph-node ID',
            'limitations': ['Indirect template counts are not actual dispatch counts.',
                            'A creation record alone does not establish command submission or completion.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-log', type=Path, required=True)
    parser.add_argument('--shader', required=True)
    parser.add_argument('--spirv-dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch('[a-fA-F0-9]{64}', args.shader):
        parser.error('shader must be a 64-digit hexadecimal stage key')
    if args.out.resolve() == args.server_log.resolve():
        parser.error('output must not overwrite the server log')
    shader = args.shader.lower()
    with args.server_log.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    with args.server_log.open(errors='replace') as source:
        result = extract(source, shader)
    result['server_log_sha256'] = digest
    if args.spirv_dir:
        path = args.spirv_dir / (shader + '.spv')
        if path.is_file():
            result['spirv_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            result['spirv_provenance'] = 'file at supplied path; log does not contain content hash'
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(f"Wrote {len(result['dispatch_records'])} distinct driver records to {args.out}")


if __name__ == '__main__':
    main()
