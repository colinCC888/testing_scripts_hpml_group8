"""Summarize existing HPML Vulkan layer output without inferring operator identity."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def fnv1a64(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f'{value:016x}'


def summarize(rows, shader=None, recorded_spirv_dir=None):
    """Layer fingerprints are FNV64, so equality alone is not shader identity."""
    digest = fnv1a64(shader) if shader is not None else None
    recorded = None
    if digest and recorded_spirv_dir:
        path = Path(recorded_spirv_dir) / f'{digest}.spv'
        if path.is_file():
            blob = path.read_bytes()
            recorded = {'sha256': hashlib.sha256(blob).hexdigest(),
                        'fnv64_matches_filename': fnv1a64(blob) == digest,
                        'byte_equal_to_reference': blob == shader}
    matches = []
    phases = Counter()
    labels = Counter()
    total = 0
    for row in rows:
        total += 1
        phases[row.get('phase', '')] += 1
        if row.get('label'):
            labels[row['label']] += 1
        if digest is not None and row.get('shader_hash', '').lower() == digest:
            matches.append({key: row.get(key) for key in
                            ('phase', 'pipeline', 'label', 'submit_id', 'index',
                             'grid', 'indirect', 'start', 'end', 'duration_ns')})
    return {'dispatch_count': total, 'phases': dict(phases), 'nonempty_labels': dict(labels),
            'reference_spirv_sha256': hashlib.sha256(shader).hexdigest() if shader is not None else None,
            'reference_spirv_fnv64': digest, 'recorded_spirv': recorded,
            'matching_fnv64_dispatches': matches,
            'gpu_clock_domain': 'uncalibrated',
            'limitations': ['FNV64 is not collision-resistant; the layer does not detect collisions or file replacement.',
                'No operator-to-dispatch or Vulkan-to-kernel-job identity is established.',
                'GPU timestamps must not be aligned with Perfetto clocks without calibration.',
                'The diagnostic layer waits for queue completion and changes execution overlap.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatches', required=True, type=Path)
    parser.add_argument('--reference-spirv', type=Path)
    parser.add_argument('--recorded-spirv-dir', type=Path, help='fresh same-run HPML_SPIRV_DIR from the Vulkan layer')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve() in {p.resolve() for p in (args.dispatches, args.reference_spirv) if p}:
        parser.error('output must not overwrite an input')
    shader = args.reference_spirv.read_bytes() if args.reference_spirv else None
    with args.dispatches.open() as source:
        result = summarize((json.loads(line) for line in source if line.strip()), shader, args.recorded_spirv_dir)
    with args.dispatches.open('rb') as source:
        result['dispatches_sha256'] = hashlib.file_digest(source, 'sha256').hexdigest()
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(f"Wrote {result['dispatch_count']} dispatch summary to {args.out}; operator identity unverified")


if __name__ == '__main__':
    main()
