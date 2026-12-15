"""Summarize same-run evidence for a V3D configuration without guessing an operator."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess


SPIRV_RECORD = re.compile(r'HPML_V3DV_SPIRV pid=(\d+) shader=([0-9a-fA-F]+) bytes=(\d+) written=(\d+) closed=(\d+)')
LOCAL_SIZE = re.compile(r'OpExecutionMode\s+%\S+\s+LocalSize\s+(\d+)\s+(\d+)\s+(\d+)')


def summarize(report, cfg5, server_lines=(), shader_dir=None):
    jobs = [j for j in report['jobs'] if j.get('association', {}).get('cfg5') == cfg5]
    shaders = sorted({j['shader_identity'] for j in jobs if j.get('shader_identity')})
    pipelines = sorted({j['pipeline_identity'] for j in jobs if j.get('pipeline_identity')})
    counts = Counter(json.dumps(j['dispatch'], sort_keys=True) for j in jobs if j.get('dispatch'))
    pids = {j['association'].get('pid') for j in jobs}
    records = {}
    for line in server_lines:
        match = SPIRV_RECORD.search(line)
        if match:
            pid, key, size, written, closed = match.groups()
            if int(pid) in pids and int(size) == int(written) and int(size) > 0 and int(closed) == 0:
                records[key.lower()] = int(size)
    modules = []
    for key in shaders:
        item = {'shader_key': key, 'status': 'same_run_spirv_unavailable'}
        path = Path(shader_dir) / (key + '.spv') if shader_dir else None
        if path and key in records and path.is_file() and path.stat().st_size == records[key]:
            item['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            item['path'] = str(path)
            try:
                dis = subprocess.run(['spirv-dis', str(path)], text=True, capture_output=True, check=True, timeout=30).stdout
                match = LOCAL_SIZE.search(dis)
                item['status'] = 'spirv_disassembled_log_and_size_match'
                item['spirv_local_size'] = list(map(int, match.groups())) if match else None
                item['spirv_disassembly'] = dis
            except (OSError, subprocess.SubprocessError) as exc:
                item.update(status='spirv_disassembly_failed', error=str(exc))
        modules.append(item)
    return {'cfg5': f'0x{cfg5:08x}', 'matched_jobs': len(jobs),
            'source_trace_sha256': report.get('trace_sha256'),
            'job_link_status': 'unconfirmed', 'shader_keys': shaders, 'pipeline_keys': pipelines,
            'dispatches': [{'dispatch': json.loads(item), 'job_count': count} for item, count in counts.items()],
            'shader_modules': modules,
            'model_operator': None, 'input_shapes': None, 'output_shapes': None, 'weight_shapes': None,
            'quantization_format': None, 'scale_layout': None,
            'limitations': ['cfg5 is a run-specific address and control word, not an operator identity.',
                'The ioctl-to-job and Mesa-to-ioctl links are unconfirmed.',
                'The driver log records SPIR-V size, not a content hash; file provenance is not independently verified.',
                'LiteRT graph node, tensor bindings, and quantization metadata are not linked to dispatches.',
                'SPIR-V is input to the driver, not the final V3D machine code.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--cfg5', required=True, type=lambda s: int(s, 0))
    parser.add_argument('--server-log', type=Path)
    parser.add_argument('--shader-dir', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve() in {p.resolve() for p in (args.report, args.server_log) if p}:
        parser.error('output must not overwrite the report or server log')
    report = json.loads(args.report.read_text())
    if args.server_log:
        with args.server_log.open(errors='replace') as log:
            evidence = summarize(report, args.cfg5, log, args.shader_dir)
    else:
        evidence = summarize(report, args.cfg5, shader_dir=args.shader_dir)
    args.out.write_text(json.dumps(evidence, indent=2) + '\n')
    print(f"{evidence['matched_jobs']} jobs; operator attribution remains unconfirmed; wrote {args.out}")


if __name__ == '__main__':
    main()
