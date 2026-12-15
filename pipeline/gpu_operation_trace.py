"""Append inferred V3D operation tracks to a copy of a Perfetto trace.

Requires a same-run gpu_shader_map report and instrumented Mesa log. The
original trace is never modified. Labels describe analyzed shader code; they
are not native LiteRT operator names.
"""
import argparse
import csv
import hashlib
import heapq
import io
import json
from pathlib import Path
import secrets
import subprocess

# Stage key was independently inspected in diagnostics/shaders/README.md.
LABELS = {
    '17be8d455b2bee1fbf0ed33a3b7c75763a32f1df22d9136b8778e6e3cd2fe2f8':
        'Inferred: 2-bit dequantize + dot product + tanh',
}


def varint(value):
    if value < 0:
        raise ValueError('protobuf integers must be nonnegative')
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def uint(field, value):
    return varint(field << 3) + varint(value)


def blob(field, value):
    value = value.encode() if isinstance(value, str) else value
    return varint((field << 3) | 2) + varint(len(value)) + value


def packet(body):
    # Trace.packet = 1; TracePacket wraps each TrackEvent/TrackDescriptor.
    return blob(1, body)


def event(ts, clock, sequence, track, typ, name=None, args=None):
    track_event = uint(9, typ) + uint(11, track)
    if name is not None:
        track_event += blob(23, name) + blob(22, 'inferred_gpu_operation')
    for key, value in (args or {}).items():
        if value is not None:
            annotation = blob(10, key) + blob(6, str(value))
            track_event += blob(4, annotation)
    return packet(uint(8, ts) + uint(58, clock) + uint(10, sequence) + blob(11, track_event))


def read_varint(data, offset):
    value = shift = 0
    while offset < len(data) and shift < 70:
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if not byte & 128:
            return value, offset
        shift += 7
    raise ValueError('Malformed protobuf varint')


def fields(data):
    pos = 0
    while pos < len(data):
        key, pos = read_varint(data, pos)
        wire, field = key & 7, key >> 3
        if wire == 0:
            value, pos = read_varint(data, pos)
        elif wire == 2:
            length, pos = read_varint(data, pos)
            if pos + length > len(data):
                raise ValueError('Truncated protobuf field')
            value = data[pos:pos+length]
            pos += length
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = data[pos:pos+size]
            if len(value) != size:
                raise ValueError('Truncated protobuf field')
            pos += size
        else:
            raise ValueError(f'Unsupported protobuf wire type {wire}')
        yield field, wire, value


def trace_packets(stream):
    while True:
        key = stream.read(1)
        if not key:
            return
        if key != b'\x0a':
            raise ValueError('Unexpected top-level Perfetto trace field')
        length_bytes = bytearray()
        while True:
            byte = stream.read(1)
            if not byte or len(length_bytes) >= 10:
                raise ValueError('Truncated trace packet length')
            length_bytes += byte
            if byte[0] < 128:
                break
        length, _ = read_varint(length_bytes, 0)
        payload = stream.read(length)
        if len(payload) != length:
            raise ValueError('Truncated trace packet')
        yield key + length_bytes + payload, payload


def ftrace_timestamps(payload):
    for field, wire, value in fields(payload):
        if field in (50, 133):
            raise ValueError('Compressed trace packets are not supported')
        if field != 1 or wire != 2:
            continue
        bundle = list(fields(value))
        if any(n == 5 and w == 0 and v != 0 for n, w, v in bundle):
            raise ValueError('Non-boottime ftrace clock is not supported')
        for n, w, raw_event in bundle:
            if n == 2 and w == 2:
                for event_field, event_wire, event_value in fields(raw_event):
                    if event_field == 1 and event_wire == 0:
                        yield event_value
                        break


def clock_id(processor, trace):
    sql = "SELECT int_value FROM metadata WHERE name = 'trace_time_clock_id'"
    r = subprocess.run([processor, '-Q', sql, str(trace)], text=True,
                       capture_output=True, timeout=120, check=True)
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    if len(rows) != 1 or rows[0]['int_value'] != '6':
        raise ValueError('Trace clock is not BOOTTIME; cannot safely align operation labels')
    return int(rows[0]['int_value'])


def write_trace(trace, output, report, clock):
    if trace.resolve() == output.resolve():
        raise ValueError('Output must differ from the original trace')
    with trace.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if report.get('trace_sha256') != digest:
        raise ValueError('Report does not match this trace; regenerate it with gpu_shader_map')
    mapping = report.get('mesa_key_mapping') or {}
    if not mapping.get('jobs_by_status', {}).get('mesa_keys_observed_job_link_unconfirmed'):
        raise ValueError('No matching same-run Mesa shader keys; check the instrumented server log')
    if any(row.get('name') != 'perf_samples_skipped' for row in report.get('loss_stats', [])):
        raise ValueError('Trace reports data loss; refusing to label uncertain job associations')
    jobs = sorted(report.get('jobs', []), key=lambda j: (j['submit_ts'], j['irq_ts']))
    if not jobs:
        raise ValueError('Report contains no GPU jobs')
    # Allocate non-overlapping tracks rather than nesting unrelated GPU jobs.
    tracks, free, active, scheduled = [], [], [], []
    for job in jobs:
        start, end = int(job['submit_ts']), int(job['irq_ts'])
        if start < 0 or end <= start:
            raise ValueError('Invalid GPU interval')
        while active and active[0][0] <= start:
            _, lane = heapq.heappop(active)
            heapq.heappush(free, lane)
        if free:
            lane = heapq.heappop(free)
        else:
            lane = len(tracks)
            tracks.append(secrets.randbits(63) or 1)
        heapq.heappush(active, (end, lane))
        scheduled.append((start, end, lane, job))
    sequence = secrets.randbelow(2**31-1) + 2**31
    endpoints = {}
    for start, end, lane, job in scheduled:
        endpoints.setdefault(start, []).append((1, lane, job))
        endpoints.setdefault(end, []).append((0, lane, job))
    # Interleave labels with their original ftrace events. Appending older
    # timestamped packets at EOF causes Perfetto's streaming sorter to drop them.
    dest = output.open('xb')
    try:
        with dest, trace.open('rb') as source:
            for lane, track in enumerate(tracks):
                desc = uint(1, track) + blob(2, f'V3D operations (inferred) {lane+1}')
                dest.write(packet(uint(10, sequence) + blob(60, desc)))
            for frame, payload in trace_packets(source):
                for ts in sorted(set(ftrace_timestamps(payload)) & endpoints.keys()):
                    for phase, lane, job in sorted(endpoints.pop(ts), key=lambda x: (x[0], x[1])):
                        if phase == 0:
                            dest.write(event(ts, clock, sequence, tracks[lane], 2))
                            continue
                        association = job.get('association', {})
                        shader = job.get('shader_identity')
                        valid = (job.get('shader_mapping_status') == 'mesa_keys_observed_job_link_unconfirmed'
                                 and association.get('confidence') == 'thread_and_fence_chain')
                        name = LABELS.get(shader, 'V3D compute (operation unknown)') if valid else 'V3D compute (association unknown)'
                        args = {'hardware_seqno': job.get('seqno'), 'device': job.get('device'),
                                'cfg5': f"0x{association['cfg5']:08x}" if association.get('cfg5') is not None else None,
                                'shader_stage_key': shader, 'pipeline_key': job.get('pipeline_identity'),
                                'job_to_shader': 'inferred, not confirmed',
                                'model_operator': 'unknown', 'interval': 'hardware submit to IRQ'}
                        dest.write(event(ts, clock, sequence, tracks[lane], 1, name, args))
                dest.write(frame)
            if endpoints:
                raise ValueError(f'{len(endpoints)} event timestamps were not found in raw ftrace')
    except Exception:
        # The file was created exclusively by this invocation.
        if output.exists():
            output.unlink()
        raise
    return len(jobs)


def run_for_capture(out, processor):
    """Opt-in postprocessing after GPU capture; inference and raw trace stay intact."""
    import sys
    out = Path(out)
    report = out / 'gpu_shader_map.json'
    labeled = out / 'trace.operations.perfetto-trace'
    command = [sys.executable, '-m', 'pipeline.gpu_shader_map',
               '--trace', str(out / 'trace.perfetto-trace'),
               '--mesa-log', str(out / 'server.log'), '--processor', str(processor),
               '--out', str(report), '--annotated-trace', str(labeled)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=480)
        if result.returncode:
            return {'status': 'failed', 'error': (result.stderr or result.stdout)[-2000:]}
        return {'status': 'complete', 'trace': labeled.name, 'report': report.name,
                'scope': 'inferred shader computation; native model operator unknown'}
    except (OSError, subprocess.SubprocessError) as exc:
        return {'status': 'failed', 'error': str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--processor', required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    count = write_trace(args.trace, args.output, report, clock_id(args.processor, args.trace))
    print(f'Wrote {count} inferred GPU operation slices to {args.output}')


if __name__ == '__main__':
    main()
