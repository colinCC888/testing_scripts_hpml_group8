"""Investigate V3D GPU jobs from an existing Perfetto trace (no capture changes)."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import re
from pathlib import Path
import statistics
import subprocess

# Kernel 6.18 emits ioctl before it queues a CSD job. The DRM run callback
# emits the hardware submit on its worker. No direct ioctl/hardware ID exists.
SQL = """SELECT e.name, e.ts, e.utid, t.tid, p.pid,
 extract_arg(e.arg_set_id, 'dev') AS dev,
 extract_arg(e.arg_set_id, 'seqno') AS seqno,
 extract_arg(e.arg_set_id, 'cfg5') AS cfg5,
 extract_arg(e.arg_set_id, 'cfg6') AS cfg6,
 extract_arg(e.arg_set_id, 'name') AS queue,
 extract_arg(e.arg_set_id, 'client_id') AS client,
 extract_arg(e.arg_set_id, 'fence_context') AS context,
 extract_arg(e.arg_set_id, 'fence_seqno') AS fence
 FROM ftrace_event e LEFT JOIN thread t USING (utid) LEFT JOIN process p USING (upid)
 WHERE e.name IN ('v3d_submit_csd_ioctl', 'v3d_submit_csd', 'v3d_csd_irq',
 'v3d_reset_begin', 'v3d_reset_end', 'drm_sched_job_queue',
 'drm_sched_job_run', 'drm_sched_job_done') ORDER BY e.ts, e.id"""
LOSS_SQL = """SELECT name, value FROM stats WHERE value > 0 AND
 (severity IN ('error','data_loss') OR name GLOB '*overrun*delta' OR
 name GLOB '*dropped*delta' OR name GLOB '*chunks_overwritten*' OR name GLOB '*chunks_discarded*')"""


def number(value):
    if value is None or value in ('', '[NULL]'):
        return None
    return int(value, 0)


def percentile(values, p):
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def analyze(rows, threshold_ns=400_000_000, loss_stats=None):
    """Build conservative per-thread ioctl→queue and worker run→submit chains.

    Associations are evidence, not identity proof: ioctl carries no fence or
    client ID and a scheduler trace may omit a failed/retried submission.
    """
    counts = Counter()
    pending_ioctl = {}
    ioctls = []
    queue_to_ioctl = {}
    queue_times = {}
    done_times = {}
    active_run = {}
    submit_to_queue = {}
    pending_submit = {}
    duplicate_seq = set()
    seen_seq = set()
    reused_seq = set()
    duplicate_runs = set()
    jobs = []
    resets = []
    clients = set()
    submitters = set()
    hardware_devices = set()
    scheduler_devices = set()

    def finish_ioctl(utid):
        item = pending_ioctl.pop(utid, None)
        if item is None:
            return
        if len(item['queues']) == 1:
            key = item['queues'][0]
            if key in queue_to_ioctl:
                queue_to_ioctl[key] = None
                counts['duplicate_queue_ids'] += 1
            else:
                queue_to_ioctl[key] = item
        else:
            counts['ioctls_without_one_csd_queue'] += 1

    for row in rows:
        name = row['name']
        ts = number(row['ts'])
        utid = number(row.get('utid'))
        dev = row.get('dev')
        counts[name] += 1
        if name == 'v3d_submit_csd_ioctl':
            finish_ioctl(utid)
            item = {'ts': ts, 'dev': number(dev), 'utid': utid,
                    'tid': number(row.get('tid')), 'pid': number(row.get('pid')),
                    'cfg5': number(row.get('cfg5')), 'cfg6': number(row.get('cfg6')),
                    'queues': []}
            ioctls.append(item)
            pending_ioctl[utid] = item
            submitters.add((item['pid'], item['tid']))
            hardware_devices.add(item['dev'])
        elif name == 'drm_sched_job_queue' and row.get('queue') == 'v3d_csd':
            key = (number(row.get('context')), number(row.get('fence')))
            if key in queue_times:
                queue_times[key] = None
            else:
                queue_times[key] = ts
            scheduler_devices.add(dev)
            clients.add(number(row.get('client')))
            item = pending_ioctl.get(utid)
            if item is not None and None not in key:
                item['queues'].append(key)
            else:
                counts['csd_queues_without_prior_ioctl'] += 1
        elif name == 'drm_sched_job_run':
            # A new callback ends the previous callback's possible association.
            active_run[utid] = ((number(row.get('context')), number(row.get('fence'))),
                                row.get('queue'), dev, number(row.get('client')), ts)
        elif name == 'drm_sched_job_done':
            key = (number(row.get('context')), number(row.get('fence')))
            if None not in key:
                done_times[key] = None if key in done_times else ts
        elif name == 'v3d_submit_csd':
            seq, device = number(row.get('seqno')), number(dev)
            hardware_devices.add(device)
            key = (device, seq)
            if None in key:
                counts['missing_device_or_seqno'] += 1
                continue
            if key in seen_seq:
                reused_seq.add(key)
            seen_seq.add(key)
            if key in pending_submit:
                duplicate_seq.add(key)
            else:
                pending_submit[key] = ts
            run = active_run.pop(utid, None)
            if run and run[1] == 'v3d_csd' and run[0] in submit_to_queue:
                duplicate_runs.add(run[0])
            if run and run[1] == 'v3d_csd' and None not in run[0] and run[0] not in submit_to_queue:
                submit_to_queue[run[0]] = {'device': device, 'seqno': seq, 'run_ts': run[4],
                                            'scheduler_device': run[2], 'client_id': run[3]}
            else:
                counts['submits_without_unique_csd_run'] += 1
        elif name == 'v3d_csd_irq':
            key = (number(dev), number(row.get('seqno')))
            start = pending_submit.pop(key, None)
            if key in duplicate_seq:
                duplicate_seq.discard(key)
                counts['ambiguous_duplicate_submits'] += 1
            elif start is None or ts < start:
                counts['unmatched_irqs'] += 1
            else:
                jobs.append({'device': key[0], 'seqno': key[1], 'submit_ts': start,
                             'irq_ts': ts, 'duration_ns': ts-start})
        elif name in ('v3d_reset_begin', 'v3d_reset_end'):
            resets.append({'ts': ts, 'device': number(dev), 'name': name})
    for utid in list(pending_ioctl):
        finish_ioctl(utid)
    counts['unmatched_submits'] = len(pending_submit)
    counts['reused_hardware_sequences'] = len(reused_seq)
    counts['repeated_scheduler_runs'] = len(duplicate_runs)
    hardware_devices.discard(None)
    scheduler_devices.discard(None)
    clients.discard(None)
    submitters.discard((None, None))
    unique_device = len(hardware_devices) == len(scheduler_devices) == 1
    loss_stats = loss_stats if loss_stats is not None else [{'name': 'loss_check_not_performed'}]
    gpu_loss_stats = [row for row in loss_stats if row.get('name') != 'perf_samples_skipped']
    jobs_by_key = {(j['device'], j['seqno']): j for j in jobs}
    ambiguous = set()
    for fence, run in submit_to_queue.items():
        if fence in duplicate_runs or (run['device'], run['seqno']) in reused_seq:
            continue
        job = jobs_by_key.get((run['device'], run['seqno']))
        ioctl = queue_to_ioctl.get(fence)
        if not job or not ioctl or ioctl['dev'] != run['device']:
            continue
        if 'association' in job:
            ambiguous.add((job['device'], job['seqno']))
            continue
        job['association'] = {'status': 'unconfirmed',
            'confidence': 'thread_and_fence_chain' if unique_device and len(clients) == 1 and len(submitters) == 1 and not gpu_loss_stats else 'limited',
            'ioctl_ts': ioctl['ts'], 'pid': ioctl['pid'], 'tid': ioctl['tid'],
            'cfg5': ioctl['cfg5'], 'cfg6': ioctl['cfg6'],
            'fence_context': fence[0], 'fence_seqno': fence[1], **run}
        queued = queue_times.get(fence)
        done = done_times.get(fence)
        job['association']['queue_ts'] = queued
        job['association']['done_ts'] = done
        job['association']['queue_to_run_ns'] = run['run_ts'] - queued if queued is not None and run['run_ts'] >= queued else None
        job['association']['run_to_done_ns'] = done - run['run_ts'] if done is not None and done >= run['run_ts'] else None
    for job in jobs:
        if (job['device'], job['seqno']) in ambiguous:
            job.pop('association', None)
        if 'association' not in job:
            job['association'] = {'status': 'unconfirmed', 'confidence': 'unmatched'}
        job['shader_identity'] = None
        job['pipeline_identity'] = None
        job['model_operation'] = None
    mapped = [j for j in jobs if j['association'].get('cfg5') is not None]
    groups = defaultdict(list)
    for job in mapped:
        groups[job['association']['cfg5']].append(job['duration_ns'])
    total_ns = sum(j['duration_ns'] for j in jobs)
    ranking = []
    for cfg5, durations in groups.items():
        group_total = sum(durations)
        ranking.append({'cfg5_raw': f'0x{cfg5:08x}', 'count': len(durations),
                        'median_ms': statistics.median(durations)/1e6,
                        'p90_ms': percentile(durations, .9)/1e6,
                        'max_ms': max(durations)/1e6, 'total_ms': group_total/1e6,
                        'over_400ms': sum(d > 400_000_000 for d in durations),
                        'share_of_paired_time_pct': 100*group_total/total_ns if total_ns else 0,
                        'association_status': 'unconfirmed'})
    ranking.sort(key=lambda x: x['total_ms'], reverse=True)
    slow = [j for j in jobs if j['duration_ns'] >= threshold_ns]
    slow.sort(key=lambda j: j['submit_ts'])
    gaps = [b['seqno']-a['seqno'] for a,b in zip(slow, slow[1:]) if a['device'] == b['device']]
    return {'job_pairing_status': 'paired' if jobs else 'no_pairs',
            'shader_identification_status': 'unconfirmed', 'operator_identification_status': 'unavailable',
            'event_counts': dict(counts), 'loss_stats': loss_stats,
            'hardware_devices': sorted(hardware_devices), 'scheduler_devices': sorted(scheduler_devices),
            'clients': sorted(clients), 'submitters': sorted(submitters, key=str),
            'ioctl_count': len(ioctls), 'unique_cfg5_values': len({x['cfg5'] for x in ioctls}),
            'paired_jobs': len(jobs), 'associated_jobs': len(mapped), 'slow_threshold_ns': threshold_ns,
            'slow_jobs': slow, 'slow_seqno_gaps': gaps, 'config_ranking': ranking,
            'jobs': jobs, 'reset_events': resets,
            'limitations': ['Thread and fence links are inferred; no shared ioctl-to-fence identifier.',
                            'A traced ioctl can fail; lost events, concurrent work, or retries can mislead.',
                            'Hardware and scheduler device names are not directly joined; multiple devices lower confidence.',
                            'Raw cfg5 includes control bits and is not a shader hash or operator name.',
                            'Execution intervals are hardware submit-to-IRQ, not pure shader execution.']}



CSD_LOG = re.compile(r'HPML_V3DV_CSD pid=(\d+) cfg5=([0-9a-fA-F]{8}) cfg6=([0-9a-fA-F]{8}) pipeline=([0-9a-fA-F]+)')
PIPELINE_LOG = re.compile(r'HPML_V3DV_PIPELINE pid=(\d+) pipeline=([0-9a-fA-F]+) shader=([0-9a-fA-F]+)')
DISPATCH_LOG = re.compile(r'local=(\d+),(\d+),(\d+) groups=(\d+),(\d+),(\d+) '
                          r'base=(\d+),(\d+),(\d+) kind=(direct|indirect_template)')


def attach_mesa_log(report, lines):
    """Join same-run diagnostic keys; reject cfg address reuse or key conflicts."""
    config_keys = defaultdict(set)
    shader_keys = defaultdict(set)
    dispatches = defaultdict(set)
    for line in lines:
        match = CSD_LOG.search(line)
        if match:
            pid, cfg5, cfg6, pipeline = match.groups()
            if int(pipeline, 16):
                config_keys[(int(pid), int(cfg5, 16))].add(pipeline.lower())
                detail = DISPATCH_LOG.search(line)
                if detail:
                    values = detail.groups()
                    dispatches[(int(pid), int(cfg5, 16), int(cfg6, 16), pipeline.lower())].add(
                        tuple(map(int, values[:9])) + (values[9],))
        match = PIPELINE_LOG.search(line)
        if match:
            pid, pipeline, shader = match.groups()
            if int(pipeline, 16) and int(shader, 16):
                shader_keys[(int(pid), pipeline.lower())].add(shader.lower())
    statuses = Counter()
    for job in report['jobs']:
        association = job['association']
        pid, cfg5 = association.get('pid'), association.get('cfg5')
        keys = config_keys.get((pid, cfg5), set())
        if len(keys) != 1:
            status = 'ambiguous_cfg5' if keys else 'no_matching_mesa_record'
        else:
            pipeline = next(iter(keys))
            stages = shader_keys.get((pid, pipeline), set())
            if len(stages) != 1:
                status = 'ambiguous_shader_key' if stages else 'no_shader_key'
            else:
                job['pipeline_identity'] = pipeline
                job['shader_identity'] = next(iter(stages))
                status = 'mesa_keys_observed_job_link_unconfirmed'
                options = dispatches.get((pid, cfg5, association.get('cfg6'), pipeline), set())
                if len(options) == 1:
                    values = next(iter(options))
                    job['dispatch'] = {'local_size': list(values[:3]),
                        'group_count': list(values[3:6]) if values[9] == 'direct' else None,
                        'group_base': list(values[6:9]) if values[9] == 'direct' else None,
                        'status': 'recorded_direct_unconfirmed_job_link' if values[9] == 'direct' else 'indirect_runtime_counts_unavailable'}
                elif len(options) > 1:
                    job['dispatch'] = {'status': 'ambiguous_reused_configuration'}
        job['shader_mapping_status'] = status
        statuses[status] += 1
    report['mesa_key_mapping'] = {'status': 'diagnostic_only', 'jobs_by_status': dict(statuses),
        'cfg5_conflicts': sum(len(keys) > 1 for keys in config_keys.values()),
        'dispatch_conflicts': sum(len(values) > 1 for values in dispatches.values()),
        'pipeline_shader_conflicts': sum(len(keys) > 1 for keys in shader_keys.values()),
        'limitations': ['Mesa log must originate from the exact trace run.',
                        'A unique address/key in the log does not establish ioctl-to-job identity.',
                        'Shader key identifies a Mesa shader stage, not a Gemma operation.']}
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--processor', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--slow-ms', type=float, default=400)
    parser.add_argument('--mesa-log', type=Path, help='server.log from the same run with instrumented V3DV')
    parser.add_argument('--annotated-trace', type=Path, help='write a labeled copy of the Perfetto trace')
    args = parser.parse_args()
    if args.slow_ms < 0:
        parser.error('threshold must be nonnegative')
    if args.annotated_trace and not args.mesa_log:
        parser.error('--annotated-trace requires a same-run --mesa-log')
    paths = [args.trace.resolve(), args.out.resolve()]
    if args.annotated_trace:
        paths.append(args.annotated_trace.resolve())
    if len(set(paths)) != len(paths):
        parser.error('trace, report and annotated output must be different files')
    def query(sql):
        result = subprocess.run([args.processor, '-Q', sql, str(args.trace)],
                                capture_output=True, text=True, timeout=240, check=True)
        return csv.DictReader(io.StringIO(result.stdout))
    loss = list(query(LOSS_SQL))
    report = analyze(query(SQL), int(args.slow_ms * 1e6), loss)
    with args.trace.open('rb') as stream:
        report['trace_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if args.mesa_log:
        with args.mesa_log.open(encoding='utf-8', errors='replace') as stream:
            attach_mesa_log(report, stream)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    if args.annotated_trace:
        from .gpu_operation_trace import clock_id, write_trace
        count = write_trace(args.trace, args.annotated_trace, report, clock_id(args.processor, args.trace))
        print(f'Wrote {count} inferred GPU operation slices to {args.annotated_trace}')
    print(f"{report['paired_jobs']} paired jobs, {report['associated_jobs']} unconfirmed associations, "
          f"{len(report['slow_jobs'])} slow jobs; wrote {args.out}")


if __name__ == '__main__':
    main()
