"""Extract request-scoped CPU and GPU hotspots from full captures."""
from bisect import bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
import re
import subprocess


PERF_SAMPLE = re.compile(r'^\s*(\d+)\s+(\d+\.\d+):\s+(\d+)\s+(.+?)\s*$')


def request_windows(trial_id, markers):
    prefix = f'pipeline:request:{trial_id}:'
    windows = []
    for marker in markers:
        if marker['name'].startswith(prefix):
            dataset = marker['name'][len(prefix):].split(':', 1)[0]
            windows.append((marker['start_monotonic_ns'], marker['end_monotonic_ns'], dataset))
    return sorted(windows)


def cpu_hotspots(capture, windows):
    result = subprocess.run(
        [capture.perf, 'script', '--ns', '-F', 'pid,time,period,sym',
         '-i', str(capture.out / 'perf.data')],
        capture_output=True, text=True, check=True, timeout=120,
    )
    starts = [start for start, _, _ in windows]
    native_pids = set(capture.native_pids)
    weights = defaultdict(Counter)
    samples = Counter()
    for line in result.stdout.splitlines():
        match = PERF_SAMPLE.fullmatch(line)
        if not match:
            continue
        pid, seconds, period, symbol = match.groups()
        if int(pid) not in native_pids or int(period) <= 0:
            continue
        tick = int(Decimal(seconds) * 1_000_000_000)
        index = bisect_right(starts, tick) - 1
        if index >= 0 and tick < windows[index][1]:
            dataset = windows[index][2]
            weights[dataset][symbol] += int(period)
            samples[dataset] += 1
    return dict(weights), dict(samples)


def merged_duration(intervals):
    total = 0
    end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def gpu_hotspots(capture, windows, offset):
    pids = ','.join(str(int(pid)) for pid in capture.native_pids) or '-1'
    # A context shared by multiple process owners is ambiguous.
    slices = capture.query(f"""
        SELECT g.name, g.ts, g.dur
        FROM gpu_slice g
        JOIN (
            SELECT context_id FROM gpu_context
            WHERE pid IS NOT NULL
            GROUP BY context_id
            HAVING COUNT(DISTINCT pid) = 1 AND MIN(pid) IN ({pids})
        ) context USING (context_id)
        WHERE g.dur > 0
    """)
    starts = [start for start, _, _ in windows]
    stages = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    execution_intervals = []
    for row in slices:
        start = int(row['ts']) - offset
        end = start + int(row['dur'])
        first = max(0, bisect_right(starts, start) - 1)
        for index in range(first, len(windows)):
            window_start, window_end, dataset = windows[index]
            if window_start >= end:
                break
            left, right = max(start, window_start), min(end, window_end)
            if left < right:
                stages[dataset][row['name'] or '[unknown]'].append((left, right))
                counts[dataset] += 1
                execution_intervals.append((left, right))
    durations = {dataset: {name: merged_duration(intervals) for name, intervals in values.items()}
                 for dataset, values in stages.items()}
    request_time = merged_duration((start, end) for start, end, _ in windows)
    coverage = None
    if execution_intervals and request_time:
        coverage = 100 * merged_duration(execution_intervals) / request_time
    return durations, dict(counts), coverage


def summarize_capture(capture, trial_id, profile):
    """Return raw per-symbol weights and per-stage durations for later aggregation."""
    summary = {'cpu_status': 'not_requested', 'gpu_status': 'not_requested',
               'cpu_cycle_weights': {}, 'gpu_stage_ns': {},
               'cpu_sample_counts': {}, 'gpu_slice_window_counts': {}}
    if not capture.full:
        return summary
    windows = request_windows(trial_id, capture.markers)
    if profile['status'] != 'complete' or not windows:
        summary['cpu_status'] = 'unusable_capture'
        if capture.v3d_gpu:
            summary['gpu_status'] = 'unusable_capture'
        return summary
    try:
        weights, counts = cpu_hotspots(capture, windows)
        summary['cpu_cycle_weights'] = weights
        summary['cpu_sample_counts'] = counts
        summary['cpu_status'] = 'complete' if weights else 'no_matching_samples'
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        summary.update(cpu_status='analysis_failed', cpu_error=str(exc))
    if capture.v3d_gpu:
        try:
            stages, counts, coverage = gpu_hotspots(
                capture, windows, profile['checks']['clock_offset_ns'],
            )
            summary['gpu_stage_ns'] = stages
            summary['gpu_slice_window_counts'] = counts
            summary['gpu_execution_coverage_pct'] = coverage
            summary['gpu_status'] = 'complete' if stages else 'no_attributed_slices'
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            summary.update(gpu_status='analysis_unavailable', gpu_error=str(exc))
    return summary
