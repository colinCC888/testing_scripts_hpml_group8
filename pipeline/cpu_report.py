"""Build local, post-measurement reports from translation trial outputs."""
import csv
import json
import statistics
from collections import defaultdict


TIMING_FIELDS = (
    'attempted', 'succeeded', 'failed_or_missing',
    'ttft_client_seconds_median', 'latency_seconds_median',
    'completion_tokens_total', 'completion_tokens_per_second',
    'request_throughput_per_second',
)


def write_table(path, columns, rows):
    path.write_text(json.dumps({'columns': columns, 'data': rows}, indent=2) + '\n',
                    encoding='utf-8')


def plot_telemetry(out):
    source = out / 'telemetry.csv'
    if not source.is_file():
        return
    with source.open(newline='', encoding='utf-8') as stream:
        samples = list(csv.DictReader(stream))
    if not samples:
        return
    from matplotlib.figure import Figure

    origin = int(samples[0]['monotonic_ns'])
    elapsed = [(int(row['monotonic_ns']) - origin) / 1e9 for row in samples]
    events = [json.loads(line) for line in (out / 'events.jsonl').read_text().splitlines()]
    markers = []
    for row in events:
        event = row['event']
        if event == 'dataset_start':
            label = row['dataset']
        elif event == 'server_launched':
            label = 'Server launch'
        elif event == 'span_start' and row['name'].endswith(':shutdown'):
            label = 'Shutdown'
        elif event == 'span_start' and row['name'].endswith(':warmup:1'):
            label = 'Warmup'
        else:
            continue
        markers.append(((row['monotonic_ns'] - origin) / 1e9, label))

    figure = Figure(figsize=(10, 6), layout='constrained')
    cpu, ram = figure.subplots(2, sharex=True)
    for axis, field, label in (
        (cpu, 'system_cpu_percent', 'System'),
        (cpu, 'process_cpu_percent', 'Server process tree'),
        (ram, 'process_tree_rss_mb', 'Server process tree'),
    ):
        values = [float(row[field]) if row[field] else float('nan') for row in samples]
        if any(row[field] for row in samples):
            axis.plot(elapsed, values, marker='.', label=label)
    for axis, title in ((cpu, 'CPU utilization (%)'), (ram, 'Server RSS (MB)')):
        axis.set_ylabel(title)
        axis.grid(alpha=.25)
        if axis.lines:
            axis.legend(loc='best')
        for tick, label in markers:
            axis.axvline(tick, color='gray', alpha=.4, linestyle=':')
            if axis is cpu:
                axis.annotate(label, (tick, 1), xycoords=axis.get_xaxis_transform(),
                              xytext=(2, -4), textcoords='offset points',
                              rotation=90, va='top', fontsize=8)
    ram.set_xlabel('Seconds since first telemetry sample')
    figure.suptitle('Translation trial CPU and memory')
    figure.savefig(out / 'cpu_telemetry.png', dpi=140)


def write_thread_scaling(root, results):
    groups = defaultdict(lambda: defaultdict(list))
    for row in results:
        if row['status'] != 'complete' or not row['complete']:
            continue
        settings = dict(row['settings'])
        threads = settings.pop('cpu_threads')
        groups[(row['dataset'], json.dumps(settings, sort_keys=True))][threads].append(row)

    metrics = (
        ('ttft_client_seconds_median', 'Client TTFT (s)'),
        ('latency_seconds_median', 'Request latency (s)'),
        ('completion_tokens_per_second', 'Completion tokens/s'),
    )
    rows = []
    for index, ((dataset, settings), by_thread) in enumerate(sorted(groups.items()), start=1):
        if len(by_thread) < 2:
            continue
        group = f'{dataset} / {index}'
        for threads, trials in sorted(by_thread.items()):
            medians = []
            for field, _ in metrics:
                values = [trial[field] for trial in trials if trial[field] is not None]
                medians.append(statistics.median(values) if values else None)
            rows.append([group, dataset, settings, threads, len(trials), *medians])
    if not rows:
        return

    from matplotlib.figure import Figure

    write_table(root / 'thread_scaling.json',
                ['group', 'dataset', 'fixed_settings', 'cpu_threads', 'completed_repetitions',
                 *(field for field, _ in metrics)], rows)
    figure = Figure(figsize=(10, 3), layout='constrained')
    for index, (axis, (_, label)) in enumerate(zip(figure.subplots(1, len(metrics)), metrics)):
        for group in dict.fromkeys(row[0] for row in rows):
            points = [(row[3], row[5 + index]) for row in rows
                      if row[0] == group and row[5 + index] is not None]
            if points:
                threads, values = zip(*points)
                axis.plot(threads, values, marker='o', label=group)
        axis.set_xticks(sorted({row[3] for row in rows}))
        axis.set(xlabel='CPU threads', ylabel=label)
        axis.grid(alpha=.25)
        if axis.lines:
            axis.legend(fontsize=8)
    figure.suptitle('Thread scaling across completed repetitions')
    figure.savefig(root / 'thread_scaling.png', dpi=140)


def build_cpu_reports(root, trials):
    for trial in trials:
        out = root / 'trials' / trial['trial_id']
        summary = json.loads((out / 'summary.json').read_text())
        rows = [[dataset, trial['settings']['cpu_threads'], *(result.get(key) for key in TIMING_FIELDS)]
                for dataset, result in summary['datasets'].items()]
        if rows:
            write_table(out / 'timing_summary.json', ['dataset', 'cpu_threads', *TIMING_FIELDS], rows)
        plot_telemetry(out)
    results = json.loads((root / 'summary.json').read_text())
    write_thread_scaling(root, results['trials'])
