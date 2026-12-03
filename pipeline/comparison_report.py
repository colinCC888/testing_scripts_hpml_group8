"""Build the model-alias comparison table and figures from recorded trials."""
from collections import Counter, defaultdict
import json
from statistics import mean
from textwrap import fill

from .benchmark import (
    ALIAS_METRIC_FIELDS,
    COVERAGE_FIELDS,
    ESTIMATED_DECODE_FIELD,
    RATE_FIELDS,
    SETTING_FIELDS,
    SUMMARY_METRIC_FIELDS,
    request_rows,
    summarize_repetitions,
    trial_rows,
)


DECODE_RATE_COLUMN = f'{ESTIMATED_DECODE_FIELD}_median'
CHART_FIELDS = (
    ('chrfpp', 'chrF++ ↑'),
    (DECODE_RATE_COLUMN, 'Est. decode tokens/s ↑'),
    ('ttft_ms_median', 'Client TTFT (ms) ↓'),
)
BASELINE_COLOR = '#d96b39'
CANDIDATE_COLOR = '#2276b3'


def read_comparison_rows(root, manifest, include_temperature, *,
                         include_cpu_utilization=False, include_gpu_utilization=False):
    config = manifest['configuration']
    datasets = config['data']['datasets']
    hardware = config.get('hardware', {})
    metrics = (*SUMMARY_METRIC_FIELDS, *ALIAS_METRIC_FIELDS)
    telemetry_fields = {}
    if include_temperature:
        telemetry_fields.update(cpu_temp_c_peak='cpu_temp_c_max', gpu_temp_c_peak='gpu_temp_c_max')
    if include_cpu_utilization:
        telemetry_fields.update(system_cpu_percent_mean='system_cpu_percent_mean',
                                process_cpu_percent_mean='process_cpu_percent_mean',
                                process_cpu_percent_max='process_cpu_percent_max')
    if include_gpu_utilization:
        telemetry_fields.update(gpu_util_percent_mean='gpu_util_percent_mean',
                                gpu_util_percent_max='gpu_util_percent_max')
    resource_fields = tuple(telemetry_fields)
    if include_gpu_utilization:
        resource_fields += ('gpu_execution_coverage_pct',)

    recorded = defaultdict(list)
    evidence = defaultdict(list)
    planned = {trial['alias']: trial for trial in manifest['planned_trials']}
    planned_repetitions = Counter(trial['alias'] for trial in manifest['planned_trials'])
    for trial in manifest['trials']:
        out = root / 'trials' / trial['trial_id']
        summary = json.loads((out / 'summary.json').read_text())
        requests = request_rows(out / 'predictions.jsonl')
        rows = {row['dataset']: row for row in trial_rows(trial, summary, requests)}
        combined = summarize_datasets([rows.get(dataset, {}) for dataset in datasets], metrics)
        telemetry = summary.get('telemetry', {})
        hotspots = summary.get('hotspots', {})
        combined.update({field: telemetry.get(source) for field, source in telemetry_fields.items()})
        if include_gpu_utilization:
            combined['gpu_execution_coverage_pct'] = hotspots.get('gpu_execution_coverage_pct')
        alias = trial['alias']
        recorded[alias].append((trial['status'], combined))
        evidence[alias].append(
            (trial.get('optimization_evidence', {}).get('status'), hotspots)
        )

    overview = []
    for alias, model_config in config['models'].items():
        trial = planned[alias]
        stats = summarize_repetitions(recorded[alias], (*metrics, *resource_fields))
        overview.append({
            'alias': alias,
            **{field: stats[field] for field, _ in CHART_FIELDS},
            **{field: stats[field] for field in COVERAGE_FIELDS},
            'completed_repetitions': stats['completed_repetitions'],
            'planned_repetitions': planned_repetitions[alias],
            'datasets': ', '.join(datasets),
            'model_id': trial['model']['id'],
            'cpu_model': hardware.get('cpu_model'),
            'gpu_model': hardware.get('gpu_model') if trial['settings']['backend'] == 'gpu' else None,
            'dtype_quantization': model_config.get('dtype_quantization'),
            'batch_size': config.get('batch_size', 1),
            'warmup_requests': config.get('warmup_requests'),
            **{field: trial['settings'].get(field) for field in SETTING_FIELDS},
            'config_id': trial['config_id'],
            'speculative_decoding_requested': trial['engine']['speculative_decoding'],
            **stats,
            **diagnostics(evidence[alias], datasets),
        })
    return overview


def summarize_datasets(dataset_rows, metrics):
    """Give each dataset equal weight and leave incomplete metric sets blank."""
    combined = {}
    for field in metrics:
        values = [row.get(field) for row in dataset_rows]
        combined[field] = mean(values) if all(value is not None for value in values) else None
    for field in COVERAGE_FIELDS:
        counts = [row[field] for row in dataset_rows if row.get(field) is not None]
        combined[field] = sum(counts) if counts else None
    for rate in RATE_FIELDS:
        field = f'{rate}_n'
        combined[field] = sum(row.get(field, 0) for row in dataset_rows)
    return combined


def diagnostics(captures, datasets):
    cpu = Counter()
    gpu = Counter()
    cpu_status = set()
    gpu_status = set()
    optimization_status = set()
    cpu_captures = gpu_captures = 0
    for optimization, capture in captures:
        weights = Counter()
        stages = Counter()
        for dataset in datasets:
            weights.update(capture.get('cpu_cycle_weights', {}).get(dataset, {}))
            stages.update(capture.get('gpu_stage_ns', {}).get(dataset, {}))
        cpu.update(weights)
        gpu.update(stages)
        cpu_captures += bool(weights)
        gpu_captures += bool(stages)
        cpu_status.add(capture.get('cpu_status', 'not_captured'))
        gpu_status.add(capture.get('gpu_status', 'not_captured'))
        optimization_status.add(optimization or 'not_observed')
    total_cycles = sum(cpu.values())
    return {
        'cpu_hotspots': ', '.join(f'{name} ({weight / total_cycles:.1%})'
                                  for name, weight in cpu.most_common(3)) or None,
        'gpu_hotspots': ', '.join(f'{name} ({ns / 1e6:.2f} ms)'
                                  for name, ns in gpu.most_common(3)) or None,
        'cpu_profile_repetitions': cpu_captures,
        'gpu_profile_repetitions': gpu_captures,
        'cpu_samples': sum(capture.get('cpu_sample_counts', {}).get(dataset, 0)
                           for _, capture in captures for dataset in datasets),
        'gpu_slice_window_overlaps': sum(capture.get('gpu_slice_window_counts', {}).get(dataset, 0)
                                         for _, capture in captures for dataset in datasets),
        'cpu_profile_status': ', '.join(sorted(cpu_status)) or 'not_run',
        'gpu_profile_status': ', '.join(sorted(gpu_status)) or 'not_run',
        'optimization_status': ', '.join(sorted(optimization_status)) or 'not_run',
    }


def config_color(alias):
    return BASELINE_COLOR if alias == 'baseline' or alias.endswith('-baseline') else CANDIDATE_COLOR


def bar_chart(rows, path):
    from matplotlib.figure import Figure

    aliases = [row['alias'] for row in rows]
    figure = Figure(figsize=(max(8, len(aliases) * 1.2), 8), layout='constrained')
    axes = figure.subplots(3, sharex=True)
    for axis, (field, label) in zip(axes, CHART_FIELDS):
        bars = [(index, row[field], config_color(row['alias']))
                for index, row in enumerate(rows) if row[field] is not None]
        values = [value for _, value, _ in bars]
        container = axis.bar([x for x, _, _ in bars], values,
                             width=.55, color=[color for _, _, color in bars])
        axis.bar_label(container, labels=[str(value) for value in values], padding=4)
        axis.margins(y=.16)
        axis.set_ylabel(label)
        axis.grid(axis='y', alpha=.25)
        axis.set_axisbelow(True)
    axes[-1].set_xticks(range(len(aliases)), aliases, rotation=25, ha='right')
    figure.savefig(path, dpi=150)


def quality_scatter(rows, path):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 5.4), facecolor='#f8f9fa')
    figure.subplots_adjust(left=.10, right=.96, bottom=.19, top=.79)
    axis = figure.subplots()
    axis.set_facecolor(figure.get_facecolor())
    axis.set(xlabel='Estimated decode tokens/s (faster ←)', ylabel='chrF++')
    axis.grid(color='#dce1e5', alpha=.8)
    axis.set_axisbelow(True)
    axis.spines[['top', 'right']].set_visible(False)
    axis.margins(x=.20, y=.22)
    figure.text(.10, .93, 'Quality vs. decode speed', fontsize=20, weight='bold')
    figure.text(.10, .875, f"Equal-weight averages across datasets · {rows[0]['datasets']}",
                color='#4f5964', fontsize=11)

    points = [(row['alias'], row[DECODE_RATE_COLUMN], row['chrfpp']) for row in rows
              if row[DECODE_RATE_COLUMN] is not None and row['chrfpp'] is not None]
    if not points:
        axis.text(.5, .5, 'No configurations with both estimated decode speed and chrF++',
                  transform=axis.transAxes, ha='center', wrap=True)
    rates = [throughput for _, throughput, _ in points]
    midpoint = (min(rates) + max(rates)) / 2 if rates else 0
    for index, (alias, throughput, score) in enumerate(points):
        axis.scatter(throughput, score, s=60, color=config_color(alias), zorder=3)
        vertical = 16 if index % 2 == 0 else -23
        # With the reversed axis, lower rates sit on the right. Label inward.
        horizontal = -12 if throughput < midpoint else 12
        axis.annotate(f'{fill(alias, width=34)}\n{score:.2f} chrF++ · {throughput:.2f} tok/s',
                      (throughput, score), xytext=(horizontal, vertical),
                      textcoords='offset points', va='center',
                      ha='right' if horizontal < 0 else 'left', color='#26313a', fontsize=9,
                      arrowprops={'arrowstyle': '-', 'color': '#9aa4ac', 'lw': .8})

    axis.invert_xaxis()
    figure.text(.10, .07, 'Upper left is better. Labels show chrF++ and estimated tokens/s.',
                color='#4f5964', fontsize=10)
    figure.savefig(path, dpi=150)


def build_comparison_report(root, manifest, include_temperature, *,
                            include_cpu_utilization=False, include_gpu_utilization=False):
    rows = read_comparison_rows(
        root, manifest, include_temperature,
        include_cpu_utilization=include_cpu_utilization,
        include_gpu_utilization=include_gpu_utilization,
    )
    (root / 'comparison_summary.json').write_text(json.dumps(rows, indent=2) + '\n',
                                                  encoding='utf-8')
    bar_chart(rows, root / 'comparison_bars.png')
    quality_scatter(rows, root / 'quality_vs_decode.png')
