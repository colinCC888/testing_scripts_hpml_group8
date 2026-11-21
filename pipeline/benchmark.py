"""Build benchmark tables from saved translation results."""
import csv
import json
import math
import statistics
from collections import Counter, defaultdict


NATIVE_RATE_FIELDS = ('prefill_tokens_per_second', 'decode_tokens_per_second')
ESTIMATED_DECODE_FIELD = 'estimated_decode_tokens_per_second'
RATE_FIELDS = (*NATIVE_RATE_FIELDS, ESTIMATED_DECODE_FIELD)
SUMMARY_METRIC_FIELDS = (
    'ttft_ms_median', 'ttft_ms_p95', *(f'{field}_median' for field in RATE_FIELDS), 'chrfpp',
)
COVERAGE_FIELDS = ('attempted', 'succeeded', 'truncated')
ALIAS_METRIC_FIELDS = ('latency_ms_median', 'latency_ms_p95',
                       *(f'{field}_mean' for field in RATE_FIELDS))
SETTING_FIELDS = ('backend', 'cpu_threads', 'max_num_tokens', 'max_output_tokens')
NUMERIC_AXIS_LABELS = {
    'cpu_threads': 'CPU threads',
    'max_num_tokens': 'Total token budget',
    'max_output_tokens': 'Output token limit',
}


def measured_number(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value
    return None


def milliseconds(seconds):
    value = measured_number(seconds)
    return round(value * 1000, 2) if value is not None else None


def request_rows(path):
    """Expose only request order, status and benchmark timings."""
    request_count = Counter()
    rows = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            attempt = json.loads(line)
            dataset = attempt['dataset']
            request_count[dataset] += 1
            row = {
                'dataset': dataset,
                'request': request_count[dataset],
                'status': attempt['status'],
                'ttft_ms': None,
                **dict.fromkeys(RATE_FIELDS),
            }
            if attempt['status'] == 'ok':
                row['ttft_ms'] = milliseconds(attempt.get('ttft_client_seconds'))
                # Native rates stay empty with the current translation capture.
                for field in NATIVE_RATE_FIELDS:
                    row[field] = measured_number(attempt.get(field)) or None
                seconds_per_token = measured_number(attempt.get('approximate_tpot_seconds'))
                if seconds_per_token:
                    row[ESTIMATED_DECODE_FIELD] = round(1 / seconds_per_token, 3)
            rows.append(row)
    return rows


def trial_rows(trial, summary, requests):
    scored_datasets = summary['datasets']
    requests_by_dataset = defaultdict(list)
    for request in requests:
        requests_by_dataset[request['dataset']].append(request)
    # Keep selected datasets in the table even if a trial stops before scoring.
    datasets = dict.fromkeys(trial.get('selected_ids', {}))
    datasets.update(dict.fromkeys(scored_datasets))
    datasets.update(dict.fromkeys(requests_by_dataset))

    rows = []
    for dataset in datasets:
        dataset_requests = requests_by_dataset[dataset]
        result = scored_datasets.get(dataset, {})
        ttft = result.get('ttft_client_seconds') or {}
        row = {
            'dataset': dataset,
            'ttft_ms_median': milliseconds(ttft.get('median')),
            'ttft_ms_p95': milliseconds(ttft.get('p95')),
            'chrfpp': result.get('chrfpp') if result.get('complete') else None,
            'attempted': result.get('attempted', len(dataset_requests)),
            'succeeded': sum(request['status'] == 'ok' for request in dataset_requests),
            'truncated': result.get('truncated_outputs'),
        }
        if 'alias' in trial:
            latency = result.get('latency_seconds') or {}
            row['latency_ms_median'] = milliseconds(latency.get('median'))
            row['latency_ms_p95'] = milliseconds(latency.get('p95'))
        for field in RATE_FIELDS:
            values = [request[field] for request in dataset_requests if request[field] is not None]
            row[f'{field}_median'] = statistics.median(values) if values else None
            row[f'{field}_n'] = len(values)
            if 'alias' in trial:
                row[f'{field}_mean'] = statistics.mean(values) if values else None
        rows.append(row)
    return rows


def temperature_trace(path):
    """Return elapsed seconds and CPU temperature from existing telemetry."""
    if not path.is_file():
        return []
    origin = None
    points = []
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            tick = int(row['monotonic_ns'])
            if origin is None:
                origin = tick
            if row.get('cpu_temp_c'):
                value = float(row['cpu_temp_c'])
                if math.isfinite(value):
                    points.append(((tick - origin) / 1e9, value))
    return points


def summarize_repetitions(recorded, metrics):
    """Summarize timing and quality from complete trials, and count all attempts."""
    completed = [row for status, row in recorded if status == 'complete']
    summary = {'completed_repetitions': len(completed)}
    for field in metrics:
        values = [row[field] for row in completed if row[field] is not None]
        # Each chrF++ value is a corpus score from a single repetition.
        use_mean = field == 'chrfpp' or field.endswith('_mean')
        aggregate = statistics.mean if use_mean else statistics.median
        summary[field] = aggregate(values) if values else None
        summary[f'{field}_stdev'] = statistics.stdev(values) if len(values) > 1 else None
    for field in COVERAGE_FIELDS:
        counts = [row[field] for _, row in recorded if row[field] is not None]
        summary[field] = sum(counts) if counts else None
    for rate in RATE_FIELDS:
        field = f'{rate}_n'
        summary[field] = sum(row[field] for row in completed)
    return summary


def overview_rows(manifest, trials, include_temperature=False):
    """Aggregate benchmark metrics across complete trials, with coverage for all trials."""
    planned = manifest.get('planned_trials', manifest['trials'])
    configurations = {}
    planned_repetitions = Counter()
    for trial in planned:
        configurations[trial['config_id']] = trial
        planned_repetitions[trial['config_id']] += 1

    results_by_config_and_dataset = defaultdict(list)
    for trial, rows in trials:
        for row in rows:
            key = (trial['config_id'], row['dataset'])
            results_by_config_and_dataset[key].append((trial['status'], row))

    metrics = list(SUMMARY_METRIC_FIELDS)
    aliases = manifest['configuration'].get('models')
    if aliases:
        metrics.extend(ALIAS_METRIC_FIELDS)
        alias_order = {alias: index for index, alias in enumerate(aliases)}
        configurations = dict(sorted(configurations.items(),
                                     key=lambda item: alias_order[item[1]['alias']]))
    if include_temperature:
        metrics.append('cpu_temp_c_peak')
        if aliases:
            metrics.append('gpu_temp_c_peak')
    datasets = manifest['configuration']['data']['datasets']
    rows = []
    for index, (config_id, config) in enumerate(configurations.items(), start=1):
        for dataset in datasets:
            recorded = results_by_config_and_dataset[config_id, dataset]
            rows.append({
                'configuration': index,
                'config_id': config_id,
                **{key: config['settings'].get(key) for key in SETTING_FIELDS},
                'dataset': dataset,
                'planned_repetitions': planned_repetitions[config_id],
                **summarize_repetitions(recorded, metrics),
            })
    return rows


def sweep_axis(rows):
    """Use a single varying numeric setting when it identifies each configuration."""
    configurations = {row['configuration']: row for row in rows}
    varying = {}
    for field in SETTING_FIELDS:
        values = {row[field] for row in configurations.values()}
        if len(values) > 1:
            varying[field] = values
    if len(varying) == 1:
        field, values = next(iter(varying.items()))
        if field in NUMERIC_AXIS_LABELS and all(type(value) is int for value in values):
            if len(values) == len(configurations):
                return field, NUMERIC_AXIS_LABELS[field]
    return 'configuration', 'Configuration number (see sweep table)'
