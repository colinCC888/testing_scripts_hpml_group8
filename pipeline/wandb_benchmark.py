"""Publish only the benchmark tables, charts and comparison metadata to W&B."""
import csv
import json
from collections import defaultdict

from .benchmark import (
    COVERAGE_FIELDS,
    SETTING_FIELDS,
    SUMMARY_METRIC_FIELDS,
    overview_rows,
    request_rows,
    sweep_axis,
    temperature_trace,
    trial_rows,
)
from .perfetto_upload import add_trace_links


REQUEST_CHART_TITLES = {
    'ttft_ms': 'Client TTFT (ms)',
    'prefill_tokens_per_second': 'Prefill (tokens/s)',
    'decode_tokens_per_second': 'Decode (tokens/s)',
    'estimated_decode_tokens_per_second': 'Estimated decode (tokens/s)',
}
SWEEP_CHART_TITLES = {
    'ttft_ms_median': 'Median client TTFT (ms)',
    'ttft_ms_p95': 'p95 client TTFT (ms)',
    'prefill_tokens_per_second_median': 'Median prefill (tokens/s)',
    'decode_tokens_per_second_median': 'Median decode (tokens/s)',
    'estimated_decode_tokens_per_second_median': 'Median estimated decode (tokens/s)',
    'chrfpp': 'Mean chrF++ across completed repetitions',
}
TRIAL_SCALAR_FIELDS = (*SUMMARY_METRIC_FIELDS, *COVERAGE_FIELDS, 'cpu_temp_c_peak')


def publish(root, settings):
    """Publish one run per recorded trial, then publish the sweep comparison."""
    mode = settings.get('mode', 'disabled')
    if mode == 'disabled':
        return {'status': 'disabled'}
    import wandb

    manifest = json.loads((root / 'manifest.json').read_text())
    include_temperature = settings.get('include_temperature', False)
    run_options = {
        'project': settings.get('project', 'hpml-gemma-translation'),
        'entity': settings.get('entity'),
        'mode': mode,
        'group': manifest['experiment_id'],
        'settings': sdk_settings(wandb, settings),
    }
    publication = {'status': 'offline' if mode == 'offline' else 'published', 'runs': []}
    if 'models' in manifest['configuration']:
        publication['sweep_overview_run'] = publish_model_comparison(
            wandb, run_options, root, manifest=manifest,
            upload_gpu_traces=settings.get('upload_gpu_traces', False),
        )
        return publication
    model_id = manifest['configuration']['model']['id']
    reported_trials = []
    try:
        for trial in manifest['trials']:
            trial_dir = root / 'trials' / trial['trial_id']
            rows, reference = publish_trial(
                wandb, run_options, model_id, trial_dir, trial, include_temperature,
            )
            reported_trials.append((trial, rows))
            publication['runs'].append(reference)

        planned_trials = manifest.get('planned_trials', manifest['trials'])
        if reported_trials and len(planned_trials) > 1:
            rows = overview_rows(manifest, reported_trials, include_temperature)
            if rows:
                publication['sweep_overview_run'] = publish_overview(
                    wandb, run_options, model_id, root, rows,
                )
    except Exception as exc:
        # Preserve references for runs that finished before the failure.
        publication.update(status='failed', error=str(exc))
    return publication


def publish_model_comparison(wandb, run_options, root, *, manifest=None, upload_gpu_traces=False):
    rows = json.loads((root / 'comparison_summary.json').read_text(encoding='utf-8'))
    with wandb.init(**run_options, name='sweep-overview', job_type='sweep-overview',
                    dir=str(root)) as run:
        if upload_gpu_traces:
            add_trace_links(wandb, run, root, manifest, rows,
                            offline=run_options['mode'] == 'offline')
        write_comparison_csv(root, rows)
        comparison = comparison_table(wandb, rows)
        run.log({
            'comparison_table': comparison,
            'comparison_bars': wandb.Image(str(root / 'comparison_bars.png')),
            'quality_vs_decode': wandb.Image(str(root / 'quality_vs_decode.png')),
        })
        # Keep the table in the run summary as well as the history/media log so
        # API consumers can read runs.summary["comparison_table"] directly.
        run.summary['comparison_table'] = comparison
        reference = run_reference(run)
    return reference


def write_comparison_csv(root, rows):
    path = root.resolve() / 'comparison_table.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def comparison_table(wandb, rows):
    """Show the metrics and run conditions for each model/backend alias."""
    fields = (
        ('Run', 'alias'),
        ('chrF++', 'chrfpp'),
        ('TTFT (ms)', 'ttft_ms_median'),
        ('Estimated decode (tok/s)', 'estimated_decode_tokens_per_second_median'),
        ('Requested backend', 'backend'),
        ('CPU model', 'cpu_model'),
        ('GPU model', 'gpu_model'),
        ('Dtype / quantization', 'dtype_quantization'),
        ('CPU threads', 'cpu_threads'),
        ('Requested total token budget', 'max_num_tokens'),
        ('Output token limit', 'max_output_tokens'),
        ('Batch size', 'batch_size'),
        ('Warm-ups per trial', 'warmup_requests'),
        ('Planned repetitions', 'planned_repetitions'),
        ('Completed repetitions', 'completed_repetitions'),
    )
    return wandb.Table(
        columns=[label for label, _ in fields],
        data=[[row.get(key) for _, key in fields] for row in rows],
    )


def publish_trial(wandb, run_options, model_id, trial_dir, trial, include_temperature):
    summary = json.loads((trial_dir / 'summary.json').read_text())
    requests = request_rows(trial_dir / 'predictions.jsonl')
    rows = trial_rows(trial, summary, requests)

    temperature = []
    if include_temperature:
        temperature = temperature_trace(trial_dir / 'telemetry.csv')
        peak = max((celsius for _, celsius in temperature), default=None)
        for row in rows:
            row['cpu_temp_c_peak'] = peak

    trial_id = trial['trial_id']
    config = {key: trial['settings'].get(key) for key in SETTING_FIELDS}
    config.update(model_id=model_id, config_id=trial['config_id'], repetition=trial['repetition'])
    name = f"{model_id}-{config['backend']}-t{config['cpu_threads']}-{trial_id}"
    with wandb.init(**run_options, name=name, job_type='benchmark-trial',
                    config=config, dir=str(trial_dir)) as run:
        run.summary['measurement_status'] = trial['status']
        payload = trial_payload(wandb, rows, requests, temperature)
        if payload:
            run.log(payload)
        reference = run_reference(run)
    return rows, {'trial_id': trial_id, **reference}


def publish_overview(wandb, run_options, model_id, root, rows):
    with wandb.init(**run_options, name='sweep-overview', job_type='sweep-overview',
                    config={'model_id': model_id}, dir=str(root)) as run:
        run.log(overview_payload(wandb, rows))
        reference = run_reference(run)
    return reference


def sdk_settings(wandb, destination):
    defaults = wandb.Settings()
    kwargs = {'console': 'off', 'disable_code': True, 'save_code': False, 'disable_git': True,
              'disable_job_creation': True}
    # W&B renamed these settings after the original 0.17 SDK.
    for setting, value in (('disable_stats', True), ('disable_meta', True),
                           ('save_requirements', False)):
        key = f'x_{setting}' if hasattr(defaults, f'x_{setting}') else f'_{setting}'
        kwargs[key] = value
    if destination.get('base_url'):
        kwargs['base_url'] = destination['base_url']
    return wandb.Settings(**kwargs)


def table(wandb, rows):
    columns = list(rows[0])
    return wandb.Table(columns=columns, data=[[row[key] for key in columns] for row in rows])


def dataset_chart(wandb, rows, field, title, x_field, x_label):
    points_by_dataset = defaultdict(list)
    for row in rows:
        value = row[field]
        if value is not None:
            points_by_dataset[row['dataset']].append((row[x_field], value))
    if not points_by_dataset:
        return None
    x_series = []
    y_series = []
    for points in points_by_dataset.values():
        x_values, y_values = zip(*sorted(points))
        x_series.append(list(x_values))
        y_series.append(list(y_values))
    return wandb.plot.line_series(
        xs=x_series, ys=y_series, keys=list(points_by_dataset), title=title, xname=x_label,
    )


def trial_payload(wandb, rows, requests, temperature):
    payload = {}
    if rows:
        payload['benchmark_summary'] = table(wandb, rows)
    if requests:
        payload['benchmark_requests'] = table(wandb, requests)

    for row in rows:
        for field in TRIAL_SCALAR_FIELDS:
            value = row.get(field)
            if value is not None:
                payload[f"{row['dataset']}/{field}"] = value

    for field, label in REQUEST_CHART_TITLES.items():
        chart = dataset_chart(wandb, requests, field, label, 'request', 'Request order within dataset')
        if chart is not None:
            payload[f'charts/{field}'] = chart
    if temperature:
        seconds, celsius = zip(*temperature)
        payload['charts/cpu_temperature'] = wandb.plot.line_series(
            xs=list(seconds), ys=[list(celsius)], keys=['CPU temperature (°C)'],
            title='CPU temperature (°C)', xname='Elapsed seconds',
        )
    return payload


def overview_payload(wandb, rows):
    payload = {'sweep_summary': table(wandb, rows)}
    x_field, x_label = sweep_axis(rows)
    titles = dict(SWEEP_CHART_TITLES)
    if 'cpu_temp_c_peak' in rows[0]:
        titles['cpu_temp_c_peak'] = 'Median peak CPU temperature (°C)'
    for field, label in titles.items():
        chart = dataset_chart(wandb, rows, field, label, x_field, x_label)
        if chart is not None:
            payload[f'comparison/{field}'] = chart
    return payload


def run_reference(run):
    return {'run_id': run.id, 'url': run.url, 'base_url': run.settings.base_url,
            'entity': run.entity, 'project': run.project}


