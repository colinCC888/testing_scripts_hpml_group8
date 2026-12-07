"""Publish to W&B: one run per trial, then a `sweep-overview` run for the experiment.

Trial runs hold per-request TTFT/latency/GPU busy, summary metrics (including
`chrfpp`, `ttft_ms_median` and `estimated_decode_tok_s`) and the Perfetto trace.

The overview run logs two figures in the same style, one labelled point per alias:
`quality/quality_vs_ttft` and `quality/quality_vs_decode`. Both are in the
`quality` section, so the W&B workspace shows them side by side. The trial table
is logged as `tables/trials`, which keeps it out of that section. Every run in
one experiment shares a W&B group.
"""
import json

from .quality_plot import write_quality_plots

REQUEST_FIELDS = ('dataset', 'ttft_ms', 'latency_s', 'completion_tokens', 'tpot_ms',
                  'gpu_busy_pct', 'gpu_prefill_busy_pct', 'gpu_decode_busy_pct', 'gpu_jobs', 'status')
TELEMETRY_FIELDS = ('cpu_temp_c_max', 'cpu_frequency_mhz_mean', 'system_cpu_percent_mean',
                    'process_cpu_percent_mean', 'process_tree_rss_mb_max')
OVERVIEW_FIELDS = ('chrfpp', 'ttft_ms_median', 'estimated_decode_tok_s', 'ttft_ms_p50', 'ttft_ms_p95', 'latency_s_p50',
                   'completion_tokens_per_second',
                   'gpu/gpu_busy_pct', 'trial_status')
GPU_CHECK_FIELDS = ('v3d_csd_submit_events', 'v3d_csd_jobs_paired', 'gpu_scheduler_events',
                    'v3d_reset_events', 'server_cpu_samples', 'gpu_litert_attribution', 'clock_mapping',
                    'gpu_job_pairing')


def scaled(value, factor):
    return round(value * factor, 3) if isinstance(value, (int, float)) else None


def request_rows(predictions, gpu_requests):
    rows = []
    for prediction in predictions:
        gpu = gpu_requests.get(prediction['request_id'], {})
        rows.append({
            'dataset': prediction['dataset'],
            'ttft_ms': scaled(prediction.get('ttft_client_seconds'), 1000),
            'latency_s': scaled(prediction.get('latency_seconds'), 1),
            'completion_tokens': prediction.get('completion_tokens'),
            'tpot_ms': scaled(prediction.get('approximate_tpot_seconds'), 1000),
            **{key: gpu.get(key) for key in ('gpu_busy_pct', 'gpu_prefill_busy_pct',
                                              'gpu_decode_busy_pct', 'gpu_jobs')},
            'status': prediction['status'],
        })
    return rows


def run_summary(trial, summary):
    scores, overall = summary['scores'], summary['scores']['overall']
    profiling, telemetry = summary['profiling'], summary['telemetry']
    values = {'trial_status': trial['status'], 'chrfpp': scores['chrfpp'],
              'estimated_decode_tok_s': scores['estimated_decode_tokens_per_second'],
              'ttft_ms_median': scores['ttft_ms_median'],
              'attempted': overall['attempted'],
              'succeeded': overall['succeeded'], 'truncated': overall['truncated'],
              'completion_tokens_per_second': overall['completion_tokens_per_second']}
    for name, unit, factor in (('ttft', 'ms', 1000), ('latency', 's', 1), ('tpot', 'ms', 1000)):
        for stat, value in overall[f'{name}_seconds'].items():
            if stat != 'n':
                values[f'{name}_{unit}_{stat}'] = scaled(value, factor)
    for dataset, result in scores['datasets'].items():
        values[f'{dataset}/chrfpp'] = result['chrfpp']
        values[f'{dataset}/estimated_decode_tok_s'] = result['estimated_decode_tokens_per_second_median']
    values.update({f'telemetry/{key}': telemetry.get(key) for key in TELEMETRY_FIELDS})
    values['telemetry/throttled'] = (telemetry.get('throttling_after') or {}).get('has_ever_throttled')
    values['gpu/trace_status'] = profiling['status']
    for key in ('gpu_busy_pct', 'gpu_prefill_busy_pct', 'gpu_decode_busy_pct'):
        values[f'gpu/{key}'] = profiling.get(key)
    values.update({f'gpu/{key}': profiling['checks'].get(key) for key in GPU_CHECK_FIELDS})
    return values


def publish_trial(wandb, run_options, config, trial, trial_dir):
    summary = json.loads((trial_dir / 'summary.json').read_text())
    predictions = [json.loads(line) for line in (trial_dir / 'predictions.jsonl').read_text().splitlines()
                   if line.strip()]
    requests = request_rows(predictions, summary['profiling'].get('requests', {}))
    run_config = {'alias': trial['alias'], 'repetition': trial['repetition'],
                  'model_id': trial['model']['id'], 'dtype_quantization': trial.get('dtype_quantization'),
                  **trial['settings'], 'datasets': config['data']['datasets'],
                  'limit_per_dataset': config['data'].get('limit_per_dataset', 0),
                  'warmup_requests': config['warmup_requests'], **config.get('hardware', {})}
    with wandb.init(**run_options, name=trial['trial_id'], job_type='trial', config=run_config,
                    dir=str(trial_dir)) as run:
        run.define_metric('request/index')
        run.define_metric('request/*', step_metric='request/index')
        for index, row in enumerate(requests, 1):
            numeric = {f'request/{k}': v for k, v in row.items() if isinstance(v, (int, float))}
            run.log({'request/index': index, **numeric})
        run.log({'requests': wandb.Table(columns=list(REQUEST_FIELDS),
                                         data=[[row[k] for k in REQUEST_FIELDS] for row in requests])})
        values = run_summary(trial, summary)
        run.summary.update(values)
        trace = trial_dir / 'trace.perfetto-trace'
        if trace.is_file() and trace.stat().st_size:
            artifact = wandb.Artifact(f"perfetto-{trial['alias']}", type='perfetto-trace',
                                      metadata={'trial_id': trial['trial_id'],
                                                'status': summary['profiling']['status']})
            artifact.add_file(str(trace))
            run.log_artifact(artifact)
        reference = {'trial_id': trial['trial_id'], 'run_id': run.id, 'url': run.url}
    return reference, {'alias': trial['alias'], 'trial_id': trial['trial_id'],
                       'backend': trial['settings']['backend'],
                       **{key: values.get(key) for key in OVERVIEW_FIELDS}}


def publish_overview(wandb, run_options, rows, plots):
    """Log the quality figures together in one section and the per-trial table separately."""
    columns = ['alias', 'trial_id', 'backend', *OVERVIEW_FIELDS]
    with wandb.init(**run_options, name='sweep-overview', job_type='sweep-overview') as run:
        payload = {'tables/trials': wandb.Table(columns=columns, data=[[row[c] for c in columns] for row in rows])}
        for name in ('quality_vs_ttft', 'quality_vs_decode'):
            if name in plots:
                payload[f'quality/{name}'] = wandb.Image(str(plots[name]))
        run.log(payload)
        return {'run_id': run.id, 'url': run.url}


def publish(root, manifest):
    settings = manifest['configuration']['wandb']
    if settings['mode'] == 'disabled':
        return {'status': 'disabled'}
    import wandb
    run_options = {'project': settings['project'], 'entity': settings.get('entity'),
                   'mode': settings['mode'], 'group': manifest['experiment_id'],
                   'settings': wandb.Settings(console='off', base_url=settings.get('base_url'))
                   if settings.get('base_url') else wandb.Settings(console='off')}
    publication = {'status': 'offline' if settings['mode'] == 'offline' else 'published', 'runs': []}
    rows = []
    for trial in manifest['trials']:
        trial_dir = root / 'trials' / trial['trial_id']
        summary_path = trial_dir / 'summary.json'
        if not summary_path.is_file() or json.loads(summary_path.read_text())['scores'] is None:
            publication['runs'].append({'trial_id': trial['trial_id'], 'skipped': 'no scored results'})
            continue
        try:
            reference, row = publish_trial(wandb, run_options, manifest['configuration'], trial, trial_dir)
            publication['runs'].append(reference)
            rows.append(row)
        except Exception as exc:
            publication['status'] = 'failed'
            publication['runs'].append({'trial_id': trial['trial_id'], 'error': f'{type(exc).__name__}: {exc}'})
    if rows:
        plots = {}
        try:
            plots = write_quality_plots(root, manifest)
        except Exception as exc:
            publication['quality_plot_error'] = f'{type(exc).__name__}: {exc}'
        try:
            publication['sweep_overview'] = publish_overview(wandb, run_options, rows, plots)
        except Exception as exc:
            publication['status'] = 'failed'
            publication['sweep_overview'] = {'error': f'{type(exc).__name__}: {exc}'}
    return publication


def login(settings):
    import wandb
    if not wandb.login(host=settings.get('base_url'), verify=True):
        raise RuntimeError('W&B login did not establish credentials')
    return {'status': 'authenticated', 'base_url': settings.get('base_url'),
            'entity': settings.get('entity'), 'project': settings.get('project')}
