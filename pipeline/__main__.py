"""Translation benchmark on LiteRT-LM: run each model alias, measure TTFT and chrF++, trace the GPU.

  python -m pipeline --config configs/pi/pi-smoke.json --out runs/smoke
  python -m pipeline --config configs/pi/pi-smoke.json --out runs/x --dry-run
  python -m pipeline --config configs/pi/pi-smoke.json --login
"""
import argparse
import json
import platform
import shutil
import signal
import sys
import time
import uuid
from pathlib import Path

from .capture import Capture
from .config import expand_trials, load_config
from .data import load_selection, prepare
from .inference import (identify_model_id, launch_server, make_server_config, predict_one,
                        stop_server, verify_loaded_model)
from .metrics import read_predictions, score_predictions
from .wandb_log import login, publish


def write_json(path, value):
    """Atomic replace so an interrupted run never leaves half-written JSON."""
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def run_trial(config, trial, selected, root, experiment_id):
    out = root / 'trials' / trial['trial_id']
    out.mkdir(parents=True)
    settings = dict(trial['settings'], request_timeout_seconds=config['request_timeout_seconds'],
                    allow_truncation=config['allow_truncation'])
    model = trial['model']
    record = dict(trial, experiment_id=experiment_id, status='running', errors=[], warnings=[])

    def emit(event, **fields):
        row = {'event': event, 'trial_id': trial['trial_id'], 'monotonic_ns': time.monotonic_ns(),
               'wall_time_unix_ns': time.time_ns(), **fields}
        line = json.dumps(row, ensure_ascii=False)
        with (out / 'events.jsonl').open('a') as stream:
            stream.write(line + '\n')
        print(line, flush=True)

    predictions_path = out / 'predictions.jsonl'
    predictions_path.touch()
    capture = Capture(out, config['profiling'], settings['backend'], emit, config['telemetry_interval_seconds'])
    process = log = None
    interrupted = False
    try:
        emit('trial_start', settings=settings)
        with capture:
            try:
                source = Path(config.get('server_config', Path.home() / '.litert-lm/config.json'))
                original = json.loads(source.read_text()) if source.exists() else {}
                server_config = make_server_config(
                    original, settings['backend'], settings['cpu_threads'], model['id'],
                    settings['max_num_tokens'], speculative_decoding=trial['engine']['speculative_decoding'])
                write_json(out / 'native_server_config.json', server_config)
                command = capture.server_command(
                    [*trial['engine']['command'], '--config', str((out / 'native_server_config.json').resolve())])
                record['server_command'] = command
                process, log = launch_server(
                    command, config['server_url'], out / 'server.log', env=capture.server_environment(),
                    timeout=config['server_startup_timeout_seconds'], check_health=capture.check_health,
                    on_launch=capture.attach)
                identify_model_id(config['server_url'], model['id'])

                # Warm-ups reuse the selected examples but are never scored.
                warmup_pairs = [pair for pairs in selected.values() for pair in pairs]
                for index in range(config['warmup_requests']):
                    rid = f"{trial['trial_id']}:warmup:{index + 1}"
                    pair = warmup_pairs[index % len(warmup_pairs)]
                    with capture.request_span(rid, scored=False):
                        result = predict_one(pair, dict(settings, allow_truncation=True), config['server_url'],
                                             model['id'], rid, capture.first_text)
                    emit('warmup_result', request_id=rid, status=result['status'],
                         latency_seconds=result['latency_seconds'])
                    if result.get('interrupted'):
                        raise KeyboardInterrupt
                    if result['status'] != 'ok':
                        raise RuntimeError('Warm-up failed: ' + result['error'])

                if model['verify_loaded_file']:
                    evidence = verify_loaded_model(process.pid, model['path'])
                    record['model_evidence'] = evidence
                    capture.add_native_pids(p['pid'] for p in evidence['processes'])

                with predictions_path.open('a') as predictions:
                    for dataset, pairs in selected.items():
                        for number, pair in enumerate(pairs, 1):
                            capture.check_health()
                            if process.poll() is not None:
                                raise RuntimeError('Server exited during inference')
                            rid = f"{trial['trial_id']}:{dataset}:{number}"
                            with capture.request_span(rid):
                                result = predict_one(pair, settings, config['server_url'], model['id'],
                                                     rid, capture.first_text)
                            predictions.write(json.dumps(result, ensure_ascii=False) + '\n')
                            predictions.flush()
                            emit('prediction_saved', request_id=rid, status=result['status'],
                                 ttft_seconds=result.get('ttft_client_seconds'),
                                 latency_seconds=result.get('latency_seconds'))
                            if result.get('interrupted'):
                                raise KeyboardInterrupt
            finally:
                # Flush the trace before shutdown so it covers inference only.
                capture.stop_trace()
                stop_server(process, log)
                process = log = None
    except KeyboardInterrupt:
        interrupted = True
        record['errors'].append('Interrupted')
        emit('trial_interrupted')
    except Exception as exc:
        record['errors'].append(f'{type(exc).__name__}: {exc}')
        emit('trial_error', error=str(exc))
    finally:
        if process is not None:
            try:
                stop_server(process, log)
            except Exception as exc:
                record['errors'].append(f'Server cleanup: {exc}')

    try:
        rows = read_predictions(selected, predictions_path)
        scores = score_predictions(selected, rows)
        if not scores['complete']:
            record['errors'].append('Not all selected translations succeeded')
    except Exception as exc:
        scores = None
        record['errors'].append(f'Scoring: {exc}')
    profiling = capture.validate()
    # GPU trace problems are reported but never fail the measured trial.
    record['warnings'] += profiling['warnings'] + profiling['errors'] + profiling['skipped_reasons']
    write_json(out / 'summary.json', {'scores': scores, 'profiling': profiling,
                                      'telemetry': capture.telemetry.summary})
    record['status'] = 'interrupted' if interrupted else ('failed' if record['errors'] else 'complete')
    write_json(out / 'manifest.json', record)
    emit('trial_end', status=record['status'], gpu_trace=profiling['status'])
    return record


def check_inputs(config):
    """Fail before starting any server if a model file or engine executable is missing."""
    problems = []
    for alias, entry in config['models'].items():
        if not Path(entry['path']).is_file():
            problems.append(f'{alias}: missing model {entry["path"]}')
        if not shutil.which(entry['engine']['command'][0]):
            problems.append(f'{alias}: engine executable not found: {entry["engine"]["command"][0]}')
    if problems:
        raise ValueError('; '.join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Print the resolved config and trials, then exit')
    parser.add_argument('--login', action='store_true', help='Authenticate to the config\'s W&B server, then exit')
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.login:
            print(json.dumps(login(config['wandb']), indent=2))
            return
        if args.out is None:
            parser.error('--out is required')
        trials = expand_trials(config)
        data = Path(config['data']['directory'])
        if args.dry_run:
            counts = 'prepare datasets first'
            if (data / 'manifest.json').exists():
                _, selection = load_selection(data, config['data']['datasets'], config['data'].get('limit_per_dataset', 0))
                counts = {name: len(pairs) for name, pairs in selection.items()}
            print(json.dumps({'configuration': config, 'trials': trials, 'example_counts': counts}, indent=2))
            return
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error('Use an empty output directory')
        check_inputs(config)
        if not (data / 'manifest.json').exists() and config['data'].get('prepare_if_missing', False):
            prepare(data)
        dataset_manifest, selected = load_selection(data, config['data']['datasets'],
                                                    config['data'].get('limit_per_dataset', 0))
        import psutil  # noqa: F401  (fail on missing dependencies before any server starts)
        import sacrebleu  # noqa: F401
    except (ValueError, KeyError, OSError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'experiment_id': uuid.uuid4().hex, 'configuration': config,
                'configuration_file': str(args.config.resolve()), 'dataset_manifest': dataset_manifest,
                'platform': platform.platform(), 'python': sys.version, 'status': 'running',
                'planned_trials': [t['trial_id'] for t in trials], 'trials': []}
    write_json(root / 'manifest.json', manifest)

    def interrupt(signum, frame):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        for trial in trials:
            result = run_trial(config, trial, selected, root, manifest['experiment_id'])
            manifest['trials'].append(result)
            write_json(root / 'manifest.json', manifest)
            if result['status'] == 'interrupted':
                break
    finally:
        signal.signal(signal.SIGTERM, previous)
        complete = (len(manifest['trials']) == len(trials)
                    and all(t['status'] == 'complete' for t in manifest['trials']))
        manifest['status'] = 'complete' if complete else 'failed'
        write_json(root / 'manifest.json', manifest)

    try:
        manifest['publication'] = publish(root, manifest)
    except Exception as exc:
        manifest['publication'] = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
    write_json(root / 'manifest.json', manifest)
    print(json.dumps({'status': manifest['status'], 'out': str(root),
                      'trials': {t['trial_id']: t['status'] for t in manifest['trials']},
                      'publication': manifest['publication']}, indent=2))
    raise SystemExit(0 if complete and manifest['publication']['status'] != 'failed' else 1)


if __name__ == '__main__':
    main()
