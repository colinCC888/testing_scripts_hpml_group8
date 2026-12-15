"""Traceable translation sweep: prepare → capture/infer → score → publish."""
import argparse
import hashlib
import json
import os
import platform
import shlex
import signal
import sys
import time
import uuid
from pathlib import Path

from .comparison_report import build_comparison_report
from .cpu_report import build_cpu_reports
from .data import hash_file, load_selection, prepare
from .experiment_config import expand_trials, inspect_alias_files, read_config
from .inference import (identify_model_id, launch_server, make_server_config,
                        predict_one, stop_server, verify_loaded_model)
from .metrics import score_predictions
from .nvidia import GPU_IN_USE_MB, gpu_use_evidence
from .profiling import Capture
from .cpu_profiling_main import Capture as MainCapture
from .reporting import login_wandb, publish, summarize_trials, write_json
from .trace_summary import summarize_capture


def run_trial(config, trial, selected, root, experiment_id, model_hash):
    """The complete measured lifecycle is visible here; preserve evidence on failure."""
    model = trial.get('model') or config['model']
    engine = trial.get('engine', {})
    speculative_decoding = engine.get('speculative_decoding', False)
    out = root/'trials'/trial['trial_id']
    out.mkdir(parents=True)
    record = dict(trial, experiment_id=experiment_id, status='running', errors=[],
                  selected_ids={ds:[p['id'] for p in pairs] for ds,pairs in selected.items()},
                  model_sha256=trial.get('model_sha256', model_hash), profiling_mode=config['profiling']['mode'])
    def emit(event, **fields):
        row = dict(event=event, trial_id=trial['trial_id'], monotonic_ns=time.monotonic_ns(),
                   wall_time_unix_ns=time.time_ns())
        row.update(fields)
        with (out/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row,ensure_ascii=False),flush=True)
    write_json(out/'manifest.json',record)
    prediction_path = out/'predictions.jsonl'
    prediction_path.touch()
    gpu_trace = (trial['settings']['backend'] == 'gpu'
                 and config['profiling'].get('gpu_vendor', 'v3d') == 'v3d'
                 and config['profiling'].get('mode', 'full') in ('trace', 'full'))
    # Main owns the CPU and non-V3D profiler lifecycle; GPU capture is isolated.
    capture_class = Capture if gpu_trace else MainCapture
    capture = capture_class(out,config['profiling'],trial['settings']['backend'],emit,
                            config['telemetry_interval_seconds'],config.get('power_command'))
    process = log = None
    interrupted = False
    observed_speculation = set()
    settings = dict(trial['settings'],request_timeout_seconds=config['request_timeout_seconds'],
                    allow_truncation=config['allow_truncation'])
    try:
        emit('trial_start',settings=settings)
        with capture:
            with capture.span(f"pipeline:{trial['trial_id']}:lifecycle"):
                try:
                    with capture.span(f"pipeline:{trial['trial_id']}:startup"):
                        source = Path(config.get('server_config',Path.home()/'.litert-lm/config.json'))
                        original = json.loads(source.read_text()) if source.exists() else {}
                        profile = make_server_config(original,settings['backend'],settings['cpu_threads'],
                                                     model['id'],settings.get('max_num_tokens'),
                                                     speculative_decoding=speculative_decoding)
                        record['capacity'] = {
                            'requested_max_num_tokens': settings.get('max_num_tokens'),
                            'declared_max_num_tokens': profile.get('models',{}).get(
                                model['id'],{}).get('max_num_tokens',
                                profile.get('default',{}).get('max_num_tokens')),
                            'verification': 'server configuration only; actual KV allocation not measured'
                        }
                        write_json(out/'native_server_config.json',profile)
                        native = engine['command'] if engine else config['server_command']
                        native = shlex.split(native) if isinstance(native,str) else list(native)
                        if 'engine_executable' in trial:
                            native[0] = trial['engine_executable']
                        if engine:
                            record['optimization_evidence'] = {
                                'speculative_decoding_requested': speculative_decoding,
                                'status': 'requested_only',
                            }
                        native += ['--config',str((out/'native_server_config.json').resolve())]
                        command = capture.server_command(native)
                        record['server_command'] = command
                        process,log = launch_server(command,config['server_url'],out/'server.log',
                            env=capture.server_environment(),timeout=config['server_startup_timeout_seconds'],
                            check_health=capture.check_health,on_launch=capture.attach)
                        identify_model_id(config['server_url'],model['id'])
                    # All profiled model requests use prepared translation pairs.
                    # Warm-up cycles through the same selected examples, but is
                    # labeled separately and never enters scored predictions.
                    warmup_pairs = [pair for pairs in selected.values() for pair in pairs]
                    for index in range(config['warmup_requests']):
                        rid = f"{trial['trial_id']}:warmup:{index+1}"
                        pair = warmup_pairs[index % len(warmup_pairs)]
                        with (capture.request_span(rid, scored=False) if gpu_trace else capture.span(f'pipeline:{rid}')):
                            warmup = predict_one(pair,dict(settings,allow_truncation=True),config['server_url'],
                                model['id'],rid,lambda ts: capture.first_text(rid,ts))
                        emit('warmup_result',request_id=rid,dataset=pair['dataset'],example_id=pair['id'],
                             status=warmup['status'],
                             latency_seconds=warmup['latency_seconds'])
                        if 'speculative_decoding_active' in warmup:
                            observed_speculation.add(warmup['speculative_decoding_active'])
                        if warmup.get('interrupted'):
                            raise KeyboardInterrupt
                        if warmup['status'] != 'ok':
                            raise RuntimeError('Warm-up failed: '+warmup['error'])
                    if model.get('verify_loaded_file',True):
                        evidence = verify_loaded_model(process.pid,model['path'])
                        record['model_evidence'] = evidence
                        capture.native_pids = (sorted(set(capture.native_pids) | {p['pid'] for p in evidence['processes']})
                                               if gpu_trace else [p['pid'] for p in evidence['processes']])
                    else:
                        record['model_evidence'] = {'verified':False,'note':'Alias-to-file binding not verified; explicitly disabled in local config'}
                    with prediction_path.open('a') as predictions:
                        for ds,pairs in selected.items():
                            emit('dataset_start',dataset=ds,count=len(pairs))
                            for pair in pairs:
                                capture.check_health()
                                if process.poll() is not None:
                                    raise RuntimeError('Native server exited during inference')
                                example_hash = hashlib.sha256(pair['id'].encode()).hexdigest()[:16]
                                rid = f"{trial['trial_id']}:{ds}:{example_hash}"
                                with (capture.request_span(rid) if gpu_trace else capture.span(f'pipeline:request:{rid}')):
                                    result = predict_one(pair,settings,config['server_url'],model['id'],
                                        rid,lambda ts: capture.first_text(rid,ts))
                                result.update(trial_id=trial['trial_id'],config_id=trial['config_id'],experiment_id=experiment_id)
                                if 'speculative_decoding_active' in result:
                                    observed_speculation.add(result['speculative_decoding_active'])
                                predictions.write(json.dumps(result,ensure_ascii=False)+'\n')
                                predictions.flush()
                                emit('prediction_saved',request_id=rid,dataset=ds,status=result['status'])
                                if result.get('interrupted'):
                                    raise KeyboardInterrupt
                            emit('dataset_end',dataset=ds)
                finally:
                    if gpu_trace:
                        capture.stop_trace()
                    with capture.span(f"pipeline:{trial['trial_id']}:shutdown"):
                        stop_server(process,log)
                        process = log = None
    except KeyboardInterrupt:
        interrupted = True
        record['errors'].append('Interrupted')
        emit('trial_interrupted')
    except Exception as exc:
        record['errors'].append(str(exc))
        emit('trial_error',error=str(exc))
    finally:
        # Covers startup failures and a failure entering the shutdown span itself.
        if process is not None:
            try:
                stop_server(process,log)
            except Exception as exc:
                record['errors'].append('Server cleanup: '+str(exc))
    emit('scoring_start')
    try:
        scores = score_predictions(selected,prediction_path,config.get('slo_latency_seconds'))
    except Exception as exc:
        scores = {}
        record['errors'].append('Scoring: '+str(exc))
    profile_result = capture.validate()
    if gpu_trace and os.environ.get('HPML_GPU_OPERATION_LABELS') == '1':
        checks = profile_result.get('checks', {})
        cpu_warning_only = (profile_result['status'] == 'captured_unvalidated'
                            and bool(checks.get('cpu_sampling_warnings'))
                            and not capture.marker_unavailable_reason
                            and checks.get('gpu_events_captured')
                            and checks.get('gpu_litert_attribution') == 'confirmed')
        if (profile_result['status'] == 'complete' or cpu_warning_only) and capture.processor:
            from .gpu_operation_trace import run_for_capture
            profile_result['operation_trace'] = run_for_capture(out, capture.processor)
        else:
            profile_result['operation_trace'] = {
                'status': 'skipped', 'reason': 'GPU trace must pass SQL validation first'}
    if gpu_trace:
        profile_result['operator_profiling'] = {
            'status': 'unavailable',
            'reason': 'Python litert-lm serve does not expose timestamped LiteRT operator events',
        }
    if engine and observed_speculation:
        evidence = record['optimization_evidence']
        evidence['observed'] = sorted(observed_speculation)
        evidence['status'] = 'verified' if observed_speculation == {speculative_decoding} else 'mismatch'
        if evidence['status'] == 'mismatch':
            record['errors'].append('Runtime reported speculative decoding inconsistent with the trial configuration')
    if profile_result['status'] == 'failed':
        record['errors'].extend(profile_result['errors'])
    inference_complete = bool(scores) and all(s['complete'] for s in scores.values())
    if not inference_complete:
        record['errors'].append('Not all selected translations succeeded')
    if capture.monitor.errors and not getattr(capture, 'profiling_skipped', []):
        record['errors'].extend(capture.monitor.errors)
    telemetry_path = out/'telemetry_summary.json'
    telemetry = json.loads(telemetry_path.read_text()) if telemetry_path.exists() else {}
    # LiteRT-LM can fall back to CPU; never report such a trial as a GPU measurement.
    if settings['backend'] == 'gpu' and telemetry.get('gpu') and not gpu_use_evidence(telemetry):
        record['errors'].append(f'Requested GPU backend but NVML saw under {GPU_IN_USE_MB} MB of GPU memory in use; '
                                'the server likely ran on CPU (check server.log and Vulkan visibility)')
    summary = {'datasets':scores,'profiling':profile_result,'telemetry':telemetry,
               'inference_complete':inference_complete,'quality_complete':inference_complete}
    if gpu_trace and 'alias' in trial:
        summary['hotspots'] = summarize_capture(capture, trial['trial_id'], profile_result)
    write_json(out/'summary.json',summary)
    record['status'] = 'interrupted' if interrupted else ('failed' if record['errors'] else 'complete')
    record['files'] = {str(p.relative_to(out)):hash_file(p) for p in out.iterdir()
                       if p.is_file() and p.name != 'manifest.json'}
    write_json(out/'manifest.json',record)
    emit('trial_end',status=record['status'])
    # Events are append-only, so hash them only after the final event.
    record['files']['events.jsonl'] = hash_file(out/'events.jsonl')
    write_json(out/'manifest.json',record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--setup',type=Path,help='Machine-specific JSON overrides for paths, tools and W&B')
    parser.add_argument('--wandb-url',help='Override W&B destination with an API URL or browser project URL')
    parser.add_argument('--login',action='store_true',help='Authenticate to the resolved W&B server and exit without inference')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    try:
        config = read_config(args.config,args.setup,args.wandb_url)
        sources = {'experiment':str(args.config.resolve()),
                   'setup':str(args.setup.resolve()) if args.setup else None,
                   'wandb_url_override':args.wandb_url is not None}
        if args.login and args.dry_run:
            parser.error('--login and --dry-run are separate actions')
        if args.login:
            print(json.dumps({'wandb_destination':config['wandb']},indent=2))
            try:
                print(json.dumps(login_wandb(config['wandb']),indent=2))
            except Exception as exc:
                parser.error(f'W&B login failed: {exc}')
            return
        if args.out is None:
            parser.error('--out is required for a run or dry-run')
        data = Path(config['data']['directory'])
        if args.dry_run:
            counts = 'unresolved: prepare datasets before inference'
            if (data/'manifest.json').exists():
                _,selection = load_selection(data,config['data']['datasets'],config['data'].get('limit_per_dataset',0))
                counts = {ds:len(pairs) for ds,pairs in selection.items()}
            print(json.dumps({'configuration':config,'configuration_sources':sources,
                              'wandb_destination':config['wandb'],'trials':expand_trials(config),
                              'example_counts':counts,'trial_ids_provisional':True},indent=2))
            return
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error('Use an empty output directory')
        alias_files = inspect_alias_files(config) if 'models' in config else None
        model_hash = None
        if alias_files is None:
            model = Path(config['model']['path'])
            if not model.is_file():
                parser.error(f'Missing model: {model}; edit model.path and model.id in the config')
            model_hash = hash_file(model)
        if not (data/'manifest.json').exists() and config['data'].get('prepare_if_missing',False):
            prepare(data)
        dataset_manifest,selected = load_selection(data,config['data']['datasets'],config['data'].get('limit_per_dataset',0))
        # Fail dependency checks before starting any model process.
        import psutil
        import sacrebleu
    except (ValueError,KeyError,OSError,ImportError) as exc:
        parser.error(str(exc))
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    manifest = {'schema_version':1,'experiment_id':uuid.uuid4().hex,'configuration':config,
                'configuration_sources':sources,
                'model_sha256':model_hash,'dataset_manifest':dataset_manifest,
                'platform':platform.platform(),'python':sys.version,
                'status':'running','publication':{'status':'not_started'},'trials':[]}
    trials = expand_trials(config,model_hash,alias_files)
    manifest['planned_trials'] = trials
    write_json(root/'manifest.json',manifest)
    old_handler = signal.getsignal(signal.SIGTERM)
    def interrupt(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    try:
        for trial in trials:
            result = run_trial(config,trial,selected,root,manifest['experiment_id'],model_hash)
            manifest['trials'].append(result)
            write_json(root/'manifest.json',manifest)
            if result['status'] == 'interrupted':
                break
    finally:
        signal.signal(signal.SIGTERM,old_handler)
        done = {t['trial_id'] for t in manifest['trials']}
        manifest['unstarted_trials'] = [t['trial_id'] for t in trials if t['trial_id'] not in done]
        complete = not manifest['unstarted_trials'] and all(t['status']=='complete' for t in manifest['trials'])
        manifest['status'] = 'complete' if complete else 'failed'
        write_json(root/'manifest.json',manifest)
        summarize_trials(root,manifest)
    try:
        build_cpu_reports(root,manifest['trials'])
        manifest['cpu_reports'] = {'status':'complete'}
    except Exception as exc:
        manifest['cpu_reports'] = {'status':'failed','error':str(exc)}
        print(f'CPU reporting failed: {exc}',file=sys.stderr)
    write_json(root/'manifest.json',manifest)
    try:
        if 'models' in config:
            wandb_settings = config['wandb']
            build_comparison_report(
                root, manifest, wandb_settings.get('include_temperature', False),
                include_cpu_utilization=wandb_settings.get('include_cpu_utilization', False),
                include_gpu_utilization=wandb_settings.get('include_gpu_utilization', False),
            )
            manifest['comparison_report'] = {'status': 'complete', 'table': 'comparison_summary.json'}
    except Exception as exc:
        manifest['comparison_report'] = {'status': 'failed', 'error': str(exc)}
        print(f'Comparison reporting failed: {exc}', file=sys.stderr)
    write_json(root/'manifest.json',manifest)
    try:
        manifest['publication'] = publish(root,config['wandb'])
    except Exception as exc:
        manifest['publication'] = {'status':'failed','error':str(exc)}
    write_json(root/'manifest.json',manifest)
    success = (manifest['status']=='complete' and manifest['cpu_reports']['status']=='complete'
               and manifest.get('comparison_report', {}).get('status') != 'failed'
               and manifest['publication']['status'] != 'failed')
    raise SystemExit(0 if success else 1)


if __name__ == '__main__':
    main()
