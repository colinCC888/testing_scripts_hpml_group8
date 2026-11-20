"""Traceable translation sweep: prepare → capture/infer → score → publish."""
import argparse
import hashlib
import json
import platform
import shlex
import signal
import sys
import time
import uuid
from pathlib import Path

from .cpu_report import build_cpu_reports
from .data import hash_file, load_selection, prepare
from .inference import (identify_model_id, launch_server, make_server_config,
                        predict_one, stop_server, verify_loaded_model)
from .metrics import score_predictions
from .nvidia import GPU_IN_USE_MB, gpu_use_evidence
from .profiling import Capture
from .reporting import (apply_wandb_url, login_wandb, publish, resolve_wandb,
                        write_json, summarize_trials)


def load_config_layer(path):
    """Resolve each file's paths relative to THAT file, before merging a setup."""
    layer = json.loads(path.read_text())
    if not isinstance(layer,dict):
        raise ValueError('Configuration files must contain a JSON object')
    for key in ('model','data','profiling','wandb'):
        if key in layer and not isinstance(layer[key],dict):
            raise ValueError(f'{key} must be a JSON object')
    base = path.resolve().parent
    def resolve(value):
        result = Path(value).expanduser()
        return str((base/result).resolve()) if not result.is_absolute() else str(result.resolve())
    for section,key in (('model','path'),('data','directory')):
        if section in layer and key in layer[section]:
            layer[section][key] = resolve(layer[section][key])
    if layer.get('server_config'):
        layer['server_config'] = resolve(layer['server_config'])
    for key in ('perf','tracebox','trace_processor','trace_marker','mesa_build','gpu_icd'):
        value = layer.get('profiling',{}).get(key)
        if value and ('/' in value or key in ('mesa_build','trace_marker','gpu_icd')):
            layer['profiling'][key] = resolve(value)
    # Resolve links per layer so a machine's explicit entity/project can override
    # a destination inherited from the experiment file.
    if layer.get('wandb',{}).get('url'):
        layer['wandb'] = apply_wandb_url(layer['wandb'],layer['wandb']['url'])
    return layer


def merge_setup(config, setup):
    """Objects merge recursively; explicit values/lists replace earlier values."""
    result = dict(config)
    for key,value in setup.items():
        if isinstance(value,dict) and isinstance(result.get(key),dict):
            result[key] = merge_setup(result[key],value)
        else:
            result[key] = value
    return result


def read_config(path, setup=None, wandb_url=None):
    """Experiment → machine setup → CLI destination, then defaults/validation."""
    config = load_config_layer(path)
    if setup is not None:
        config = merge_setup(config,load_config_layer(setup))
    if wandb_url is not None:
        config['wandb'] = apply_wandb_url(config.get('wandb',{}),wandb_url)
    known = {'model','data','configurations','repetitions','warmup_requests',
             'request_timeout_seconds','allow_truncation','telemetry_interval_seconds',
             'power_command','profiling','wandb','server_command','server_url','server_config',
             'server_startup_timeout_seconds','slo_latency_seconds'}
    unknown = config.keys() - known
    if unknown:
        raise ValueError(f'Unknown config keys: {sorted(unknown)}')
    config.setdefault('repetitions',1)
    config.setdefault('warmup_requests',1)
    config.setdefault('request_timeout_seconds',300)
    config.setdefault('server_startup_timeout_seconds',150)
    config.setdefault('telemetry_interval_seconds',2)
    config.setdefault('allow_truncation',True)
    config.setdefault('profiling',{'mode':'local'})
    config.setdefault('wandb',{'mode':'disabled'})
    config.setdefault('server_url','http://127.0.0.1:9379')
    config.setdefault('server_command',['litert','lm','serve','--host','127.0.0.1','--port','9379'])
    for key, minimum in [('repetitions',1),('warmup_requests',0)]:
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    for key in ('request_timeout_seconds','server_startup_timeout_seconds','telemetry_interval_seconds'):
        if not isinstance(config[key],(int,float)) or config[key] <= 0:
            raise ValueError(f'{key} must be positive')
    mode = config['profiling'].get('mode','local')
    if mode not in ('none','local','full'):
        raise ValueError('profiling.mode must be none, local, or full')
    if mode == 'full' and not config['model'].get('verify_loaded_file',True):
        raise ValueError('Full mode requires model.verify_loaded_file=true')
    if config['profiling'].get('gpu_vendor','v3d') not in ('v3d','nvidia'):
        raise ValueError('profiling.gpu_vendor must be v3d (Pi) or nvidia')
    index = config['profiling'].get('nvidia_gpu_index',0)
    if type(index) is not int or index < 0:
        raise ValueError('profiling.nvidia_gpu_index must be an integer >= 0')
    config['wandb'] = resolve_wandb(config['wandb'])
    names = config['data']['datasets']
    if not names or len(set(names)) != len(names) or any(n not in ('iwslt2017','wmt24pp') for n in names):
        raise ValueError('Choose unique dataset names: iwslt2017, wmt24pp')
    limit = config['data'].get('limit_per_dataset',0)
    if type(limit) is not int or limit < 0:
        raise ValueError('limit_per_dataset must be an integer >= 0')
    configs = config['configurations']
    if not configs or len({json.dumps(c,sort_keys=True) for c in configs}) != len(configs):
        raise ValueError('Require a nonempty list of unique configurations')
    for settings in configs:
        required = {'backend','cpu_threads','max_output_tokens'}
        if not required <= settings.keys() or settings.keys() - required - {'max_num_tokens'}:
            raise ValueError('Each configuration needs backend, cpu_threads, max_output_tokens; max_num_tokens is optional')
        if settings['backend'] not in ('cpu','gpu'):
            raise ValueError('backend must be cpu or gpu')
        if any(type(settings[k]) is not int or settings[k] < 1 for k in ('cpu_threads','max_output_tokens')):
            raise ValueError('Threads and output tokens must be positive integers')
        capacity = settings.get('max_num_tokens')
        if capacity is not None:
            if type(capacity) is not int or capacity < 1:
                raise ValueError('max_num_tokens must be a positive integer or null')
            if capacity <= settings['max_output_tokens']:
                raise ValueError('max_num_tokens must leave room for input as well as max_output_tokens')
    return config


def expand_trials(config, model_hash=None):
    """One server per configuration/repetition, always using prepared translations."""
    output = []
    for settings in config['configurations']:
        identity = {'model':config['model'], 'model_sha256':model_hash, 'settings':settings,
                    'temperature':0, 'thinking':False, 'speculative_decoding':False}
        cid = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
        for repetition in range(1,config['repetitions']+1):
            output.append({'config_id':cid, 'repetition':repetition,
                           'trial_id':f'{cid}-r{repetition}', 'settings':settings})
    return output


def run_trial(config, trial, selected, root, experiment_id, model_hash):
    """The complete measured lifecycle is visible here; preserve evidence on failure."""
    out = root/'trials'/trial['trial_id']
    out.mkdir(parents=True)
    record = dict(trial, experiment_id=experiment_id, status='running', errors=[],
                  selected_ids={ds:[p['id'] for p in pairs] for ds,pairs in selected.items()},
                  model_sha256=model_hash, profiling_mode=config['profiling']['mode'])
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
    capture = Capture(out,config['profiling'],trial['settings']['backend'],emit,
                      config['telemetry_interval_seconds'],config.get('power_command'))
    process = log = None
    interrupted = False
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
                                                     config['model']['id'],settings.get('max_num_tokens'))
                        record['capacity'] = {
                            'requested_max_num_tokens': settings.get('max_num_tokens'),
                            'declared_max_num_tokens': profile.get('models',{}).get(
                                config['model']['id'],{}).get('max_num_tokens',
                                profile.get('default',{}).get('max_num_tokens')),
                            'verification': 'server configuration only; actual KV allocation not measured'
                        }
                        write_json(out/'native_server_config.json',profile)
                        native = config['server_command']
                        native = shlex.split(native) if isinstance(native,str) else list(native)
                        native += ['--config',str((out/'native_server_config.json').resolve())]
                        command = capture.server_command(native)
                        record['server_command'] = command
                        process,log = launch_server(command,config['server_url'],out/'server.log',
                            env=capture.server_environment(),timeout=config['server_startup_timeout_seconds'],
                            check_health=capture.check_health,on_launch=capture.attach)
                        identify_model_id(config['server_url'],config['model']['id'])
                    # All profiled model requests use prepared translation pairs.
                    # Warm-up cycles through the same selected examples, but is
                    # labeled separately and never enters scored predictions.
                    warmup_pairs = [pair for pairs in selected.values() for pair in pairs]
                    for index in range(config['warmup_requests']):
                        rid = f"{trial['trial_id']}:warmup:{index+1}"
                        pair = warmup_pairs[index % len(warmup_pairs)]
                        with capture.span(f'pipeline:{rid}'):
                            warmup = predict_one(pair,dict(settings,allow_truncation=True),config['server_url'],
                                config['model']['id'],rid,lambda ts: capture.first_text(rid,ts))
                        emit('warmup_result',request_id=rid,dataset=pair['dataset'],example_id=pair['id'],
                             status=warmup['status'],
                             latency_seconds=warmup['latency_seconds'])
                        if warmup.get('interrupted'):
                            raise KeyboardInterrupt
                        if warmup['status'] != 'ok':
                            raise RuntimeError('Warm-up failed: '+warmup['error'])
                    if config['model'].get('verify_loaded_file',True):
                        evidence = verify_loaded_model(process.pid,config['model']['path'])
                        record['model_evidence'] = evidence
                        capture.native_pids = [p['pid'] for p in evidence['processes']]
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
                                with capture.span(f'pipeline:request:{rid}'):
                                    result = predict_one(pair,settings,config['server_url'],config['model']['id'],
                                        rid,lambda ts: capture.first_text(rid,ts))
                                result.update(trial_id=trial['trial_id'],config_id=trial['config_id'],experiment_id=experiment_id)
                                predictions.write(json.dumps(result,ensure_ascii=False)+'\n')
                                predictions.flush()
                                emit('prediction_saved',request_id=rid,dataset=ds,status=result['status'])
                                if result.get('interrupted'):
                                    raise KeyboardInterrupt
                            emit('dataset_end',dataset=ds)
                finally:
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
    if profile_result['status'] == 'failed':
        record['errors'].extend(profile_result['errors'])
    inference_complete = bool(scores) and all(s['complete'] for s in scores.values())
    if not inference_complete:
        record['errors'].append('Not all selected translations succeeded')
    if capture.monitor.errors:
        record['errors'].extend(capture.monitor.errors)
    telemetry_path = out/'telemetry_summary.json'
    telemetry = json.loads(telemetry_path.read_text()) if telemetry_path.exists() else {}
    # LiteRT-LM can fall back to CPU; never report such a trial as a GPU measurement.
    if settings['backend'] == 'gpu' and telemetry.get('gpu') and not gpu_use_evidence(telemetry):
        record['errors'].append(f'Requested GPU backend but NVML saw under {GPU_IN_USE_MB} MB of GPU memory in use; '
                                'the server likely ran on CPU (check server.log and Vulkan visibility)')
    summary = {'datasets':scores,'profiling':profile_result,'telemetry':telemetry,
               'inference_complete':inference_complete,'quality_complete':inference_complete}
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
        model = Path(config['model']['path'])
        if not model.is_file():
            parser.error(f'Missing model: {model}; edit model.path and model.id in the config')
        if not (data/'manifest.json').exists() and config['data'].get('prepare_if_missing',False):
            prepare(data)
        dataset_manifest,selected = load_selection(data,config['data']['datasets'],config['data'].get('limit_per_dataset',0))
        # Fail dependency checks before starting any model process.
        import psutil
        import sacrebleu
        model_hash = hash_file(model)
    except (ValueError,KeyError,OSError,ImportError) as exc:
        parser.error(str(exc))
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    manifest = {'schema_version':1,'experiment_id':uuid.uuid4().hex,'configuration':config,
                'configuration_sources':sources,
                'model_sha256':model_hash,'dataset_manifest':dataset_manifest,
                'platform':platform.platform(),'python':sys.version,
                'status':'running','publication':{'status':'not_started'},'trials':[]}
    trials = expand_trials(config,model_hash)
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
        manifest['publication'] = publish(root,config['wandb'])
    except Exception as exc:
        manifest['publication'] = {'status':'failed','error':str(exc)}
    write_json(root/'manifest.json',manifest)
    success = (manifest['status']=='complete' and manifest['cpu_reports']['status']=='complete'
               and manifest['publication']['status'] != 'failed')
    raise SystemExit(0 if success else 1)


if __name__ == '__main__':
    main()
