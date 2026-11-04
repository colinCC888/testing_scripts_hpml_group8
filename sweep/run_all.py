#!/usr/bin/env python3
"""Native LiteRT-LM synthetic sweep + full translation evaluation PER CONFIGURATION.

Native CLI handles all inference. The Python code only orchestrates, measures and scores.
Each unique (backend, CPU threads, decode output limit, synthetic prefill label)
gets its own persistent native server and separate scores on BOTH datasets.
Synthetic prefill size is NOT a real-translation input truncation setting.
"""
import argparse
import csv
import hashlib
import json
import os
import shlex
import statistics
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

from device_monitor import DeviceMonitor
from evaluate_translations import evaluate, identify_model_id, sha256_file, chat_stream
from prepare_datasets import prepare
from sweep import build_configs, gpu_env


def command_output(argv, timeout=15):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_sweep_rows(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def contains_config_option(command):
    # Some builds advertise --config on the parent command, not on serve --help.
    candidates = [command + ['--help']]
    if len(command) >= 2 and command[1] == 'lm':
        candidates.append(command[:2] + ['--help'])
    candidates.append(command[:1] + ['--help'])
    return any('--config' in (command_output(a) or '') for a in candidates)


def make_server_config(original, backend, threads, model_id=None):
    """Return config for a native server. Never write global ~/.litert-lm/config.json.

    Override all pre-existing per-model configurations so they cannot silently
    override the requested backend or CPU thread count. Only known engine flags.
    """
    config = json.loads(json.dumps(original))
    if not isinstance(config, dict):
        raise ValueError('Expected object in existing LiteRT-LM config')
    overrides = {'backend': backend, 'cpu_thread_count': threads, 'speculative_decoding': False,
                 'temperature': 0, 'thinking': False}
    config.setdefault('default', {}).update(overrides)
    for key, val in config.get('models', {}).items():
        if isinstance(val, dict):
            val.update(overrides)
    if model_id:
        config.setdefault('models', {}).setdefault(model_id, {}).update(overrides)
    return config


def server_profile(model_id, config_path):
    data = json.loads(Path(config_path).read_text(encoding='utf-8'))
    profile = dict(data.get('default', {}))
    profile.update(data.get('models', {}).get(model_id, {}))
    return {'config_path': str(Path(config_path).resolve()),
            'declared_settings': profile,
            'backend_verified_by_profiler': False,
            'note': 'config is passed to native server; actual delegate/backend requires native logs/trace verification'}


def server_ready(base_url):
    from evaluate_translations import json_get
    data = json_get(base_url.rstrip('/') + '/v1/models')
    if not isinstance(data.get('data'), list):
        raise RuntimeError('/v1/models invalid response')


def launch_server(cmd, base_url, logfile, env=None, timeout=150):
    import urllib.parse
    target = urllib.parse.urlparse(base_url)
    if target.hostname not in ('localhost', '127.0.0.1', '::1'):
        raise RuntimeError('Managed native server must bind locally (127.0.0.1)')
    host, port = target.hostname, target.port or 80
    with socket.socket() as probe:
        probe.settimeout(.7)
        if probe.connect_ex((host, port)) == 0:
            raise RuntimeError(f'Port {port} already occupied; stop the other model server first')
    logfile.parent.mkdir(parents=True, exist_ok=True)
    f = logfile.open('w', encoding='utf-8')
    try:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            if p.poll() is not None:
                raise RuntimeError(f'Server exited {p.returncode}; review {logfile}')
            try:
                server_ready(base_url)
                return p, f
            except (urllib.error.URLError, TimeoutError, KeyError, RuntimeError, ValueError):
                time.sleep(1)
        raise TimeoutError(f'Server startup timed out; review {logfile}')
    except BaseException:
        if 'p' in locals() and p.poll() is None:
            p.terminate()
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
        f.close()
        raise


def stop_server(p, stream):
    if p is not None:
        p.terminate()
        try: p.wait(timeout=20)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    if stream is not None:
        stream.close()


def warm_up(base_url, mid, count, output_limit, timeout):
    records = []
    for i in range(count):
        started = time.perf_counter()
        output = chat_stream(base_url, mid,
            'Translate from English to Simplified Chinese. Output only the translation: Hello.',
            max_tokens=output_limit, timeout=timeout)
        records.append({'index': i, 'elapsed_seconds': round(time.perf_counter()-started, 5),
                        'text_present': bool(output[0]), 'finish_reason': output[3]})
    return records


def eval_key(config):
    """Settings that actually change a real translation run.

    Synthetic prefill is only a label for translation, so configs differing only in
    prefill would re-translate identical prompts on an identical server.
    """
    return f"{config['backend']}_d{config['decode_tokens']}_t{config['cpu_thread_count']}"


def flatten_row(config, dataset, repetition, result, monitor):
    """Always return a single wide W&B/table row, including nulls for unavailable values."""
    def quantile(key, q):
        item = result.get(key)
        return item.get(q) if isinstance(item, dict) else None
    return {'config_id': config['id'], 'backend': config['backend'],
        'cpu_threads': config['cpu_thread_count'], 'synthetic_prefill_tokens': config['prefill_tokens'],
        'translation_max_output_tokens': config['decode_tokens'],
        'dataset': dataset, 'repetition': repetition,
        'chrfpp': result.get('chrfpp'), 'chrfpp_partial': result.get('chrfpp_partial'),
        'complete': result.get('complete'), 'expected': result.get('requested_examples'),
        'succeeded': result.get('succeeded'), 'failed_or_missing': result.get('failed_or_missing'),
        'truncated_outputs': result.get('truncated_outputs'),
        'latency_p50_s': quantile('latency_seconds', 'median'),
        'latency_p90_s': quantile('latency_seconds', 'p90'),
        'latency_p95_s': quantile('latency_seconds', 'p95'),
        'latency_p99_s': quantile('latency_seconds', 'p99'),
        'ttft_client_p50_s': quantile('ttft_client_seconds', 'median'),
        'ttft_client_p95_s': quantile('ttft_client_seconds', 'p95'),
        'ttft_client_p99_s': quantile('ttft_client_seconds', 'p99'),
        'approx_tpot_p50_s': quantile('approximate_tpot_seconds', 'median'),
        'token_usage_coverage': result.get('completion_tokens_observed'),
        'completion_tokens_total': result.get('completion_tokens_total'),
        'completion_tokens_per_second': result.get('completion_tokens_per_second'),
        'requests_per_second': result.get('request_throughput_per_second'),
        'goodput_requests_per_second': result.get('goodput_requests_per_second'),
        'slo_latency_seconds': result.get('slo_latency_seconds'),
        'peak_server_rss_mb': monitor.get('process_tree_rss_mb_max'),
        'peak_system_ram_mb': monitor.get('system_ram_used_mb_max'),
        'peak_cpu_temp_c': monitor.get('cpu_temp_c_max'),
        'mean_cpu_utilization_pct': monitor.get('system_cpu_percent_mean'),
        'energy_joules': monitor.get('energy_joules'),
        'tokens_per_joule': (result.get('completion_tokens_total')/monitor['energy_joules']
                             if monitor.get('energy_joules') and
                             result.get('completion_tokens_observed') == result.get('succeeded') and
                             result.get('completion_tokens_total') is not None else None),
        'power_watts_mean': monitor.get('power_watts_mean'),
        'monitor_samples': monitor.get('sample_count'),
        'throttled_after': (monitor.get('throttling_after') or {}).get('currently_throttled'),
        'status': 'ok' if result.get('complete') else 'partial_or_failed'}


def write_table(rows, filename):
    if not rows:
        return
    filename.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with filename.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def wandb_log_table(run, rows, key, columns=None):
    import wandb
    cols = columns or list(dict.fromkeys(k for row in rows for k in row))
    def val(column, item):
        if item is None or item == '': return None
        if isinstance(item, bool): return item
        if isinstance(item, (int,float)): return item
        if column == 'any_throttled' and str(item).lower() in ('true', 'false'):
            return str(item).lower() == 'true'
        if column in ('id','backend','swept','status','config_id','dataset','direction'):
            return str(item)
        try:
            import math
            number = float(item)
            if math.isfinite(number): return number
        except (TypeError, ValueError):
            pass
        return str(item)
    if cols:
        run.log({key: wandb.Table(columns=cols,
                    data=[[val(c, row.get(c)) for c in cols] for row in rows])})


def summarize_repetitions(rows, expected_repetitions):
    """A single per-configuration/dataset score; only defined if all repeats complete."""
    groups = {}
    for row in rows:
        key = (row.get('config_id'), row.get('dataset'))
        groups.setdefault(key, []).append(row)
    output = []
    for (cid, ds), records in sorted(groups.items()):
        good = [r for r in records if r.get('complete') is True and
                isinstance(r.get('chrfpp'), (int,float))]
        scores = [r['chrfpp'] for r in good]
        complete = len(records) == expected_repetitions and len(good) == expected_repetitions
        output.append({'config_id':cid, 'dataset':ds,
                       'repetitions_expected':expected_repetitions,
                       'repetitions_complete':len(good), 'complete':complete,
                       'chrfpp_mean':round(statistics.mean(scores),4) if complete else None,
                       'chrfpp_stdev':(round(statistics.stdev(scores),4)
                                        if complete and len(scores)>1 else (0.0 if complete else None)),
                       'chrfpp_min':min(scores) if complete else None,
                       'chrfpp_max':max(scores) if complete else None})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='/home/team8/.litert-lm/models/gemma-4-E2B-it.litertlm/model.litertlm')
    parser.add_argument('--model-id', default=None, help='Registered native model alias; optional if exactly one')
    parser.add_argument('--out', default='results/final_per_config')
    parser.add_argument('--data-dir', default='data/prepared')
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--iwslt-split', default='test', choices=['test','validation','train'])
    parser.add_argument('--skip-sweep', action='store_true')
    parser.add_argument('--skip-eval', action='store_true')
    parser.add_argument('--mode', default='grid', choices=['grid','ofat'])
    parser.add_argument('--backend', default='cpu', help='cpu, gpu or cpu,gpu')
    parser.add_argument('--prefill-tokens', default='32,64,128,256,512,1024')
    parser.add_argument('--decode-tokens', default='32,64,128,256')
    parser.add_argument('--cpu-thread-count', default='1,2,3,4')
    parser.add_argument('--base-prefill', type=int, default=128)
    parser.add_argument('--base-decode', type=int, default=64)
    parser.add_argument('--base-threads', type=int, default=4)
    parser.add_argument('--runs', type=int, default=5, help='native repetitions per synthetic config')
    parser.add_argument('--eval-limit', type=int, default=0, help='0=all evaluation examples')
    parser.add_argument('--eval-repetitions', type=int, default=1, help='whole-dataset independent repetitions per config')
    parser.add_argument('--warmup-requests', type=int, default=1, help='excluded from scoring and timings')
    parser.add_argument('--sample-timeout', type=int, default=300)
    parser.add_argument('--slo-latency-seconds', type=float, default=None)
    parser.add_argument('--server-url', default='http://127.0.0.1:9379')
    parser.add_argument('--server-command', default='litert lm serve --host 127.0.0.1 --port 9379')
    parser.add_argument('--gpu-icd', default='/usr/share/vulkan/icd.d/broadcom_icd.json')
    parser.add_argument('--monitor-interval', type=float, default=2.0)
    parser.add_argument('--power-command', default=None,
                        help='OPTIONAL local executable producing one numeric W reading; calibrated external sensor only')
    parser.add_argument('--wandb-project', default='hpml-gemma-translation')
    parser.add_argument('--wandb-entity', default=None)
    parser.add_argument('--wandb-mode', choices=['online','offline','disabled'], default='offline')
    parser.add_argument('--name', default='final-per-configuration')
    parser.add_argument('--upload-predictions', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if min(args.runs, args.eval_repetitions, args.sample_timeout) < 1 or args.eval_limit < 0 or args.warmup_requests < 0:
        parser.error('runs, eval-repetitions, timeout >=1; eval-limit, warmup-requests >=0')
    if args.slo_latency_seconds is not None and args.slo_latency_seconds <= 0:
        parser.error('SLO must be positive')
    model = Path(args.model).expanduser()
    out = Path(args.out).expanduser()
    data_dir = Path(args.data_dir).expanduser()
    server_command = shlex.split(args.server_command)
    configs, baseline, backends = build_configs(args)
    sweep_dir = out / 'benchmark'
    sweep_cmd = [sys.executable, str(Path(__file__).with_name('sweep.py')),
        '--model', str(model), '--out', str(sweep_dir), '--mode', args.mode,
        '--backend', args.backend, '--prefill-tokens', args.prefill_tokens,
        '--decode-tokens', args.decode_tokens, '--cpu-thread-count', args.cpu_thread_count,
        '--base-prefill', str(args.base_prefill), '--base-decode', str(args.base_decode),
        '--base-threads', str(args.base_threads), '--gpu-icd', args.gpu_icd, '--runs', str(args.runs)]
    if args.resume: sweep_cmd.append('--resume')
    if args.dry_run:
        subprocess.run(sweep_cmd + ['--dry-run'], check=True) if not args.skip_sweep else None
        unique = len({eval_key(c) for c in configs})
        print(f'Per-config translation: {unique} unique (backend, threads, output limit) settings '
              f'for {len(configs)} configurations x 2 datasets x {args.eval_repetitions} repetitions '
              f'= {unique*2*args.eval_repetitions} dataset passes')
        print('Per dataset examples:', args.eval_limit or 'ALL; inspect data/prepared/manifest.json')
        print('Synthetic prefill is a label, NOT a changed real-translation prompt.')
        return
    if not model.is_file():
        raise SystemExit(f'Native model not found: {model}')
    if not args.skip_eval and not contains_config_option(server_command):
        raise SystemExit(f'Native server does not advertise --config: {server_command}; '
                         'upgrade/verify LiteRT-LM CLI before claiming per-config backends.')
    if args.prepare:
        manifest = prepare(data_dir, split=args.iwslt_split)
    else:
        manifest_file = data_dir / 'manifest.json'
        if not manifest_file.is_file(): raise SystemExit(f'Missing manifest {manifest_file}; run with --prepare')
        manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    for ds in ('iwslt2017', 'wmt24pp'):
        path = data_dir / manifest['datasets'][ds]['path']
        if not path.is_file() or sha256_file(path) != manifest['datasets'][ds]['sha256']:
            raise SystemExit(f'Missing or changed dataset {path}; rerun --prepare')
    model_hash = sha256_file(model)  # expensive 2.4GB read; exactly once
    provenance = {'model_path': str(model.resolve()), 'model_sha256': model_hash,
        'git_sha': command_output(['git','rev-parse','HEAD']),
        'litert_version': command_output(['litert','lm','--version']),
        'litert_describe': command_output(['litert','lm','describe',str(model)],timeout=60),
        'model_quantization': 'UNVERIFIED - inspect litert_describe / bundle metadata',
        'hardware_architecture': command_output(['uname','-m']),
        'kernel_version': command_output(['uname','-r']),
        'dataset_manifest': manifest, 'mode': args.mode, 'backends': backends,
        'configs': configs, 'synthetic_runs': args.runs,
        'eval_repetitions': args.eval_repetitions, 'eval_limit': args.eval_limit,
        'warmup_requests': args.warmup_requests, 'sample_timeout': args.sample_timeout,
        'slo_latency_seconds': args.slo_latency_seconds, 'server_command': server_command,
        'power_command_configured': bool(args.power_command),
        'prefill_is_synthetic_only': True, 'max_output_tokens_equals_decode_tokens': True,
        'benchmark_token_counts_not_real_translation_token_counts': True,
        'sampling_temperature': 0, 'thinking': False, 'speculative_decoding': False, 'batch_size': 1}
    old_settings = out / 'experiment_config.json'
    if old_settings.exists():
        old = json.loads(old_settings.read_text(encoding='utf-8'))
        frozen = ('model_sha256','dataset_manifest','mode','backends','configs','synthetic_runs',
                  'eval_repetitions','eval_limit','warmup_requests','sample_timeout',
                  'slo_latency_seconds','server_command','power_command_configured')
        changes = [key for key in frozen if old.get(key) != provenance[key]]
        if changes:
            raise RuntimeError(f'Changed experiment settings {changes}; choose a new --out folder')
    out.mkdir(parents=True, exist_ok=True)
    write_json(old_settings, provenance)
    existing_cfg = Path.home() / '.litert-lm' / 'config.json'
    orig = json.loads(existing_cfg.read_text(encoding='utf-8')) if existing_cfg.exists() else {}
    if not isinstance(orig, dict): raise RuntimeError('Native config.json must be an object')
    import wandb
    with wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                    mode=args.wandb_mode, name=args.name, config=provenance,
                    dir=str(out.resolve()), job_type='hpml-config-quality-grid') as run:
        if not args.skip_sweep:
            print('PHASE 1: Mine native benchmark (synthetic)', flush=True)
            subprocess.run(sweep_cmd, check=True)
        sweep_file = sweep_dir / 'sweep_summary.csv'
        benchmark_rows = load_sweep_rows(sweep_file) if sweep_file.is_file() else []
        if not benchmark_rows and not args.skip_eval:  # don't silently claim joined benchmark data
            raise RuntimeError('Missing native benchmark summaries; cannot match config IDs')
        if benchmark_rows:
            wandb_log_table(run, benchmark_rows, 'benchmark/sweep_all_configs')
        if args.skip_eval:
            return
        by_id = {row['id']: row for row in benchmark_rows}
        combined_rows = []
        evaluated = {}  # eval_key -> (config_id, rows) of the first successful evaluation
        for n,c in enumerate(configs,1):
            cid = c['id']
            cfg_dir = out / 'config_evaluations' / cid
            cfg_dir.mkdir(parents=True, exist_ok=True)
            native = by_id.get(cid)
            if native is None or native.get('status') != 'ok':
                result = {'config_id': cid, 'status': 'benchmark_failed',
                          'message': 'Native benchmark failed or missing; no translation evaluation claimed',
                          'benchmark': native}
                write_json(cfg_dir / 'status.json', result)
                for ds in ('iwslt2017', 'wmt24pp'):
                    for rep in range(1,args.eval_repetitions+1):
                        combined_rows.append({'config_id':cid, 'backend':c['backend'], 'dataset':ds,
                            'repetition':rep,'chrfpp':None,'complete':False,'status':'benchmark_failed'})
                write_table(combined_rows, out / 'quality_per_configuration.csv')
                print(f'[{n}/{len(configs)}] SKIP {cid}: native benchmark failed',flush=True)
                continue
            if eval_key(c) in evaluated:
                source_id, source_rows = evaluated[eval_key(c)]
                for row in source_rows:
                    combined_rows.append(dict(row, config_id=cid, synthetic_prefill_tokens=c['prefill_tokens'],
                                              translation_shared_with=source_id))
                write_json(cfg_dir / 'status.json', {'config_id':cid,'status':'ok',
                                                     'translation_shared_with':source_id})
                write_table(combined_rows, out / 'quality_per_configuration.csv')
                print(f'[{n}/{len(configs)}] {cid}: reusing translations of {source_id} '
                      '(prefill is a synthetic label only)',flush=True)
                continue
            profile_path = cfg_dir / 'native_server_config.json'
            write_json(profile_path, make_server_config(orig, c['backend'], c['cpu_thread_count'], args.model_id))
            # Per-config server lifecycle prevents a model cached under another profile.
            serve_cmd = server_command + ['--config', str(profile_path.resolve())]
            env = gpu_env(args.gpu_icd) if c['backend'] == 'gpu' else None
            server, stream = None, None
            status = 'ok'
            print(f'[{n}/{len(configs)}] Evaluating {cid} (both complete datasets)',flush=True)
            try:
                server, stream = launch_server(serve_cmd, args.server_url, cfg_dir / 'server.log', env=env)
                mid = identify_model_id(args.server_url, args.model_id)
                prof = server_profile(mid, profile_path)
                write_json(cfg_dir / 'profile.json', prof)
                # Deliberately excluded warm-up, not part of either test split.
                if args.warmup_requests:
                    write_json(cfg_dir / 'warmup.json', warm_up(args.server_url, mid,
                                      args.warmup_requests, c['decode_tokens'], args.sample_timeout))
                for ds in ('iwslt2017', 'wmt24pp'):
                    dataset_file = data_dir / manifest['datasets'][ds]['path']
                    for rep in range(1,args.eval_repetitions+1):
                        rep_dir = cfg_dir / ds / f'rep_{rep:02d}'
                        # Keep device telemetry separate for each run/dataset.
                        with DeviceMonitor(rep_dir, pid=server.pid, interval=args.monitor_interval,
                                           power_command=args.power_command):
                            result = evaluate(dataset_file, rep_dir, args.server_url, mid,
                                max_tokens=c['decode_tokens'], timeout=args.sample_timeout,
                                limit=args.eval_limit, model_path=model,
                                model_hash=model_hash, runtime_profile=prof,
                                allow_truncation=True, slo_latency_seconds=args.slo_latency_seconds)
                        monitor = json.loads((rep_dir / 'device_summary.json').read_text(encoding='utf-8'))
                        flat = flatten_row(c, ds, rep, result, monitor)
                        combined_rows.append(flat)
                        write_table(combined_rows, out / 'quality_per_configuration.csv')
                        run.log({f'config/{cid}/{ds}/chrFpp_rep_{rep}': result['chrfpp'],
                                 'evaluation/finished_evaluations':len(combined_rows)})
                        if args.upload_predictions:
                            artifact = wandb.Artifact(f'predictions-{cid}-{ds}-rep{rep}', type='translation-predictions')
                            artifact.add_file(result['prediction_file'])
                            run.log_artifact(artifact)
                write_json(cfg_dir / 'status.json', {'config_id':cid,'status':'ok'})
                evaluated[eval_key(c)] = (cid, [r for r in combined_rows if r['config_id'] == cid])
            except (OSError, ValueError, RuntimeError, TimeoutError, urllib.error.URLError) as exc:
                status = 'error'
                write_json(cfg_dir / 'status.json', {'config_id':cid,'status':'error','message':str(exc)})
                print(f'CONFIG ERROR {cid}: {exc}',flush=True)
                for ds in ('iwslt2017', 'wmt24pp'):
                    for rep in range(1,args.eval_repetitions+1):
                        if not any(x.get('config_id')==cid and x.get('dataset')==ds
                                   and x.get('repetition')==rep for x in combined_rows):
                            combined_rows.append({'config_id':cid, 'backend':c['backend'], 'dataset':ds,
                                'repetition':rep,'chrfpp':None,'complete':False,'status':'error'})
                write_table(combined_rows, out / 'quality_per_configuration.csv')
            finally:
                stop_server(server, stream)
        # Attach bench metrics to every final config/dataset row, rather than relying
        # on ambiguous W&B time-series values unrelated to specific configurations.
        baseline_row = by_id.get(f"cpu_p{args.base_prefill}_d{args.base_decode}_t{args.base_threads}", {})
        for row in combined_rows:
            b = by_id.get(row['config_id'],{})
            for key in ('prefill_tokens_per_s_median','decode_tokens_per_s_median',
                        'ttft_seconds_median','init_seconds_median',
                        'prefill_tokens_per_s_p10','prefill_tokens_per_s_p90',
                        'decode_tokens_per_s_p10','decode_tokens_per_s_p90',
                        'successful_runs','any_throttled'):
                row['synthetic_'+key] = b.get(key)
            for k in ('decode_tokens_per_s_median','prefill_tokens_per_s_median'):
                try:
                    base_speed = float(baseline_row[k]); current_speed=float(b[k])
                    row['speedup_'+k+'_vs_cpu_baseline'] = current_speed/base_speed if base_speed>0 else None
                except (KeyError, ValueError, TypeError):
                    row['speedup_'+k+'_vs_cpu_baseline'] = None
        write_table(combined_rows,out/'quality_per_configuration.csv')
        wandb_log_table(run, combined_rows, 'evaluation/per_configuration_scores')
        aggregate_rows = summarize_repetitions(combined_rows,args.eval_repetitions)
        write_table(aggregate_rows, out/'quality_by_config_dataset.csv')
        wandb_log_table(run, aggregate_rows, 'evaluation/config_dataset_quality_summary')
        run.summary['expected_config_dataset_repetitions'] = len(configs)*2*args.eval_repetitions
        run.summary['complete_config_dataset_repetitions'] = sum(row.get('complete') is True for row in combined_rows)
        run.summary['all_complete'] = (run.summary['expected_config_dataset_repetitions'] ==
                                       run.summary['complete_config_dataset_repetitions'])
        print('Wrote', out/'quality_per_configuration.csv', flush=True)


if __name__ == '__main__':
    main()
