##should sweep over all configurations of the litertllm

#!/usr/bin/env python3
"""LiteRT-LM parameter sweep on Raspberry Pi, CPU and GPU. Python standard library only.

Companion to the baseline script: same model, same `litert lm benchmark` command,
same metric parsing. It changes one setting at a time (prefill tokens, decode tokens,
CPU threads) around a baseline, on each backend, and collects one comparison table.

Examples:
  python3 sweep.py --dry-run                      # list configs + time estimate, run nothing
  python3 sweep.py                                # default sweep, CPU + GPU, 5 runs each
  python3 sweep.py --backend cpu --prefill-tokens 64,256,1024 --runs 10
  python3 sweep.py --resume                       # continue after an interruption
"""
import argparse, csv, datetime, hashlib, itertools, json, os, pathlib, platform, random, re, shutil, statistics, subprocess, sys, time

PATTERNS = {
    'prefill_tokens_per_s': r'Prefill speed:\s*([\d.]+)\s*tokens/s',
    'decode_tokens_per_s': r'Decode speed:\s*([\d.]+)\s*tokens/s',
    'init_seconds': r'Init time:\s*([\d.]+)\s*s',
    'ttft_seconds': r'Time to first token:\s*([\d.]+)\s*s',
}
STAT_KEYS = list(PATTERNS) + ['process_wall_seconds']
PARAMS = ('prefill_tokens', 'decode_tokens', 'cpu_thread_count')
LABELS = {'prefill_tokens': 'Prefill tokens', 'decode_tokens': 'Decode tokens', 'cpu_thread_count': 'CPU threads'}


# ---------- helpers (same behaviour as the baseline script) ----------

def command(args, timeout=30, env=None):
    try:
        p = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, env=env)
        return {'command': args, 'returncode': p.returncode, 'output': p.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'command': args, 'error': str(e)}

def read(path):
    try: return pathlib.Path(path).read_text().strip()
    except OSError: return None

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def parse(output):
    return {k: float(m.group(1)) if (m := re.search(p, output, re.I)) else None for k, p in PATTERNS.items()}

def write_json(path, obj): path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')

def percentile(values, p):
    v = sorted(values); idx = (len(v) - 1) * p; lo = int(idx); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (idx - lo)

def stats(vals):
    if not vals: return None
    return {'n': len(vals), 'mean': statistics.mean(vals), 'median': statistics.median(vals),
            'stdev': statistics.stdev(vals) if len(vals) > 1 else 0.0,
            'p10': percentile(vals, .1), 'p90': percentile(vals, .9),
            'p95': percentile(vals, .95), 'p99': percentile(vals, .99),
            'min': min(vals), 'max': max(vals)}

def int_list(s): return [int(x) for x in s.split(',') if x.strip()]

def inspect(model):
    p = pathlib.Path(model)
    cpuinfo = read('/proc/cpuinfo') or ''
    data = {
        'timestamp_utc': now(), 'hostname': platform.node(), 'os': platform.platform(),
        'kernel': platform.release(), 'architecture': platform.machine(), 'python': platform.python_version(),
        'cpu_model': next((l.split(':', 1)[1].strip() for l in cpuinfo.splitlines() if l.lower().startswith('model name')), None),
        'cpu_cores': os.cpu_count(), 'meminfo': read('/proc/meminfo'),
        'cpu_governors': {}, 'cpu_freq_khz': {}, 'thermal_millicelsius': {},
        'litert_version': command(['litert', 'lm', '--version']),
        'litert_description': command(['litert', 'lm', 'describe', str(model)]),
        'model_path': str(p.resolve()), 'model_exists': p.is_file(),
        'model_size_bytes': p.stat().st_size if p.is_file() else None,
        'model_sha256': sha256(p) if p.is_file() else None,
        'model_quantization': 'unverified',
        'tool_availability': {k: shutil.which(k) for k in ('perf', 'pidstat', 'vcgencmd', 'taskset', 'litert')},
    }
    for c in range(os.cpu_count() or 0):
        root = f'/sys/devices/system/cpu/cpu{c}/cpufreq'
        data['cpu_governors'][str(c)] = read(f'{root}/scaling_governor')
        data['cpu_freq_khz'][str(c)] = read(f'{root}/scaling_cur_freq')
    for path in pathlib.Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        data['thermal_millicelsius'][path.parent.name] = read(path)
    return data


# ---------- thermal ----------

def cpu_temp_c():
    v = read('/sys/class/thermal/thermal_zone0/temp')
    try: return int(v) / 1000
    except (TypeError, ValueError): return None

def throttled():
    """Returns (raw, currently_throttled). Low 4 bits of get_throttled = current under-voltage/cap/throttle/soft-limit."""
    if not shutil.which('vcgencmd'): return None, None
    out = command(['vcgencmd', 'get_throttled']).get('output', '')
    m = re.search(r'0x([0-9a-fA-F]+)', out)
    return (out, bool(int(m.group(1), 16) & 0xF)) if m else (out, None)

def cooldown(limit_c, timeout_s):
    """Wait until CPU temperature <= limit_c (or timeout). Returns (temp_c, seconds_waited)."""
    t = cpu_temp_c()
    if not limit_c or t is None: return t, 0.0
    start = time.monotonic()
    if t > limit_c: print(f'  cooling down: {t:.1f}C > {limit_c}C ...', flush=True)
    while t is not None and t > limit_c and time.monotonic() - start < timeout_s:
        time.sleep(5); t = cpu_temp_c()
    waited = time.monotonic() - start
    if t is not None and t > limit_c:
        print(f'  WARNING: still {t:.1f}C after {timeout_s}s, running anyway', flush=True)
    return t, round(waited, 1)


# ---------- configs ----------

def config_id(c): return f"{c['backend']}_p{c['prefill_tokens']}_d{c['decode_tokens']}_t{c['cpu_thread_count']}"

def build_configs(args):
    base = {'prefill_tokens': args.base_prefill, 'decode_tokens': args.base_decode, 'cpu_thread_count': args.base_threads}
    values = {'prefill_tokens': int_list(args.prefill_tokens), 'decode_tokens': int_list(args.decode_tokens),
              'cpu_thread_count': int_list(args.cpu_thread_count)}
    backends = [b.strip() for b in args.backend.split(',') if b.strip()]
    for b in backends:
        if b not in ('cpu', 'gpu'): raise SystemExit(f'Unknown backend: {b}')
    configs = []
    for b in backends:
        # thread count does not drive the GPU kernels, so it is only swept on CPU
        params = [p for p in PARAMS if not (b == 'gpu' and p == 'cpu_thread_count')]
        if args.mode == 'ofat':
            configs.append(dict(base, backend=b, swept='baseline'))
            for p in params:
                for v in values[p]:
                    if v != base[p]: configs.append(dict(base, backend=b, swept=p, **{p: v}))
        else:
            for combo in itertools.product(*(values[p] for p in params)):
                configs.append(dict(base, backend=b, swept='grid', **dict(zip(params, combo))))
    seen, out = set(), []
    for c in configs:
        c['id'] = config_id(c)
        if c['id'] not in seen: seen.add(c['id']); out.append(c)
    return out, base, backends

def gpu_env(icd):
    if not pathlib.Path(icd).is_file(): raise SystemExit(f'GPU ICD not found: {icd}')
    env = os.environ.copy()
    env.pop('VK_ICD_FILENAMES', None)
    env['VK_DRIVER_FILES'] = icd
    env['V3D_WEBGPU_OVERRIDE'] = '1'
    return env


# ---------- running ----------

RUN_FIELDS = ['iteration', 'timestamp_utc', *PATTERNS, 'process_wall_seconds', 'returncode',
              'cpu_temp_before_mC', 'cpu_temp_after_mC', 'cooldown_wait_s', 'throttled_before', 'throttled_after',
              'throttled_now']

def run_config(c, args, cdir, env):
    cdir.mkdir(parents=True, exist_ok=True)
    cmd = ['litert', 'lm', 'benchmark', args.model, f"--backend={c['backend']}",
           f"--cpu-thread-count={c['cpu_thread_count']}", '--speculative-decoding=false',
           f"--prefill-tokens={c['prefill_tokens']}", f"--decode-tokens={c['decode_tokens']}", '--runs=1']
    rows, status = [], 'ok'
    with (cdir / 'runs.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS); w.writeheader()
        for i in range(1, args.runs + 1):
            _, waited = cooldown(args.cooldown_temp, args.cooldown_timeout)
            thr_before, _ = throttled()
            before = read('/sys/class/thermal/thermal_zone0/temp')
            started = time.perf_counter()
            result = command(cmd, timeout=args.timeout, env=env)
            wall = time.perf_counter() - started
            after = read('/sys/class/thermal/thermal_zone0/temp')
            thr_after, thr_now = throttled()
            raw = result.get('output', result.get('error', ''))
            (cdir / f'run_{i:03d}.log').write_text(raw + '\n')
            row = {'iteration': i, 'timestamp_utc': now(), **parse(raw), 'process_wall_seconds': round(wall, 5),
                   'returncode': result.get('returncode'), 'cpu_temp_before_mC': before, 'cpu_temp_after_mC': after,
                   'cooldown_wait_s': waited, 'throttled_before': thr_before, 'throttled_after': thr_after,
                   'throttled_now': thr_now}
            w.writerow(row); f.flush(); rows.append(row)
            print(f"  run {i}/{args.runs}: decode={row['decode_tokens_per_s']} tok/s, "
                  f"prefill={row['prefill_tokens_per_s']} tok/s, wall={wall:.1f}s", flush=True)
            if (result.get('returncode') != 0 or any(row[k] is None for k in PATTERNS)
                or (row['decode_tokens_per_s'] is not None and row['decode_tokens_per_s'] <= 0)
                or (row['prefill_tokens_per_s'] is not None and row['prefill_tokens_per_s'] <= 0)):
                status = 'failed'
                print(f'  FAILED (see {cdir / f"run_{i:03d}.log"}); skipping rest of this config', flush=True)
                break
    ok = [r for r in rows if r['returncode'] == 0 and all(r[k] is not None for k in PATTERNS)
          and r['decode_tokens_per_s'] > 0 and r['prefill_tokens_per_s'] > 0]
    summary = {'config': c, 'command': cmd, 'status': status, 'requested_runs': args.runs,
               'completed_runs': len(rows), 'successful_runs': len(ok),
               'any_throttled': any(r['throttled_now'] for r in rows),
               'statistics': {k: stats([r[k] for r in ok]) for k in STAT_KEYS}}
    write_json(cdir / 'summary.json', summary)
    return summary


# ---------- reporting ----------

def med(s, k):
    st = s['statistics'].get(k) if s else None
    return st['median'] if st else None

def fmt(v, d=2): return '—' if v is None else f'{v:.{d}f}'

def write_aggregate(out, summaries, args, base, backends):
    cols = ['id', 'backend', 'swept', *PARAMS, 'status', 'successful_runs', 'any_throttled']
    for k in STAT_KEYS: cols += [f'{k}_median', f'{k}_p10', f'{k}_p90', f'{k}_p95', f'{k}_p99']
    with (out / 'sweep_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for s in summaries:
            c = s['config']
            row = {'id': c['id'], 'backend': c['backend'], 'swept': c['swept'], **{p: c[p] for p in PARAMS},
                   'status': s['status'], 'successful_runs': s['successful_runs'], 'any_throttled': s['any_throttled']}
            for k in STAT_KEYS:
                st = s['statistics'].get(k)
                for q in ('median', 'p10', 'p90', 'p95', 'p99'): row[f'{k}_{q}'] = round(st[q], 5) if st else None
            w.writerow(row)

    by_id = {s['config']['id']: s for s in summaries}
    head = '| {} | Backend | Prefill tok/s | Decode tok/s | TTFT s | Init s | n | Throttled |'
    sep = '|---:|---|---:|---:|---:|---:|---:|---|'
    def line(val, s):
        return (f"| {val} | {s['config']['backend'].upper()} | {fmt(med(s, 'prefill_tokens_per_s'))} | "
                f"{fmt(med(s, 'decode_tokens_per_s'))} | {fmt(med(s, 'ttft_seconds'), 3)} | "
                f"{fmt(med(s, 'init_seconds'), 3)} | {s['successful_runs']} | {'yes' if s['any_throttled'] else 'no'} |")

    L = ['# HPML LiteRT-LM sweep — CPU vs GPU', '', f'Model: `{args.model}`',
         f"Mode: {args.mode}; backends: {', '.join(b.upper() for b in backends)}; runs per config: {args.runs}; "
         'speculative decoding: off; batch size 1.',
         f"Baseline: {base['prefill_tokens']} prefill, {base['decode_tokens']} decode, {base['cpu_thread_count']} threads.",
         'Values are medians over successful runs. Full p10/p90 in `sweep_summary.csv`.', '']

    if args.mode == 'ofat':
        for p in PARAMS:
            L += [f'## {LABELS[p]}', '', head.format(LABELS[p]), sep]
            for b in backends:
                rows = [s for s in summaries if s['config']['backend'] == b and s['config']['swept'] in (p, 'baseline')]
                if p == 'cpu_thread_count' and b == 'gpu': continue
                for s in sorted(rows, key=lambda s: s['config'][p]): L.append(line(s['config'][p], s))
            L.append('')
        # direct CPU vs GPU at the baseline point
        bc, bg = by_id.get(config_id(dict(base, backend='cpu'))), by_id.get(config_id(dict(base, backend='gpu')))
        if bc and bg:
            L += ['## CPU vs GPU at baseline', '', '| Metric | CPU | GPU | GPU / CPU |', '|---|---:|---:|---:|']
            for k in PATTERNS:
                a, g = med(bc, k), med(bg, k)
                L.append(f'| {k} | {fmt(a, 3)} | {fmt(g, 3)} | {fmt(g / a if a and g else None, 2)}x |')
            L.append('')
    else:
        L += ['## Grid', '', head.format('Config'), sep]
        for s in sorted(summaries, key=lambda s: s['config']['id']): L.append(line(s['config']['id'], s))
        L.append('')

    failed = [s['config']['id'] for s in summaries if s['status'] != 'ok']
    if failed: L += ['## Failed configs', '', *[f'- `{x}` (see its run logs)' for x in failed], '']
    L += ['Notes: each run launches the native benchmark with its own warm-up; native metrics are distinct from '
          'subprocess wall time. "Throttled" means `vcgencmd get_throttled` reported active throttling after a run. '
          'Config order was ' + ('shuffled' if args.shuffle else 'sequential') + '. Model quantization must be verified separately.']
    (out / 'sweep_report.md').write_text('\n'.join(L) + '\n')


def estimate_run_seconds(args):
    if args.est_run_seconds: return args.est_run_seconds, 'command line'
    p = pathlib.Path(args.estimate_from)
    try:
        with p.open() as f:
            vals = [float(r['process_wall_seconds']) for r in csv.DictReader(f) if r.get('process_wall_seconds')]
        if vals: return statistics.median(vals), str(p)
    except (OSError, ValueError, KeyError): pass
    return 60.0, 'default guess'


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--model', default='/home/team8/.litert-lm/models/gemma-4-E2B-it.litertlm/model.litertlm')
    a.add_argument('--out', default='sweep_results')
    a.add_argument('--mode', choices=('ofat', 'grid'), default='ofat',
                   help='ofat = change one setting at a time around the baseline (default); grid = every combination')
    a.add_argument('--backend', default='cpu,gpu', help='comma list: cpu, gpu')
    a.add_argument('--prefill-tokens', default='32,64,128,256,512,1024')
    a.add_argument('--decode-tokens', default='32,64,128,256')
    a.add_argument('--cpu-thread-count', default='1,2,3,4', help='swept on CPU only')
    a.add_argument('--base-prefill', type=int, default=128)
    a.add_argument('--base-decode', type=int, default=64)
    a.add_argument('--base-threads', type=int, default=4)
    a.add_argument('--runs', type=int, default=5, help='benchmark invocations per config')
    a.add_argument('--timeout', type=int, default=1800, help='seconds per invocation')
    a.add_argument('--cooldown-temp', type=float, default=55.0, help='wait until CPU <= this (C) before each run; 0 disables')
    a.add_argument('--cooldown-timeout', type=int, default=300)
    a.add_argument('--shuffle', action='store_true', help='randomise config order so thermal drift does not track one setting')
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--resume', action='store_true', help='skip configs that already finished in --out')
    a.add_argument('--dry-run', action='store_true', help='print configs and time estimate, run nothing')
    a.add_argument('--skip-inspect', action='store_true', help='do not record environment / hash the model')
    a.add_argument('--gpu-icd', default='/usr/share/vulkan/icd.d/broadcom_icd.json')
    a.add_argument('--estimate-from', default='baseline_results/runs.csv', help='baseline runs.csv used for time estimate')
    a.add_argument('--est-run-seconds', type=float, help='override seconds-per-run estimate')
    args = a.parse_args()
    if args.runs < 1: raise SystemExit('--runs must be >= 1')

    configs, base, backends = build_configs(args)
    if args.shuffle: random.Random(args.seed).shuffle(configs)
    out = pathlib.Path(args.out)

    per_run, src = estimate_run_seconds(args)
    total = len(configs) * args.runs
    print(f'{len(configs)} configs x {args.runs} runs = {total} benchmark invocations', flush=True)
    print(f'Estimated time: ~{total * per_run / 3600:.1f} h ({per_run:.0f}s/run from {src}; '
          f'excludes cool-down; longer prefill/decode take longer)', flush=True)
    for i, c in enumerate(configs, 1):
        done = (out / 'configs' / c['id'] / 'summary.json').is_file()
        print(f"  {i:3d}. {c['id']:<28} swept={c['swept']}{'  [done]' if args.resume and done else ''}")
    if args.dry_run: return

    if not pathlib.Path(args.model).is_file(): raise SystemExit(f'Model not found: {args.model}')
    env_gpu = gpu_env(args.gpu_icd) if 'gpu' in backends else None
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_inspect and not (args.resume and (out / 'environment.json').is_file()):
        print('Inspecting environment and hashing model (may take a moment)...', flush=True)
        write_json(out / 'environment.json', inspect(args.model))
    write_json(out / 'sweep_plan.json', {'created_utc': now(), 'args': vars(args), 'baseline': base, 'configs': configs})

    summaries, t0 = [], time.monotonic()
    try:
        for i, c in enumerate(configs, 1):
            cdir = out / 'configs' / c['id']
            prev = cdir / 'summary.json'
            if args.resume and prev.is_file():
                s = json.loads(prev.read_text())
                if s.get('status') == 'ok' and s.get('completed_runs') == args.runs:
                    print(f'[{i}/{len(configs)}] {c["id"]}: already done, skipping', flush=True)
                    summaries.append(s); continue
            print(f'[{i}/{len(configs)}] {c["id"]} (swept={c["swept"]})', flush=True)
            summaries.append(run_config(c, args, cdir, env_gpu if c['backend'] == 'gpu' else None))
            write_aggregate(out, summaries, args, base, backends)
            elapsed = time.monotonic() - t0
            print(f'  elapsed {elapsed / 60:.1f} min', flush=True)
    except KeyboardInterrupt:
        print('\nInterrupted — writing partial results. Re-run with --resume to continue.', flush=True)
    write_aggregate(out, summaries, args, base, backends)
    print('Saved results in', out.resolve())
    print('  sweep_report.md   — tables by setting + CPU vs GPU')
    print('  sweep_summary.csv — one row per config, for plotting')


if __name__ == '__main__': main()
