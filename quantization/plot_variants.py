"""Tabulate and chart run_variants.sh results: one row per model x backend x dataset.

Usage: python quantization/plot_variants.py runs/overnight-gpu runs/overnight-cpu --out runs/report

Each run root holds <model>/manifest.json from one pipeline experiment. Writes
results.csv, requests.csv, telemetry.csv and PNG charts to --out. Models that
failed or never ran are listed in results.csv with their status and left out of
the charts' affected panels, never plotted as zero.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

# Reference palette (dataviz skill): categorical slots 1-2, chart chrome.
SERIES = {'gpu': '#2a78d6', 'cpu': '#eb6834'}
EMPHASIS, MUTED = '#eb6834', '#2a78d6'
INK, INK2, AXIS, GRID, SURFACE = '#0b0b0b', '#52514e', '#c3c2b7', '#e1e0d9', '#fcfcfb'
ORDER = ['official', 'dyn_w8', 'wo_fp16', 'g_mixed48', 'g_mixed48_hr', 'g_mixed48_b32',
         'wo_w4', 'dyn_w4_all', 'dyn_w2_b32']
DATASETS = {'iwslt2017': 'IWSLT2017 zh→en', 'wmt24pp': 'WMT24++ en→zh'}

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.labelsize': 9,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'legend.fontsize': 8, 'font.family': 'sans-serif', 'figure.dpi': 150, 'savefig.dpi': 300,
})


def load(roots):
    """Yield (model, backend, trial_dir, trial, summary-or-None) for every trial."""
    for root in roots:
        for manifest_path in sorted(Path(root).glob('*/manifest.json')):
            model = manifest_path.parent.name
            manifest = json.loads(manifest_path.read_text())
            for trial in manifest.get('trials', []):
                out = manifest_path.parent/'trials'/trial['trial_id']
                path = out/'summary.json'
                summary = json.loads(path.read_text()) if path.exists() else None
                yield model, trial['settings']['backend'], out, trial, summary


def size_gb(trial_dir):
    """Model file size, from the file itself or, for copied results, <root>/sizes.json."""
    model_dir = trial_dir.parent.parent
    path = Path(json.loads((model_dir/'manifest.json').read_text())['configuration']['model']['path'])
    if path.exists():
        return round(path.stat().st_size/1e9, 2)
    sizes = model_dir.parent/'sizes.json'
    size = json.loads(sizes.read_text()).get(model_dir.name) if sizes.exists() else None
    return round(size/1e9, 2) if size else None


def tabulate(roots):
    results, requests, telemetry = [], [], []
    for model, backend, out, trial, summary in load(roots):
        tel = (summary or {}).get('telemetry', {})
        preds = [json.loads(l) for l in (out/'predictions.jsonl').read_text().splitlines() if l.strip()] \
            if (out/'predictions.jsonl').exists() else []
        for p in preds:
            requests.append({'model': model, 'backend': backend, 'dataset': p['dataset'], 'id': p['id'],
                             'status': p['status'],
                             'latency_s': (p['end_monotonic_ns']-p['start_monotonic_ns'])/1e9
                             if p.get('end_monotonic_ns') else None,
                             'ttft_s': p.get('ttft_client_seconds'),
                             'output_chars': len(p.get('prediction') or ''),
                             'finish_reason': p.get('finish_reason')})
        if (out/'telemetry.csv').exists():
            rows = list(csv.DictReader((out/'telemetry.csv').open()))
            t0 = float(rows[0]['timestamp_unix']) if rows else 0
            for r in rows:
                telemetry.append({'model': model, 'backend': backend,
                                  't_s': round(float(r['timestamp_unix'])-t0, 2),
                                  **{k: r[k] for k in r if k not in ('timestamp_unix', 'monotonic_ns')}})
        datasets = (summary or {}).get('datasets') or {name: {} for name in DATASETS}
        ok = [p for p in preds if p['status'] == 'ok']
        for name, d in datasets.items():
            lat = d.get('latency_seconds') or {}
            n = len([p for p in preds if p['dataset'] == name])
            results.append({
                'model': model, 'backend': backend, 'dataset': name, 'trial_status': trial['status'],
                'errors': '; '.join(trial.get('errors', []))[:300],
                'requested': d.get('requested_examples'), 'succeeded': d.get('succeeded'),
                'chrfpp': d.get('chrfpp'), 'chrfpp_partial': d.get('chrfpp_partial'),
                'latency_mean_s': lat.get('mean'), 'latency_p50_s': lat.get('median'),
                'latency_p95_s': lat.get('p95'),
                'ttft_p50_s': (d.get('ttft_client_seconds') or {}).get('median'),
                'requests_per_s': d.get('request_throughput_per_second'),
                'truncated_outputs': d.get('truncated_outputs'),
                'model_size_gb': size_gb(out),
                'gpu_util_mean': tel.get('gpu_util_percent_mean'),
                'gpu_memory_used_mb_max': tel.get('gpu_memory_used_mb_max'),
                'gpu_memory_increase_mb_max': tel.get('gpu_memory_increase_mb_max'),
                'gpu_power_w_mean': tel.get('gpu_power_watts_mean'),
                'gpu_energy_j_trial': tel.get('gpu_energy_joules'),
                # Trial energy spans both datasets and startup; per request uses all requests.
                'gpu_energy_j_per_request': round(tel['gpu_energy_joules']/len(ok), 3)
                if tel.get('gpu_energy_joules') and ok else None,
                'server_rss_mb_max': tel.get('process_tree_rss_mb_max'),
                'system_cpu_percent_mean': tel.get('system_cpu_percent_mean'),
                'n_predictions': n,
            })
    return results, requests, telemetry


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def models_in(rows):
    seen = {r['model'] for r in rows}
    return [m for m in ORDER if m in seen] + sorted(seen - set(ORDER))


def value(rows, model, backend, dataset, key):
    for r in rows:
        if (r['model'], r['backend'], r['dataset']) == (model, backend, dataset) and r.get(key) is not None:
            return r[key]
    return None


def plain_log_ticks(ax):
    # 1-2-5 ticks: a narrow range (e.g. 1.3-3.7 s) still gets labels.
    lo, hi = ax.get_xlim()
    ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5) if hi/lo < 1000 else (1,)))
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def save(fig, path, note=None):
    if note:
        fig.text(0.01, 0.005, note, fontsize=7, color=INK2, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def chart_quality(rows, backends, out):
    models = models_in(rows)
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(10, 0.42*len(models)+1.6), sharey=True)
    height = 0.8/len(backends)
    for ax, (name, label) in zip(axes, DATASETS.items()):
        for i, backend in enumerate(backends):
            ys = [j + (i-(len(backends)-1)/2)*height for j in range(len(models))]
            vals = [value(rows, m, backend, name, 'chrfpp') for m in models]
            ax.barh([y for y, v in zip(ys, vals) if v is not None], [v for v in vals if v is not None],
                    height=height*0.85, color=SERIES[backend], label=backend.upper())
            for y, v in zip(ys, vals):
                if v is not None:
                    ax.text(v+0.4, y, f'{v:.1f}', va='center', fontsize=7, color=INK2)
        for j, m in enumerate(models):
            if all(value(rows, m, b, name, 'chrfpp') is None for b in backends):
                ax.text(0, j, ' failed / not run', va='center', fontsize=7, color=INK2, style='italic')
        ax.set_yticks(range(len(models)), models)
        # sharey: set the limits once for both panels (invert_yaxis per panel would cancel out).
        ax.set_ylim(len(models)-0.5, -0.5)
        ax.set_title(label)
        ax.set_xlabel('chrF++ (higher is better)')
        ax.grid(axis='y', visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', ncol=len(backends))
    fig.suptitle('Translation quality by model', x=0.01, ha='left', fontsize=13, fontweight='bold', color=INK)
    save(fig, out/'quality_chrf.png', 'Missing bar = trial failed or did not run (see results.csv).')


def chart_latency(rows, requests, backends, out):
    models = models_in(rows)
    fig, axes = plt.subplots(1, len(backends), figsize=(5*len(backends), 0.42*len(models)+1.6), squeeze=False)
    for ax, backend in zip(axes[0], backends):
        data = [[r['latency_s'] for r in requests if r['model'] == m and r['backend'] == backend
                 and r['status'] == 'ok' and r['latency_s'] is not None] for m in models]
        present = [i for i, d in enumerate(data) if d]
        box = ax.boxplot([data[i] for i in present], positions=present, vert=False, widths=0.5,
                         patch_artist=True, showfliers=False, medianprops={'color': INK, 'linewidth': 1.5},
                         whiskerprops={'color': INK2, 'linewidth': 0.8}, capprops={'color': INK2, 'linewidth': 0.8})
        for patch in box['boxes']:
            patch.set(facecolor=SERIES[backend], alpha=0.35, edgecolor=SERIES[backend], linewidth=1)
        for i in present:
            # Label just past the upper whisker (largest point within q3 + 1.5 IQR).
            q1, _, q3 = statistics.quantiles(data[i], n=4)
            whisker = max(v for v in data[i] if v <= q3 + 1.5*(q3-q1))
            ax.text(whisker*1.05, i,
                    f'p50 {statistics.median(data[i]):.2f}s', va='center', fontsize=7, color=INK2)
        # Broken variants run to the token cap (tens to hundreds of seconds); log keeps the rest readable.
        ax.set_xscale('log')
        plain_log_ticks(ax)
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models)-0.5, -0.5)
        ax.set_title(f'{backend.upper()} - per-request latency')
        ax.set_xlabel('seconds, log scale (box = p25-p75, whiskers = 1.5 IQR, outliers hidden)')
        ax.grid(axis='y', visible=False)
    fig.suptitle('Latency by model (separate scales per backend)', x=0.01, ha='left',
                 fontsize=13, fontweight='bold', color=INK)
    save(fig, out/'latency_distribution.png')


def chart_tradeoff(rows, backends, out):
    models = models_in(rows)
    fig, axes = plt.subplots(1, len(backends), figsize=(5.5*len(backends), 4.4), squeeze=False)
    for ax, backend in zip(axes[0], backends):
        points = []
        for m in models:
            chrf = [value(rows, m, backend, d, 'chrfpp') for d in DATASETS]
            lat = [value(rows, m, backend, d, 'latency_mean_s') for d in DATASETS]
            if None in chrf or None in lat:
                continue
            points.append((m, statistics.mean(lat), statistics.mean(chrf)))
        for m, x, y in points:
            ax.scatter(x, y, s=64, color=EMPHASIS if m == 'official' else MUTED,
                       edgecolor=SURFACE, linewidth=1.5, zorder=3)
        # Latency spans ~0.2 s to tens of seconds across variants; a log axis keeps the cluster readable.
        ax.set_xscale('log')
        ax.margins(0.12)
        plain_log_ticks(ax)
        # Variants cluster; dodge labels vertically, keep them clear of nearby points (log-x
        # offsets are multiplicative), and draw a leader line when a label moved.
        lo, hi = ax.get_ylim()
        gap, placed = (hi-lo)*0.05, []
        for m, x, y in sorted(points, key=lambda p: -p[2]):
            # Only labels of points at a similar latency compete for the same vertical space.
            near = [l for px, l in placed if 1/2.5 < px/x < 2.5]
            ly = min([y] + [l-gap for l in near if l-gap < y + gap])
            placed.append((x, ly))
            lx = max(px for _, px, py in points if 1/1.5 < px/x < 1.5 and abs(py-ly) < gap or px == x)*1.12
            official = m == 'official'
            ax.annotate(m, (x, y), xytext=(lx, ly), textcoords='data', va='center', fontsize=7,
                        color=INK if official else INK2, fontweight='bold' if official else 'normal',
                        arrowprops={'arrowstyle': '-', 'color': AXIS, 'linewidth': 0.8, 'shrinkB': 4}
                        if abs(ly-y) > gap/4 or lx > x*1.2 else None)
        ax.set_title(f'{backend.upper()}')
        ax.set_xlabel('mean latency per request, s, log scale (lower is better)')
        ax.set_ylabel('chrF++ mean of both datasets')
        ax.ticklabel_format(axis='y', useOffset=False)
    handles = [plt.Line2D([], [], marker='o', ls='', color=EMPHASIS, label='official (baseline)'),
               plt.Line2D([], [], marker='o', ls='', color=MUTED, label='quantized variant')]
    fig.legend(handles=handles, loc='upper right', ncol=2)
    fig.suptitle('Quality vs latency', x=0.01, ha='left', fontsize=13, fontweight='bold', color=INK)
    save(fig, out/'quality_vs_latency.png', 'Up and to the left is better.')


def chart_gpu(rows, out):
    models = [m for m in models_in(rows) if value(rows, m, 'gpu', 'iwslt2017', 'trial_status') is not None]
    panels = [('gpu_util_mean', 'GPU utilization, mean %', 1),
              ('gpu_memory_used_mb_max', 'GPU memory used, peak GB', 1/1000),
              ('gpu_power_w_mean', 'GPU board power, mean W', 1),
              ('gpu_energy_j_per_request', 'GPU energy per request, J', 1)]
    failed = {m: value(rows, m, 'gpu', 'iwslt2017', 'trial_status') != 'complete' for m in models}
    fig, axes = plt.subplots(2, 2, figsize=(10, 0.36*len(models)*2+2.4), sharey=True)
    for ax, (key, title, scale) in zip(axes.flat, panels):
        # A failed trial's telemetry is only the crashed startup; show it as failed, not as a value.
        vals = [None if failed[m] else value(rows, m, 'gpu', 'iwslt2017', key) for m in models]
        ys = [i for i, v in enumerate(vals) if v is not None]
        xs = [vals[i]*scale for i in ys]
        ax.barh(ys, xs, height=0.5, color=SERIES['gpu'])
        for y, x in zip(ys, xs):
            ax.text(x, y, f' {x:.1f}', va='center', fontsize=7, color=INK2)
        for i, m in enumerate(models):
            if failed[m]:
                ax.text(0, i, ' failed (did not load)', va='center', fontsize=7, color=INK2, style='italic')
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models)-0.5, -0.5)
        ax.set_title(title)
        ax.grid(axis='y', visible=False)
    fig.suptitle('GPU resources by model (NVIDIA L4, NVML)', x=0.01, ha='left',
                 fontsize=13, fontweight='bold', color=INK)
    save(fig, out/'gpu_resources.png', 'Device-wide NVML samples over the whole trial (startup, warm-up, both datasets).')


def chart_timeline(telemetry, backend, key, label, out, name):
    rows = [r for r in telemetry if r['backend'] == backend and r.get(key) not in (None, '')]
    models = models_in(rows)
    if not models:
        return
    cols = 3
    nrows = -(-len(models)//cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(11, 2.1*nrows+0.8), sharey=True, squeeze=False)
    for ax, m in zip(axes.flat, models):
        pts = [(float(r['t_s'])/60, float(r[key])) for r in rows if r['model'] == m]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[backend], linewidth=1.2)
        ax.set_title(m, fontsize=9)
        ax.set_xlabel('minutes since trial start', fontsize=7)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    fig.suptitle(f'{label} over time - {backend.upper()} trials', x=0.01, ha='left',
                 fontsize=13, fontweight='bold', color=INK)
    save(fig, out/name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/report'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results, requests, telemetry = tabulate(args.roots)
    write_csv(args.out/'results.csv', results)
    write_csv(args.out/'requests.csv', requests)
    write_csv(args.out/'telemetry.csv', telemetry)
    backends = [b for b in ('gpu', 'cpu') if any(r['backend'] == b for r in results)]
    chart_quality(results, backends, args.out)
    chart_latency(results, requests, backends, args.out)
    chart_tradeoff(results, backends, args.out)
    if 'gpu' in backends:
        chart_gpu(results, args.out)
        chart_timeline(telemetry, 'gpu', 'gpu_util_percent', 'GPU utilization %', args.out, 'gpu_util_timeline.png')
    if 'cpu' in backends:
        chart_timeline(telemetry, 'cpu', 'system_cpu_percent', 'System CPU %', args.out, 'cpu_util_timeline.png')
    for r in results:
        if r['trial_status'] != 'complete':
            print(f"not complete: {r['model']} {r['backend']} {r['dataset']}: {r['trial_status']} {r['errors'][:120]}")
    print(f'Wrote {len(results)} result rows, {len(requests)} requests to {args.out}')


if __name__ == '__main__':
    main()
