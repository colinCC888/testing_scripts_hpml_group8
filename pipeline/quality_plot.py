"""Quality-vs-speed figures: chrF++ against estimated decode tokens/s and against median TTFT.

Both use the original comparison-report style: one labelled point per model alias.
Only complete trials count. chrF++ is the mean across repetitions, the speed
metric the median across repetitions. Each trial's speed metric is the
equal-weight mean of its per-dataset medians.
"""
import json
from statistics import mean, median
from textwrap import fill

BASELINE_COLOR = '#d96b39'
CANDIDATE_COLOR = '#2276b3'

# field in the trial scores -> how to draw it. The decode figure is unchanged from the original.
PLOTS = {
    'quality_vs_decode': {
        'field': 'estimated_decode_tokens_per_second',
        'title': 'Quality vs. decode speed',
        'xlabel': 'Estimated decode tokens/s (faster ←)',
        'label': '{:.2f} tok/s',
        'invert_x': True,
        'empty': 'No configurations with both estimated decode speed and chrF++',
        'footer': 'Upper left is better. Labels show chrF++ and estimated tokens/s.',
    },
    'quality_vs_ttft': {
        'field': 'ttft_ms_median',
        'title': 'Quality vs. time to first token',
        'xlabel': 'Median client TTFT, ms (faster ←)',
        'label': '{:.0f} ms TTFT',
        'invert_x': False,
        'empty': 'No configurations with both TTFT and chrF++',
        'footer': 'Upper left is better. Labels show chrF++ and median TTFT.',
    },
}


def alias_rows(root, manifest):
    config = manifest['configuration']
    recorded = {alias: [] for alias in config['models']}
    for trial in manifest['trials']:
        path = root / 'trials' / trial['trial_id'] / 'summary.json'
        scores = json.loads(path.read_text())['scores'] if path.is_file() else None
        if trial['status'] == 'complete' and scores:
            recorded[trial['alias']].append(scores)
    rows = []
    for alias, trials in recorded.items():
        row = {'alias': alias, 'datasets': ', '.join(config['data']['datasets'])}
        chrf = [s['chrfpp'] for s in trials if s['chrfpp'] is not None]
        row['chrfpp'] = mean(chrf) if chrf else None
        for spec in PLOTS.values():
            values = [s[spec['field']] for s in trials if s.get(spec['field']) is not None]
            row[spec['field']] = median(values) if values else None
        rows.append(row)
    return rows


def config_color(alias):
    return BASELINE_COLOR if alias == 'baseline' or alias.endswith('-baseline') else CANDIDATE_COLOR


def quality_scatter(rows, path, spec):
    from matplotlib.figure import Figure

    field = spec['field']
    figure = Figure(figsize=(10, 5.4), facecolor='#f8f9fa')
    figure.subplots_adjust(left=.10, right=.96, bottom=.19, top=.79)
    axis = figure.subplots()
    axis.set_facecolor(figure.get_facecolor())
    axis.set(xlabel=spec['xlabel'], ylabel='chrF++')
    axis.grid(color='#dce1e5', alpha=.8)
    axis.set_axisbelow(True)
    axis.spines[['top', 'right']].set_visible(False)
    axis.margins(x=.20, y=.22)
    figure.text(.10, .93, spec['title'], fontsize=20, weight='bold')
    figure.text(.10, .875, f"Equal-weight averages across datasets · {rows[0]['datasets']}",
                color='#4f5964', fontsize=11)

    points = [(row['alias'], row[field], row['chrfpp']) for row in rows
              if row[field] is not None and row['chrfpp'] is not None]
    if not points:
        axis.text(.5, .5, spec['empty'], transform=axis.transAxes, ha='center', wrap=True)
    speeds = [speed for _, speed, _ in points]
    midpoint = (min(speeds) + max(speeds)) / 2 if speeds else 0
    for index, (alias, speed, score) in enumerate(points):
        axis.scatter(speed, score, s=60, color=config_color(alias), zorder=3)
        vertical = 16 if index % 2 == 0 else -23
        # Label toward the middle of the plot: low values sit on the right when the
        # axis is reversed, and on the left otherwise.
        low = speed < midpoint
        horizontal = (-12 if low else 12) if spec['invert_x'] else (12 if low else -12)
        axis.annotate(f"{fill(alias, width=34)}\n{score:.2f} chrF++ · {spec['label'].format(speed)}",
                      (speed, score), xytext=(horizontal, vertical),
                      textcoords='offset points', va='center',
                      ha='right' if horizontal < 0 else 'left', color='#26313a', fontsize=9,
                      arrowprops={'arrowstyle': '-', 'color': '#9aa4ac', 'lw': .8})

    if spec['invert_x']:
        axis.invert_xaxis()
    figure.text(.10, .07, spec['footer'], color='#4f5964', fontsize=10)
    figure.savefig(path, dpi=150)


def write_quality_plots(root, manifest):
    """Write quality_vs_decode.png and quality_vs_ttft.png; return {name: path}."""
    rows = alias_rows(root, manifest)
    paths = {}
    for name, spec in PLOTS.items():
        paths[name] = root / f'{name}.png'
        quality_scatter(rows, paths[name], spec)
    return paths
