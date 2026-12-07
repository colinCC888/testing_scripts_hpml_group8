"""Scoring of saved predictions: chrF++ quality and TTFT/latency percentiles."""
import json
import statistics
from pathlib import Path


def chrf_score(predictions, references):
    from sacrebleu.metrics import CHRF
    return CHRF(char_order=6, word_order=2, beta=2).corpus_score(predictions, [references]).score


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def distribution(rows, field):
    values = [row[field] for row in rows if isinstance(row.get(field), (int, float))]
    if not values:
        return {'n': 0, 'mean': None, 'p50': None, 'p90': None, 'p95': None, 'p99': None}
    return {'n': len(values), 'mean': round(statistics.mean(values), 5),
            **{f'p{int(q * 100)}': round(percentile(values, q), 5) for q in (.5, .9, .95, .99)}}


def summarize(rows):
    """Timing/throughput summary of a list of prediction rows (one dataset or all)."""
    ok = [row for row in rows if row['status'] == 'ok']
    elapsed = sum(row['latency_seconds'] for row in ok)
    tokens = [row['completion_tokens'] for row in ok if isinstance(row.get('completion_tokens'), int)]
    # Estimated decode speed per request: 1 / TPOT, where TPOT = (latency - TTFT) / (tokens - 1).
    decode = [round(1 / row['approximate_tpot_seconds'], 3) for row in ok
              if isinstance(row.get('approximate_tpot_seconds'), (int, float)) and row['approximate_tpot_seconds'] > 0]
    return {
        'attempted': len(rows), 'succeeded': len(ok), 'failed': len(rows) - len(ok),
        'truncated': sum(row.get('finish_reason') == 'length' for row in rows),
        'ttft_seconds': distribution(ok, 'ttft_client_seconds'),
        'latency_seconds': distribution(ok, 'latency_seconds'),
        'tpot_seconds': distribution(ok, 'approximate_tpot_seconds'),
        'estimated_decode_tokens_per_second_median': statistics.median(decode) if decode else None,
        'completion_tokens_per_second': (round(sum(tokens) / elapsed, 5)
                                         if elapsed and len(tokens) == len(ok) else None),
        'request_throughput_per_second': round(len(ok) / elapsed, 5) if elapsed else None,
    }


def read_predictions(selected, path):
    """Read saved attempts; reject duplicate IDs or inputs that differ from the dataset."""
    expected = {(p['dataset'], p['id']): p for pairs in selected.values() for p in pairs}
    observed = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row['dataset'], row['id'])
        if key not in expected or key in observed:
            raise ValueError(f'Duplicate or unexpected prediction ID: {key}')
        if row['reference'] != expected[key]['reference'] or row['source'] != expected[key]['source']:
            raise ValueError(f'Prediction input differs from selected dataset: {key}')
        observed[key] = row
    return list(observed.values())


def score_predictions(selected, rows):
    """Per-dataset chrF++ and timing, plus one trial-level chrF++ and overall timing.

    The trial-level `chrfpp` is the unweighted mean of the per-dataset scores, so
    each translation direction counts equally. It is None unless every selected
    translation succeeded (a partial set would not be comparable).
    """
    datasets = {}
    for name, pairs in selected.items():
        group = [row for row in rows if row['dataset'] == name]
        ok = [row for row in group if row['status'] == 'ok']
        complete = len(ok) == len(pairs)
        datasets[name] = {
            'selected': len(pairs), 'complete': complete,
            'chrfpp': round(chrf_score([r['prediction'] for r in ok], [r['reference'] for r in ok]), 4)
                      if ok and complete else None,
            **summarize(group),
        }
    complete = all(d['complete'] for d in datasets.values())
    decode = [d['estimated_decode_tokens_per_second_median'] for d in datasets.values()]
    ttft = [d['ttft_seconds']['p50'] for d in datasets.values()]
    return {
        'complete': complete,
        'chrfpp': round(statistics.mean(d['chrfpp'] for d in datasets.values()), 4) if complete else None,
        # Equal-weight mean of the per-dataset medians, as in the original comparison report.
        'estimated_decode_tokens_per_second': (statistics.mean(decode)
                                               if all(v is not None for v in decode) else None),
        'ttft_ms_median': (round(statistics.mean(ttft) * 1000, 2)
                           if all(v is not None for v in ttft) else None),
        'datasets': datasets,
        'overall': summarize(rows),
    }
