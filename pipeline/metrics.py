"""Pure scoring of saved predictions. Inference and profiler work happen elsewhere."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

def chrf_score(predictions, references):
    from sacrebleu.metrics import CHRF
    return CHRF(char_order=6, word_order=2, beta=2).corpus_score(predictions, [references]).score


def percentile(vals, fraction):
    values = sorted(vals)
    if not values:
        return None
    pos = (len(values)-1)*fraction
    lo = int(pos)
    return values[lo] + (values[min(lo+1,len(values)-1)]-values[lo])*(pos-lo)


def stats_distribution(rows, name):
    vals = [r[name] for r in rows if isinstance(r.get(name), (int,float))]
    if not vals:
        return {'n': 0, 'median': None, 'p10': None, 'p90': None, 'p95': None, 'p99': None, 'mean': None}
    return {'n': len(vals), 'median': round(statistics.median(vals), 5),
            'mean': round(statistics.mean(vals), 5),
            'p10': round(percentile(vals, .1), 5),
            'p90': round(percentile(vals, .9), 5),
            'p95': round(percentile(vals, .95), 5),
            'p99': round(percentile(vals, .99), 5)}


def aggregate(pairs, existing, slo_latency_seconds=None):
    """Returns only scores for a complete selected set, never silently drops failures."""
    successful = [existing[p['id']] for p in pairs if p['id'] in existing and existing[p['id']]['status'] == 'ok']
    complete = len(successful) == len(pairs)
    summary = {'requested_examples': len(pairs), 'succeeded': len(successful),
               'failed_or_missing': len(pairs) - len(successful), 'complete': complete,
               'chrfpp': None, 'chrfpp_partial': None,
               'latency_seconds_median': None, 'ttft_client_seconds_median': None, 'by_domain': {},
               'latency_seconds': None, 'ttft_client_seconds': None,
               'approximate_tpot_seconds': None, 'stream_chunk_interval_seconds': None,
               'true_token_level_itl_seconds': None, 'true_token_level_itl_available': False,
               'completion_tokens_total': None, 'completion_tokens_observed': 0,
               'completion_tokens_per_second': None, 'request_throughput_per_second': None,
               'truncated_outputs': 0, 'slo_latency_seconds': slo_latency_seconds,
               'goodput_requests_per_second': None, 'slo_pass_count': None, 'real_token_level_itl_note':
               'Not measured: streamed text chunks need not be one token each'}
    if not successful:
        return summary
    score = chrf_score([x['prediction'] for x in successful],
                       [x['reference'] for x in successful])
    summary['chrfpp' if complete else 'chrfpp_partial'] = round(score, 4)
    summary['latency_seconds'] = stats_distribution(successful, 'latency_seconds')
    summary['ttft_client_seconds'] = stats_distribution(successful, 'ttft_client_seconds')
    summary['approximate_tpot_seconds'] = stats_distribution(successful, 'approximate_tpot_seconds')
    summary['stream_chunk_interval_seconds'] = stats_distribution(successful, 'stream_chunk_interval_seconds_median')
    summary['latency_seconds_median'] = summary['latency_seconds']['median']
    summary['ttft_client_seconds_median'] = summary['ttft_client_seconds']['median']
    summary['truncated_outputs'] = sum(r.get('finish_reason') == 'length' for r in successful)
    with_token_counts = [r for r in successful if isinstance(r.get('completion_tokens'), int)]
    summary['completion_tokens_observed'] = len(with_token_counts)
    summary['completion_tokens_total'] = sum(x['completion_tokens'] for x in with_token_counts) if with_token_counts else None
    elapsed = sum(x['latency_seconds'] for x in successful)
    summary['request_throughput_per_second'] = round(len(successful)/elapsed,5) if elapsed else None
    if len(with_token_counts) == len(successful) and elapsed:
        summary['completion_tokens_per_second'] = round(summary['completion_tokens_total'] / elapsed, 5)
    if slo_latency_seconds is not None:
        # Goodput includes failed request time in the denominator; never overstate by
        # ignoring errors. Missing rows mean the measurement is incomplete.
        attempted = [existing[p['id']] for p in pairs if p['id'] in existing]
        all_attempted = len(attempted) == len(pairs)
        denominator = sum(x.get('latency_seconds') or 0 for x in attempted)
        good = sum(x['latency_seconds'] <= slo_latency_seconds for x in successful)
        if all_attempted and denominator > 0:
            summary['slo_pass_count'] = good
            summary['goodput_requests_per_second'] = round(good / denominator, 5)
    groups = defaultdict(list)
    for x in successful:
        groups[x.get('domain', 'unknown')].append(x)
    for domain, group in sorted(groups.items()):
        selected = sum(1 for p in pairs if p.get('domain', 'unknown') == domain)
        summary['by_domain'][domain] = {'n': len(group), 'selected': selected,
            'complete': len(group) == selected,
            'chrfpp': round(chrf_score([x['prediction'] for x in group],
                                      [x['reference'] for x in group]), 4) if len(group) == selected else None}
    return summary



def score_predictions(selected, path, slo_latency_seconds=None):
    """Read canonical attempts; reject duplicate/unexpected IDs before scoring."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    expected = {(p['dataset'], p['id']): p for pairs in selected.values() for p in pairs}
    observed = {}
    for row in rows:
        key = (row['dataset'], row['id'])
        if key not in expected or key in observed:
            raise ValueError(f'Duplicate or unexpected prediction ID: {key}')
        if row['reference'] != expected[key]['reference'] or row['source'] != expected[key]['source']:
            raise ValueError(f'Prediction input differs from selected dataset: {key}')
        observed[key] = row
    output = {}
    for ds, pairs in selected.items():
        existing = {p['id']: observed[(ds,p['id'])] for p in pairs if (ds,p['id']) in observed}
        result = aggregate(pairs, existing, slo_latency_seconds)
        result['attempted'] = len(existing)
        result['truncated_outputs'] = sum(r.get('finish_reason') == 'length' for r in existing.values())
        result['successful_request_ids'] = [r['request_id'] for r in existing.values() if r['status'] == 'ok']
        output[ds] = result
    return output
