#!/usr/bin/env python3
"""Native LiteRT-LM server evaluation; reads prepared JSONL and scores chrF++.

No PyTorch, Transformers or Python model loading. Python only orchestrates HTTP.
"""
import argparse
import hashlib
import json
import statistics
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path


def sha256_file(filename):
    h = hashlib.sha256()
    with open(filename, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def make_prompt(pair):
    src = 'Chinese' if pair['direction'] == 'zh-en' else 'English'
    dst = 'English' if pair['direction'] == 'zh-en' else 'Simplified Chinese'
    return (f'Translate the following {src} text into {dst}. '
            'Output only the translation, without explanation or quotation marks.\n\n'
            f'Text:\n{pair["source"]}')


def json_get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as res:
        return json.load(res)


def identify_model_id(base_url, requested=None):
    models = [x['id'] for x in json_get(base_url.rstrip('/') + '/v1/models')['data']]
    if requested:
        if requested not in models:
            raise RuntimeError(f'Model ID {requested!r} missing from /v1/models; available: {models}')
        return requested
    if len(models) != 1:
        raise RuntimeError(f'Multiple or no models registered: {models}; pass --model-id explicitly')
    return models[0]


def _get_delta(event):
    choices = event.get('choices', [])
    if not choices:
        return ''
    delta = choices[0].get('delta', {}) or {}
    data = delta.get('content', '')
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        return ''.join(x.get('text', '') for x in data if isinstance(x, dict))
    return ''


def chat_stream(base_url, model_id, prompt, max_tokens, timeout, include_details=False):
    """Return (translation, client TTFT, total seconds, finish_reason).

    TTFT is measured to the first nonempty streamed text chunk, not engine TTFT.
    """
    payload = {'model': model_id, 'messages': [{'role': 'user', 'content': prompt}],
               'max_tokens': max_tokens, 'temperature': 0, 'stream': True}
    req = urllib.request.Request(base_url.rstrip('/') + '/v1/chat/completions',
              data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
              headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream'}, method='POST')
    start = time.perf_counter()
    parts, first, finish_reason = [], None, None
    chunk_times, usage = [], None
    with urllib.request.urlopen(req, timeout=timeout) as res:
        ctype = res.headers.get('Content-Type', '')
        if 'text/event-stream' not in ctype:
            # If a server ignores stream, do not pass off nonstream data as TTFT.
            raise RuntimeError(f'Server does not support SSE streaming (Content-Type={ctype!r})')
        for raw_line in res:
            line = raw_line.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            if not data:
                continue
            event = json.loads(data)
            if isinstance(event.get('usage'), dict):
                usage = event['usage']
            if 'error' in event:
                raise RuntimeError(f'Server streaming error: {event["error"]}')
            if event.get('choices'):
                reason = event['choices'][0].get('finish_reason')
                if reason is not None:
                    finish_reason = reason
            chunk = _get_delta(event)
            if chunk:
                if first is None:
                    first = time.perf_counter() - start
                parts.append(chunk)
                chunk_times.append(time.perf_counter() - start)
    end = time.perf_counter() - start
    if not parts:
        raise RuntimeError('Server streamed no translation text')
    result = (''.join(parts).strip(), first, end, finish_reason)
    if not include_details:
        return result
    gaps = [b-a for a,b in zip(chunk_times,chunk_times[1:])]
    details = {'stream_text_chunks': len(chunk_times),
               'stream_chunk_interval_seconds_p95': percentile(gaps, .95) if gaps else None,
               'stream_chunk_interval_seconds_median': statistics.median(gaps) if gaps else None,
               'usage': usage,
               'stream_chunks_are_tokens': False}
    return (*result, details)


def load_pairs(filename, limit=0):
    with Path(filename).open(encoding='utf-8') as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    if limit > 0:
        pairs = pairs[:limit]
    if not pairs:
        raise ValueError(f'No examples in {filename}')
    for pair in pairs:
        if not pair.get('source') or not pair.get('reference') or not pair.get('id'):
            raise ValueError('Prepared dataset contains missing required fields')
    return pairs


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


def evaluate(filename, output, base_url, model_id, max_tokens=128, timeout=300,
             limit=0, wandb_run=None, log_every=25, fail_fast=False, model_path=None, runtime_profile=None,
             allow_truncation=False, slo_latency_seconds=None, model_hash=None):
    pairs = load_pairs(filename, limit)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / 'predictions.jsonl'
    # Hash and immutable parameters prevent accidentally resuming another experiment.
    settings = {'input_sha256': sha256_file(filename), 'selected_count': len(pairs),
                'selected_ids_digest': hashlib.sha256(json.dumps([p['id'] for p in pairs]).encode()).hexdigest(),
                'server_url': base_url, 'model_id': model_id, 'max_tokens': max_tokens,
                'prompt_version': 1, 'model_file_sha256': model_hash if model_hash else (sha256_file(model_path) if model_path else None),
                'declared_runtime_profile': runtime_profile,
                'allow_truncation': allow_truncation, 'slo_latency_seconds': slo_latency_seconds}
    meta_path = output / 'settings.json'
    if meta_path.exists() and json.loads(meta_path.read_text(encoding='utf-8')) != settings:
        raise RuntimeError(f'Conflicting experiment settings in {output}; choose a different output directory')
    meta_path.write_text(json.dumps(settings, indent=2)+'\n', encoding='utf-8')
    existing = {}
    if prediction_path.exists():
        with prediction_path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    existing[item['id']] = item
    with prediction_path.open('a', encoding='utf-8') as f:
        for i, pair in enumerate(pairs, 1):
            if pair['id'] in existing and existing[pair['id']]['status'] == 'ok':
                continue
            started_sample = time.perf_counter()
            try:
                response = chat_stream(base_url, model_id,
                    make_prompt(pair), max_tokens=max_tokens, timeout=timeout, include_details=True)
                pred, ttft, latency, finish_reason = response[:4]
                details = response[4] if len(response) >= 5 else {}
                if not pred:
                    raise RuntimeError('Empty translation')
                if finish_reason == 'length' and not allow_truncation:
                    raise RuntimeError('Translation truncated at max_tokens; rerun with a higher output-token limit')
                usage = details.get('usage') or {}
                completed = usage.get('completion_tokens')
                if not isinstance(completed, int) or completed < 0:
                    completed = None
                approx_tpot = ((latency-ttft)/(completed-1)
                               if completed is not None and completed > 1 and ttft is not None else None)
                record = {'id': pair['id'], 'source': pair['source'], 'reference': pair['reference'],
                          'prediction': pred, 'dataset': pair['dataset'], 'direction': pair['direction'],
                          'domain': pair.get('domain', 'unknown'), 'status': 'ok',
                          'source_characters': len(pair['source']),
                          'reference_characters': len(pair['reference']),
                          'ttft_client_seconds': round(ttft, 5), 'latency_seconds': round(latency, 5),
                          'finish_reason': finish_reason, 'completion_tokens': completed,
                          'prompt_tokens': usage.get('prompt_tokens'),
                          'real_token_level_itl_seconds': None,
                          'true_token_level_itl_available': False,
                          'approximate_tpot_seconds': round(approx_tpot,6) if approx_tpot is not None else None,
                          'stream_text_chunks': details.get('stream_text_chunks'),
                          'stream_chunk_interval_seconds_median': details.get('stream_chunk_interval_seconds_median'),
                          'stream_chunk_interval_seconds_p95': details.get('stream_chunk_interval_seconds_p95')}
            except (urllib.error.URLError, TimeoutError, ValueError, RuntimeError, OSError) as exc:
                record = {'id': pair['id'], 'source': pair['source'], 'reference': pair['reference'],
                          'prediction': '', 'dataset': pair['dataset'], 'direction': pair['direction'],
                          'domain': pair.get('domain', 'unknown'), 'status': 'error',
                          'latency_seconds': round(time.perf_counter() - started_sample, 5),
                          'error': str(exc)}
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            f.flush()
            existing[pair['id']] = record
            if i % log_every == 0 or record['status'] == 'error':
                print(f'{Path(filename).name}: {i}/{len(pairs)}; last={record["status"]}', flush=True)
                if wandb_run:
                    wandb_run.log({f'{pair["dataset"]}/processed': sum(existing[p['id']]['status'] == 'ok'
                        for p in pairs if p['id'] in existing)})
            if record['status'] != 'ok' and fail_fast:
                raise RuntimeError(f'Evaluation failed at {pair["id"]}: {record["error"]}')
    summary = aggregate(pairs, existing, slo_latency_seconds=slo_latency_seconds)
    summary.update({'file': str(filename), 'direction': pairs[0]['direction'],
                    'subset_limit': limit if limit > 0 else None,
                    'scope': 'subset' if limit else 'complete prepared evaluation file',
                    'prediction_file': str(prediction_path)})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    if wandb_run:
        prefix = pairs[0]['dataset']
        wandb_run.log({f'{prefix}/chrfpp': summary['chrfpp'],
                       f'{prefix}/chrfpp_partial': summary['chrfpp_partial'],
                       f'{prefix}/complete': int(summary['complete']),
                       f'{prefix}/n_success': summary['succeeded'],
                       f'{prefix}/n_expected': summary['requested_examples'],
                       f'{prefix}/latency_seconds_median': summary['latency_seconds_median'],
                       f'{prefix}/ttft_client_seconds_median': summary['ttft_client_seconds_median'],
                       f'{prefix}/latency_p95_seconds': summary['latency_seconds']['p95'] if summary['latency_seconds'] else None,
                       f'{prefix}/latency_p99_seconds': summary['latency_seconds']['p99'] if summary['latency_seconds'] else None,
                       f'{prefix}/ttft_p95_seconds': summary['ttft_client_seconds']['p95'] if summary['ttft_client_seconds'] else None,
                       f'{prefix}/truncated_outputs': summary['truncated_outputs'],
                       f'{prefix}/completion_tokens_per_second': summary['completion_tokens_per_second'],
                       f'{prefix}/goodput_requests_per_second': summary['goodput_requests_per_second']})
        for domain, stats in summary['by_domain'].items():
            if stats['chrfpp'] is not None:
                wandb_run.log({f'{prefix}/domain/{domain}/chrfpp': stats['chrfpp']})
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--file', required=True, help='Prepared JSONL file')
    a.add_argument('--out', required=True)
    a.add_argument('--server-url', default='http://127.0.0.1:9379')
    a.add_argument('--model-id', default=None)
    a.add_argument('--model-path', default=None, help='Hash native .litertlm model to safeguard resume')
    a.add_argument('--max-output-tokens', type=int, default=128)
    a.add_argument('--timeout', type=int, default=300)
    a.add_argument('--limit', type=int, default=0, help='0 = all prepared examples')
    a.add_argument('--fail-fast', action='store_true')
    args = a.parse_args()
    mid = identify_model_id(args.server_url, args.model_id)
    evaluate(args.file, args.out, args.server_url, mid,
             args.max_output_tokens, args.timeout, args.limit,
             fail_fast=args.fail_fast, model_path=args.model_path)


if __name__ == '__main__':
    main()
