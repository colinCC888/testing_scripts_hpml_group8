"""Compare original and reranked drafters on the identical Q3 requests."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keyed = {(r['direction'], r['id']): r for r in rows}
    assert len(keyed) == len(rows)
    return keyed


def output_key(row):
    return row["generated_ids"] if "generated_ids" in row else row["output_ids_sha256"]


def rounds(row):
    return [item for item in row['rounds'] if not item.get('terminal')]


def measures(rows):
    blocks = [block for row in rows for block in rounds(row)]
    accepted = Counter(block['accepted'] for block in blocks)
    rejected = [block['decisions'][-1] for block in blocks if block['accepted'] < 3]
    return {'nonterminal_rounds': len(blocks),
            'verify_calls_including_terminal': sum(len(row['rounds']) for row in rows),
            'mean_accepted_per_round': mean(block['accepted'] for block in blocks),
            'zero_accept_round_fraction': accepted[0] / len(blocks),
            'rejected_candidate_absent': sum(x['candidate_rank'] is None for x in rejected),
            'rejected_candidate_misranked': sum(x['candidate_rank'] is not None for x in rejected),
            'stop_reasons': dict(Counter(row['stop'] for row in rows))}


def bootstrap(pairs):
    rng = random.Random(2)
    stats = [(len(a['rounds']), len(b['rounds'])) for a, b in pairs]
    values = []
    for _ in range(3000):
        draws = rng.choices(stats, k=len(stats))
        base = sum(a for a, _ in draws)
        new = sum(b for _, b in draws)
        values.append(1 - new / base)
    values.sort()
    return [values[75], values[2924]]


def compare(baseline, adapted):
    assert baseline.keys() == adapted.keys()
    results = {}
    for direction in ('zh-en', 'en-zh'):
        pairs = [(row, adapted[key]) for key, row in baseline.items() if key[0] == direction]
        assert all(a['status'] == b['status'] == 'ok' for a, b in pairs)
        original = measures([a for a, _ in pairs])
        distilled = measures([b for _, b in pairs])
        mismatches = [a['id'] for a, b in pairs if output_key(a) != output_key(b)]
        results[direction] = {
            'pairs': len(pairs),
            'exact_greedy_id_matches': len(pairs) - len(mismatches),
            'mismatched_ids': mismatches,
            'original': original,
            'distilled': distilled,
            'verify_call_reduction_fraction': 1 - (distilled['verify_calls_including_terminal']
                                                   / original['verify_calls_including_terminal']),
            'request_bootstrap_verify_reduction_95pct': bootstrap(pairs),
        }
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('adapted', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    report = compare(read(args.baseline), read(args.adapted))
    content = json.dumps(report, indent=2) + '\n'
    args.report.write_text(content)
    print(content, end='')
