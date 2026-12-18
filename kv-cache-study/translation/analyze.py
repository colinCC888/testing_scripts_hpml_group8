"""Compare the same 200 independent translation requests at both capacities."""
import csv
from pathlib import Path
from statistics import mean
import sys


def analyze(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    groups = {a: {(r['direction'], r['id']): r for r in rows if r['arm'] == a}
              for a in ['4096', '1024']}
    base, tuned = groups.values()
    if len(rows) != 400 or len(base) != 200 or base.keys() != tuned.keys():
        raise ValueError("Expected 200 distinct matched pairs")
    for k in base:
        if not base[k]['output_sha256'] or base[k]['output_sha256'] != tuned[k]['output_sha256']:
            raise ValueError(f"Translation changed for {k}")
    for direction in ['zh-en', 'en-zh', 'all']:
        ids = [k for k in base if direction == 'all' or k[0] == direction]
        def metrics(data):
            def avg(key):
                return mean(float(data[k][key]) for k in ids)
            return avg('request_s'), avg('ttft_s'), avg('visible_tokens') / avg('decode_s')
        a, b = metrics(base), metrics(tuned)
        print(direction, len(ids), "matched translations")
        for label, x, y in zip(['mean seconds', 'TTFT seconds', 'visible tok/s'], a, b):
            print(f"  {label}: {x:.3f} -> {y:.3f} ({100*(y/x-1):+.2f}%)")


if __name__ == '__main__':
    analyze(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('requests.csv'))
