"""Replay Tables 4, 8, 9. Compare output hashes only within the same package."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from .inputs import RESULTS, manifest


def load(study, path):
    arms = ("official", "official-mtp", "q3", "q3-mtp") if study == "q3" else "OMRUD"
    data = {a: {} for a in arms}
    samples = manifest("q3" if study == "q3" else "ted")
    blocks = {(r["direction"], r["id"]): i // 50 if study == "q3" else i % 5
              for i, r in enumerate(samples)}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            key = r["direction"], r["id"]
            arm = data[r["arm"]]
            if key not in blocks or key in arm or int(r["block"]) != blocks[key] or len(r["output_sha256"]) != 64:
                raise ValueError(f"Invalid pair or duplicate: {key}")
            arm[key] = r
    for name, arm in data.items():
        if arm.keys() != blocks.keys():
            raise ValueError(f"Incomplete arm {name}")
        base = data[name.split("-")[0] if study == "q3" else "O"]
        for key in blocks:
            if arm[key]["output_sha256"] != base[key]["output_sha256"]:
                raise ValueError(f"Visible output changed: {name} {key}")
    return data, blocks


def analyze(study, path):
    data, blocks = load(study, path)
    if study == "final":
        import numpy as np
        rng = np.random.default_rng(2026121416)
    for direction in ("zh-en", "en-zh"):
        keys = [k for k in blocks if k[0] == direction]
        print(direction, len(keys), "inputs, all within-model outputs matched")
        for name, arm in data.items():
            rows = [arm[k] for k in keys]
            latency = mean(float(r["request_s"]) for r in rows)
            print(f"  {name}: {latency:.3f} s", end="")
            rounds = sum(int(r.get("rounds", 0)) for r in rows)
            if rounds:
                for stage in ("draft_ns", "verify_ns"):
                    ms = sum(int(r[stage]) for r in rows) / rounds / 1e6
                    print(f"  {stage[:-3]} {ms:.2f} ms/round", end="")
            print()
        if study == "q3":
            continue

        # The frozen manifest orders English lengths long/medium/short (30/40/30).
        # Resample matched requests within each length stratum and execution block.
        strata = np.repeat([2, 1, 0], [30, 40, 30])
        block = np.array([blocks[k] for k in keys])
        ix = np.concatenate([rng.choice(np.where((block == j) & (strata == s))[0], (4000, n))
                             for j in range(5) for s, n in enumerate([6, 8, 6])], axis=1)

        def values(a, col):
            return np.array([float(data[a][k][col]) for k in keys])

        for a, b in ("OM", "MD", "OD", "RU", "UD", "RD", "MR"):
            x, y = (values(i, "request_s") for i in (a, b))
            boot = 100 * (1 - y[ix].mean(axis=1) / x[ix].mean(axis=1))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            dec = 1 - values(b, "decode_s").mean() / values(a, "decode_s").mean()
            rss = (values(b, "peak_rss_kib") - values(a, "peak_rss_kib")).mean() / 1024
            print(f"  {a}->{b} latency reduction {1-y.mean()/x.mean():.2%} "
                  f"[{lo:.2f}, {hi:.2f}]%, decode {dec:.2%}, peak RSS delta {rss:+.2f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["q3", "final"])
    parser.add_argument("file", type=Path, nargs="?")
    args = parser.parse_args()
    analyze(args.study, args.file or RESULTS / (args.study + ".csv"))
