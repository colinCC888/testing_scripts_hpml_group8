"""Quick sanity eval for quantized variants (run on the Pi).

Reuses the team's evaluation code in ../sweep/ unchanged: same prompt, same prepared data,
same `litert lm serve` server settings (temperature 0, thinking off) and same chrF++.
It only runs a small fixed subset (the first --limit sentences of each dataset), so one
variant takes minutes instead of hours. Numbers are therefore directly comparable with:
  - the official model run through this script (the baseline, Δ column), and
  - earlier full evaluations from sweep/run_all.py (--prior).
The full evaluation still belongs in the eval folder; this is a smoke test.

Models are picked by their REGISTERED alias in litert-lm (as in sweep/run_all.py), so register
each quantized file first (see `litert lm --help`).

    python3 quantization/quick_eval.py --models gemma-4-E2B-it gemma4_e2b_g_mixed48 gemma4_e2b_dyn_w8
    python3 quantization/quick_eval.py --models ... --limit 100 --prior <earlier run_all CSV>

The first model is the baseline unless --baseline is given.
"""

import argparse
import csv
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWEEP = HERE.parent / "sweep"
sys.path.insert(0, str(SWEEP))

from evaluate_translations import evaluate, identify_model_id  # noqa: E402
from run_all import launch_server, make_server_config, stop_server, warm_up  # noqa: E402

DATASETS = ("iwslt2017", "wmt24pp")  # zh->en, en->zh (see sweep/prepare_datasets.py)


def read_prior(paths: list[str]) -> list[dict]:
    """chrF++ rows from earlier sweep/run_all.py outputs (either CSV it writes)."""
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                score = r.get("chrfpp_mean") or r.get("chrfpp")
                if score not in (None, ""):
                    rows.append({"source": Path(p).name, "config_id": r.get("config_id"),
                                 "dataset": r.get("dataset"), "chrfpp": float(score),
                                 "expected": r.get("expected")})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="registered litert-lm model aliases")
    ap.add_argument("--baseline", default=None, help="alias used for the delta column (default: first model)")
    ap.add_argument("--limit", type=int, default=50, help="first N sentences of each dataset")
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256, help="output limit per sentence")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--data-dir", default=str(SWEEP / "data" / "prepared"),
                    help="output of sweep/prepare_datasets.py (needs manifest.json)")
    ap.add_argument("--out", default=str(HERE / "quick_eval_results"))
    ap.add_argument("--server-url", default="http://127.0.0.1:9379")
    ap.add_argument("--server-command", default="litert lm serve --host 127.0.0.1 --port 9379")
    ap.add_argument("--prior", nargs="*", default=[],
                    help="earlier sweep/run_all.py CSVs to print next to the quick results")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        sys.exit(f"Missing {manifest_path}; run: cd sweep && python3 prepare_datasets.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    user_cfg = Path.home() / ".litert-lm" / "config.json"
    orig = json.loads(user_cfg.read_text(encoding="utf-8")) if user_cfg.exists() else {}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mid in args.models:
        mdir = out / mid
        mdir.mkdir(parents=True, exist_ok=True)
        cfg_path = mdir / "server_config.json"
        cfg_path.write_text(json.dumps(make_server_config(orig, args.backend, args.threads, mid), indent=2))
        print(f"=== {mid}", flush=True)
        server = stream = None
        try:
            server, stream = launch_server(shlex.split(args.server_command) + ["--config", str(cfg_path)],
                                           args.server_url, mdir / "server.log")
            served = identify_model_id(args.server_url, mid)
            warm_up(args.server_url, served, 1, 32, args.timeout)  # excluded from scores
            for ds in DATASETS:
                res = evaluate(data_dir / manifest["datasets"][ds]["path"], mdir / ds, args.server_url, served,
                               max_tokens=args.max_tokens, timeout=args.timeout, limit=args.limit,
                               allow_truncation=True)
                rows.append({
                    "model": mid, "dataset": ds, "n": res.get("succeeded"),
                    "complete": res.get("complete"),
                    "chrfpp": res.get("chrfpp") if res.get("chrfpp") is not None else res.get("chrfpp_partial"),
                    "latency_p50_s": res.get("latency_seconds_median"),
                    "ttft_p50_s": res.get("ttft_client_seconds_median"),
                    "tokens_per_s": res.get("completion_tokens_per_second"),
                    "truncated": res.get("truncated_outputs"),
                })
                print(f"    {ds}: chrF++={rows[-1]['chrfpp']}  latency p50={rows[-1]['latency_p50_s']}s",
                      flush=True)
        except Exception as e:  # keep going with the other models
            print(f"[FAILED] {mid}: {e}", flush=True)
            rows.append({"model": mid, "dataset": None, "chrfpp": None, "error": str(e)})
        finally:
            stop_server(server, stream)

    base = args.baseline or args.models[0]
    base_score = {r["dataset"]: r["chrfpp"] for r in rows if r["model"] == base and r.get("chrfpp") is not None}
    for r in rows:
        b = base_score.get(r.get("dataset"))
        r["delta_vs_baseline"] = round(r["chrfpp"] - b, 2) if r.get("chrfpp") is not None and b is not None else None

    fields = ["model", "dataset", "n", "complete", "chrfpp", "delta_vs_baseline",
              "latency_p50_s", "ttft_p50_s", "tokens_per_s", "truncated", "error"]
    summary = out / "summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\nQuick eval: first {args.limit} sentences per dataset, baseline = {base}")
    print(f"{'model':28s} {'dataset':10s} {'chrF++':>8s} {'Δ':>7s} {'lat p50':>8s} {'tok/s':>7s}")
    for r in rows:
        if r.get("dataset") is None:
            print(f"{r['model']:28s} FAILED: {r.get('error')}")
            continue
        fmt = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
        print(f"{r['model']:28s} {r['dataset']:10s} {fmt(r['chrfpp']):>8s} {fmt(r['delta_vs_baseline']):>7s} "
              f"{fmt(r['latency_p50_s']):>8s} {fmt(r['tokens_per_s']):>7s}")
    print("wrote", summary)

    if args.prior:
        print("\nEarlier full evaluations (sweep/run_all.py) — different sentence count, compare roughly:")
        for p in read_prior(args.prior):
            print(f"  {p['source']:32s} {str(p['config_id']):24s} {str(p['dataset']):10s} "
                  f"chrF++={p['chrfpp']:.2f}  n={p['expected'] or '?'}")


if __name__ == "__main__":
    main()
