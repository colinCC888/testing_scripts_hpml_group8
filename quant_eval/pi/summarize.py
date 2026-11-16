"""Join speed (sweep_summary.csv) and quality (quality_per_configuration.csv) for every model
run by quant_eval/pi/04_full_eval.sh into one table, add build stats from the quantization manifest,
and draw a speed-vs-quality Pareto plot per dataset (official file marked with a star).

    python3 quant_eval/pi/summarize.py                       # defaults to quant_eval/pi/results/full

Writes <results>/../pi_summary.csv and <results>/../pareto_<dataset>.png (if matplotlib).
"""

import argparse
import csv
import json
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def collect(results: Path, manifest: dict) -> list[dict]:
    rows = []
    for run in sorted(p for p in results.iterdir() if p.is_dir()):
        info_path = run / "model_info.json"
        info = json.loads(info_path.read_text()) if info_path.is_file() else {"name": run.name}
        bench = [r for r in read_csv(run / "benchmark" / "sweep_summary.csv") if r.get("status") == "ok"]
        b = bench[0] if bench else {}
        quality = read_csv(run / "quality_per_configuration.csv")
        for q in quality or [{}]:
            rows.append({
                "variant": info.get("name", run.name),
                "model_gb": round(info["model_bytes"] / 1e9, 3) if info.get("model_bytes") else None,
                "dataset": q.get("dataset"),
                "chrfpp": num(q.get("chrfpp")),
                "complete": q.get("complete"),
                "truncated_outputs": q.get("truncated_outputs"),
                "decode_tok_s": num(b.get("decode_tokens_per_s_median")),
                "prefill_tok_s": num(b.get("prefill_tokens_per_s_median")),
                "ttft_s": num(b.get("ttft_seconds_median")),
                "init_s": num(b.get("init_seconds_median")),
                "latency_p50_s": num(q.get("latency_p50_s")),
                "peak_server_rss_mb": num(q.get("peak_server_rss_mb")),
                "energy_joules": num(q.get("energy_joules")),
                "throttled": b.get("any_throttled"),
                "build_s": manifest.get(info.get("name"), {}).get("build_seconds"),
                "build_peak_rss_gb": manifest.get(info.get("name"), {}).get("peak_rss_gb"),
            })
    return rows


def pareto(points):
    """Indices of points not dominated on (higher speed, higher quality)."""
    keep = []
    for i, (s, q) in enumerate(points):
        if not any((s2 >= s and q2 >= q) and (s2 > s or q2 > q) for j, (s2, q2) in enumerate(points) if j != i):
            keep.append(i)
    return keep


def plot(rows, results: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    for ds in sorted({r["dataset"] for r in rows if r["dataset"]}):
        pts = [r for r in rows if r["dataset"] == ds and r["chrfpp"] is not None and r["decode_tok_s"] is not None]
        if not pts:
            continue
        xy = [(r["decode_tok_s"], r["chrfpp"]) for r in pts]
        front = set(pareto(xy))
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, r in enumerate(pts):
            is_base = r["variant"] == "official"
            ax.scatter(*xy[i], s=60, marker="*" if is_base else "o",
                       color="black" if is_base else ("tab:blue" if i in front else "tab:gray"), zorder=3)
            ax.annotate(r["variant"], xy[i], textcoords="offset points", xytext=(5, 4), fontsize=8)
        fx = sorted((xy[i] for i in front))
        ax.plot([p[0] for p in fx], [p[1] for p in fx], color="tab:blue", lw=1, ls="--", label="Pareto front")
        ax.set_xlabel("Decode speed (tokens/s, median)")
        ax.set_ylabel("chrF++")
        ax.set_title(f"Gemma 4 E2B on Raspberry Pi 5 — {ds}")
        ax.grid(alpha=0.3)
        ax.legend()
        out = results.parent / f"pareto_{ds}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--results", default=str(here / "results" / "full"))
    ap.add_argument("--manifest", default=str(here.parent.parent / "quantization" / "out" / "manifest.json"))
    args = ap.parse_args()
    results = Path(args.results)
    if not results.is_dir():
        print(f"no results folder {results}")
        return
    manifest = json.loads(Path(args.manifest).read_text()) if Path(args.manifest).is_file() else {}
    rows = collect(results, manifest)
    if not rows:
        print(f"no runs found under {results}")
        return
    out = results.parent / "pi_summary.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
    for r in sorted(rows, key=lambda r: (r["dataset"] or "", -(r["chrfpp"] or 0))):
        print(f'{r["variant"]:16s} {r["dataset"] or "-":10s} chrF++={r["chrfpp"]}  '
              f'decode={r["decode_tok_s"]} tok/s  size={r["model_gb"]} GB')
    plot(rows, results)
    print("Speed numbers come from litert lm benchmark (synthetic prompt); chrF++ from real sentences.")


if __name__ == "__main__":
    main()
