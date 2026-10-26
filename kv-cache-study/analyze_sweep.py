#!/usr/bin/env python3
"""Interpret LiteRT-LM KV-cache capacity benchmarks, holding the workload fixed.

Read-only to the trial data: writes analysis.md and optional plots/ PNGs.
No performance numbers are fabricated. matplotlib is optional.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

METRICS = {
    "ttft_seconds": ("TTFT", "seconds", "lower"),
    "prefill_tokens_per_s": ("Prefill throughput", "tokens/s", "higher"),
    "decode_tokens_per_s": ("Decode throughput", "tokens/s", "higher"),
}
HOLD_FIELDS = ("backend", "threads", "prefill_tokens", "decode_tokens",
               "batch_size", "ringbuffers_local_attention")


def load(folder):
    manifest = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    with (folder / "summary.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("threads", "prefill_tokens", "decode_tokens", "max_num_tokens",
                  "batch_size", "expected_repeats", "n_ok", "n_failed", "n_pending"):
            r[k] = int(r[k])
        for m in METRICS:
            for suffix in ("_median", "_mean", "_p10", "_p90", "_sd"):
                k = m + suffix
                r[k] = float(r[k]) if r[k] else None
    return manifest, status, rows


def pct(value, reference):
    return None if value is None or reference in (None, 0) else 100 * (value / reference - 1)


def fnum(x, decimals=3):
    return "n/a" if x is None else f"{x:.{decimals}f}"


def fpct(x):
    return "n/a" if x is None else f"{x:+.1f}%"


def groups_by_workload(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in HOLD_FIELDS)
        groups.setdefault(key, []).append(r)
    return {key: sorted(group, key=lambda r: r["max_num_tokens"])
            for key, group in sorted(groups.items())}


def charts(folder, groups):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ["Matplotlib not installed; the CSV and Markdown comparison tables are still complete."]

    out = folder / "plots"
    out.mkdir(exist_ok=True)
    generated = []
    for metric, (label, unit, _) in METRICS.items():
        fig, ax = plt.subplots(figsize=(8.5, 5))
        n = 0
        for key, group in groups.items():
            points = [r for r in group if r["n_ok"] >= 2 and r[metric + "_median"] is not None]
            if len(points) < 2:
                continue
            setting = dict(zip(HOLD_FIELDS, key))
            caption = (f"prefill={setting['prefill_tokens']}, decode={setting['decode_tokens']}, "
                       f"threads={setting['threads']}, backend={setting['backend']}")
            ax.plot([r["max_num_tokens"] for r in points],
                    [r[metric + "_median"] for r in points], "o-", label=caption)
            n += 1
        if not n:
            plt.close(fig)
            continue
        ax.set_xlabel("Maximum KV-cache capacity (tokens; --max-num-tokens)")
        ax.set_ylabel(f"{label} ({unit})")
        ax.set_title(f"KV-cache capacity vs. {label}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        filename = "kv_vs_" + metric + ".png"
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)
        generated.append(f"![{label} across KV capacities](plots/{filename})")
    return generated or ["Not enough repeated successful capacity settings for charts."]


def generate(folder):
    manifest, status, rows = load(folder)
    groups = groups_by_workload(rows)
    spec = manifest["spec"]
    lines = [
        "# Week 5: Gemma 4 KV-cache capacity investigation", "",
        "## Research question", "",
        "Does increasing LiteRT-LM `--max-num-tokens` affect TTFT or token throughput "
        "when prefill length, decode length, CPU threads, backend, batch size and local-attention "
        "ring-buffer behavior are held fixed?", "",
        "## Experimental coverage", "",
        f"- Model: `{spec['model']}`",
        f"- Valid configurations: **{len(rows)}**; skipped impossible configurations: **{len(manifest['skipped_invalid'])}**",
        f"- Trials: **{status['successful_trials']}** succeeded / **{status['failed_trials']}** failed / "
        f"**{status['pending_trials']}** pending (planned **{status['total_trials']}**).",
        f"- Independent subprocess trials per configuration: **{spec['repeats']}** planned, "
        "randomized across repeat blocks.",
        f"- Fixed decode token counts: **{', '.join(map(str, spec['decode']))}**; "
        f"prefill token counts: **{', '.join(map(str, spec['prefill']))}**.",
        f"- Local-attention ringbuffers: **{spec['ringbuffers']}**. "
        "`model-default` means no override was passed to the CLI.", "",
    ]
    if status["failed_trials"] or status["pending_trials"]:
        lines += ["**INCOMPLETE:** Treat all observed differences as preliminary until failed and "
                  "pending runs are resolved.", ""]

    lines += [
        "## Controlled comparisons", "",
        "Every row below holds all settings other than the maximum KV capacity constant. "
        "The 4096-token capacity (when present) is the within-experiment reference, not a reused sample from Brian.", "",
    ]
    evidence = []
    for key, group in groups.items():
        fixed = dict(zip(HOLD_FIELDS, key))
        header = (f"### Prefill {fixed['prefill_tokens']} / decode {fixed['decode_tokens']} "
                  f"/ {fixed['threads']} threads / {fixed['backend']}")
        lines += [header, "", f"Local-attention ringbuffers: `{fixed['ringbuffers_local_attention']}`; "
                  f"batch size: {fixed['batch_size']}.", ""]
        baseline = next((r for r in group if r["max_num_tokens"] == 4096 and r["n_ok"] >= 2), None)
        if baseline is None:
            lines += ["No repeated 4096-token reference is available yet; differences vs reference are n/a.", ""]
        lines += [
            "| KV capacity | Successful / planned | TTFT median (s) | TTFT vs 4096 | "
            "Prefill med. (tok/s) | Decode med. (tok/s) | Decode vs 4096 | Decode p10–p90 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in group:
            base_ttft = baseline["ttft_seconds_median"] if baseline else None
            base_decode = baseline["decode_tokens_per_s_median"] if baseline else None
            tt = row["ttft_seconds_median"]
            de = row["decode_tokens_per_s_median"]
            change = pct(de, base_decode)
            ci = (f"{fnum(row['decode_tokens_per_s_p10'],2)}–{fnum(row['decode_tokens_per_s_p90'],2)}"
                  if row["n_ok"] >= 2 else "n/a")
            lines.append(f"| {row['max_num_tokens']} | {row['n_ok']}/{row['expected_repeats']} | "
                         f"{fnum(tt)} | {fpct(pct(tt, base_ttft))} | "
                         f"{fnum(row['prefill_tokens_per_s_median'],2)} | {fnum(de,2)} | "
                         f"{fpct(change)} | {ci} |")
            if baseline and row is not baseline and row["n_ok"] >= 3:
                evidence.append({"fixed": fixed, "capacity": row["max_num_tokens"],
                                 "delta_pct": change, "reference": base_decode,
                                 "value": de})
        lines += [""]

    lines += ["## Interpretation and next steps", ""]
    if evidence:
        strongest = max((e for e in evidence if e["delta_pct"] is not None),
                        key=lambda e: abs(e["delta_pct"]), default=None)
        if strongest:
            f = strongest["fixed"]
            lines.append(f"- **Largest observed KV capacity contrast** (relative to 4096 capacity): "
                         f"prefill={f['prefill_tokens']}, decode={f['decode_tokens']}, "
                         f"capacity={strongest['capacity']}; decode throughput "
                         f"{strongest['value']:.2f} vs {strongest['reference']:.2f} tok/s "
                         f"({fpct(strongest['delta_pct'])}). This is descriptive, not a confirmed gain.")
    else:
        lines += ["- No sufficiently repeated 4096-referenced comparisons are available yet."]
    lines += [
        "- **If a smaller capacity consistently improves decode tok/s at fixed workload:** "
        "verify with a fresh, interleaved two-capacity run (10–20 repeats), inspect thermal data "
        "and compare CPU perf counters / RSS for the two settings before attributing the difference to memory traffic.",
        "- **If TTFT improves but decode tok/s does not:** inspect initialization, prefill throughput "
        "and benchmark time scope. Do not assume faster attention during decode.",
        "- **If the effect differs between 128 and 512 prefill tokens:** you have a KV-capacity × "
        "workload-size interaction, not just a general prefill-size result. Investigate what changes in attention "
        "or cache allocation with the larger context.",
        "- **If there is no repeatable effect:** KV-cache capacity is not a useful optimization lever "
        "on this runtime/workload. Prioritize profiling the already identified CPU decode bottlenecks instead.",
        "- **Limit of this experiment:** `max_num_tokens` is configured capacity, not bytes read from DRAM; "
        "token speeds alone cannot prove memory-bound or compute-bound behavior. "
        "`--cache=disk` controls compiled artifacts and is unrelated to KV-cache size.",
        "- **Application validation:** after choosing a candidate capacity, test actual English–Chinese "
        "translation requests and check that the largest input+output sequences fit; separately validate FLORES-200 "
        "or IWSLT quality. Synthetic benchmarking does not test translation accuracy.",
        "", "## Plots", "",
    ]
    lines += charts(folder, groups)
    lines += [""]
    file = folder / "analysis.md"
    file.write_text("\n".join(lines), encoding="utf-8")
    return file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Experiment folder containing plan.json and summary.csv")
    args = parser.parse_args()
    try:
        report = generate(Path(args.results).expanduser().resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
