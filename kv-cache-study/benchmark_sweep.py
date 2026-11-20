#!/usr/bin/env python3
"""Reproducible, resumable LiteRT-LM KV-cache capacity experiment.

Historical fixed-token benchmark, not the translation profiler. The pipeline
sweeps max_num_tokens directly on prepared translation datasets; it never calls
this script. Retain this script only to reproduce the separate historical study.

Targets the LiteRT-LM 0.17.1 native CLI recorded in the team repo. No third-party
Python dependencies. Actual inference must run on a machine with the model/runtime.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time

METRICS = {
    "prefill_tokens_per_s": r"Prefill speed:\s*([0-9]+(?:\.[0-9]+)?)",
    "decode_tokens_per_s": r"Decode speed:\s*([0-9]+(?:\.[0-9]+)?)",
    "ttft_seconds": r"Time to first token:\s*([0-9]+(?:\.[0-9]+)?)",
    "init_seconds": r"Init time:\s*([0-9]+(?:\.[0-9]+)?)",
}
CONFIG_FIELDS = ("backend", "threads", "prefill_tokens", "decode_tokens", "max_num_tokens",
                 "batch_size", "ringbuffers_local_attention")
ALL_FIELDS = ("trial_id", "block", *CONFIG_FIELDS, "status", *METRICS.keys(),
              "temperature_before_c", "temperature_after_c", "throttle_before",
              "throttle_after", "elapsed_wall_s", "timestamp_utc", "returncode", "error",
              "log_path", "record_path")


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", required=True, help="Absolute/relative path to .litertlm model file")
    p.add_argument("--output", required=True, help="Dedicated results directory; use same path to resume")
    p.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--prefill", nargs="+", type=int, default=[128, 512], metavar="TOKENS",
                   help="Input workloads; defaults are two fixed workloads to test KV effects/interactions")
    p.add_argument("--decode", nargs="+", type=int, default=[64], metavar="TOKENS",
                   help="Hold decode tokens fixed while varying KV capacity; default matches team baseline")
    p.add_argument("--kv-cache", nargs="+", type=int, default=[512, 1024, 2048, 4096], metavar="TOKENS",
                   help="--max-num-tokens: allocated *capacity*, not measured bytes")
    p.add_argument("--threads", nargs="+", type=int, default=[4], metavar="N",
                   help="CPU only. GPU backend requires one placeholder value (1)")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1], metavar="N",
                   help="Native CLI supports ONLY a single sequence; >1 is rejected")
    p.add_argument("--ringbuffers", choices=("model-default", "true", "false"), default="model-default",
                   help="Leave at model default to match Brian's original CLI; explicit changes need a new experiment")
    p.add_argument("--cache", choices=("disk", "memory", "no"), default="disk",
                   help="Compiled artifact cache (NOT KV-cache). 'memory' is CPU-only")
    p.add_argument("--repeats", type=int, default=5, help="Independent native process runs per configuration")
    p.add_argument("--seed", type=int, default=20261025, help="Randomization seed")
    p.add_argument("--timeout", type=int, default=600, help="Maximum seconds per single native process")
    p.add_argument("--max-trials", type=int, default=0,
                   help="Run at most this many *pending* trials this invocation; zero=unlimited. Useful pilot")
    p.add_argument("--command", default="auto", help="CLI prefix: 'auto', 'litert lm benchmark', or 'litert-lm benchmark'")
    p.add_argument("--dry-run", action="store_true", help="Print plan and first commands without running or writing files")
    p.add_argument("--rerun-failed", action="store_true", help="Retry existing failed/timeout trials")
    p.add_argument("--skip-cli-check", action="store_true", help="Only for stub testing when CLI --help is unavailable")
    return p


def unique_positive(values, name):
    if not values or any(x <= 0 for x in values):
        raise ValueError(f"{name} values must be positive integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} values contain duplicates")
    return sorted(values)


def make_spec(a):
    prefill = unique_positive(a.prefill, "prefill")
    decode = unique_positive(a.decode, "decode")
    kv = unique_positive(a.kv_cache, "kv-cache")
    threads = unique_positive(a.threads, "threads")
    batch = unique_positive(a.batch_sizes, "batch-sizes")
    if batch != [1]:
        raise ValueError("LiteRT-LM 0.17.1 native benchmark CLI has no request-batch-size flag. "
                         "Only --batch-sizes 1 is valid. Don't label multiple subprocesses as batching.")
    if a.backend == "gpu" and threads != [1]:
        raise ValueError("For --backend gpu, set --threads 1 (placeholder; ignored by GPU). "
                         "CPU thread-count sweeps apply only to CPU backend.")
    if a.backend == "gpu" and a.cache == "memory":
        raise ValueError("CLI --cache=memory is supported only on CPU backend")
    if a.repeats <= 0 or a.timeout <= 0 or a.max_trials < 0:
        raise ValueError("--repeats and --timeout must be positive; --max-trials nonnegative")
    model = str(Path(a.model).expanduser().resolve())
    return {
        "model": model, "backend": a.backend,
        "prefill": prefill, "decode": decode, "kv_cache": kv,
        "threads": threads, "batch_sizes": batch,
        "ringbuffers": a.ringbuffers, "compiled_cache": a.cache,
        "speculative_decoding": False, "cli_measured_iterations": 1,
        "warmup_per_process": True, "repeats": a.repeats, "seed": a.seed,
    }


def make_plan(spec):
    configs = []
    rejected = []
    # A single trial exercises exactly ONE request/sequence; batch size is fixed at one.
    for t, p, d, k in itertools.product(spec["threads"], spec["prefill"],
                                      spec["decode"], spec["kv_cache"]):
        config = {"backend": spec["backend"], "threads": t,
                  "prefill_tokens": p, "decode_tokens": d, "max_num_tokens": k,
                  "batch_size": 1, "ringbuffers_local_attention": spec["ringbuffers"]}
        if p + d > k:
            rejected.append({**config, "reason": "prefill + decode exceeds KV capacity"})
        else:
            configs.append(config)
    if not configs:
        raise ValueError("No valid configurations: increase --kv-cache or reduce token counts")
    plan = []
    for block in range(1, spec["repeats"] + 1):
        randomized = configs.copy()
        random.Random(spec["seed"] + block).shuffle(randomized)
        for c in randomized:
            key = f"{c['backend']}{c['threads']}_p{c['prefill_tokens']}_d{c['decode_tokens']}_kv{c['max_num_tokens']}"
            plan.append({**c, "block": block, "trial_id": f"b{block:02d}_{key}"})
    return plan, rejected


def cli_prefix(arg):
    if arg != "auto":
        parts = shlex.split(arg)
        if not parts:
            raise ValueError("Invalid empty --command")
        return parts
    if shutil.which("litert"):
        return ["litert", "lm", "benchmark"]
    if shutil.which("litert-lm"):
        return ["litert-lm", "benchmark"]
    raise FileNotFoundError("Neither 'litert' nor 'litert-lm' is on PATH; activate the Pi's LiteRT-LM venv")


def command_for(prefix, spec, trial):
    cmd = [*prefix, spec["model"], f"--backend={trial['backend']}",
           f"--prefill-tokens={trial['prefill_tokens']}",
           f"--decode-tokens={trial['decode_tokens']}",
           f"--max-num-tokens={trial['max_num_tokens']}",
           f"--cache={spec['compiled_cache']}",
           "--speculative-decoding=false", "--runs=1"]
    if spec["ringbuffers"] != "model-default":
        cmd.append(f"--ringbuffers-local-attention={spec['ringbuffers']}")
    if trial["backend"] == "cpu":
        cmd.append(f"--cpu-thread-count={trial['threads']}")
    return cmd


def cli_check(prefix, backend, timeout):
    proc = subprocess.run([*prefix, "--help"], capture_output=True, text=True, timeout=min(timeout, 30))
    if proc.returncode:
        raise RuntimeError(f"LiteRT CLI help failed: {proc.stderr.strip()}")
    help_text = proc.stdout + proc.stderr
    required = ["--prefill-tokens", "--decode-tokens", "--max-num-tokens", "--backend",
                "--cache", "--speculative-decoding", "--runs"]
    if backend == "cpu": required.append("--cpu-thread-count")
    missing = [v for v in required if v not in help_text]
    if missing:
        raise RuntimeError(f"CLI version doesn't expose required options: {missing}")
    if re.search(r"--batch(?:-size)?\b", help_text):
        print("INFO: This newer CLI exposes a batch option; this script still enforces batch=1. "
              "Review API semantics before extending.", file=sys.stderr)
    return help_text


def read_temp():
    try:
        temp = Path("/sys/class/thermal/thermal_zone0/temp")
        if temp.exists(): return round(int(temp.read_text().strip()) / 1000, 2)
    except (OSError, ValueError): pass
    return None


def read_throttle():
    if not shutil.which("vcgencmd"): return None
    try:
        r = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired): return None


def parse_native(text, trial):
    vals = {}
    for key, pattern in METRICS.items():
        hits = re.findall(pattern, text, flags=re.IGNORECASE)
        if len(hits) != 1:
            raise ValueError(f"Expected exactly one '{key}' result, found {len(hits)}")
        vals[key] = float(hits[0])
        if not (0 < vals[key] < float("inf")):
            raise ValueError(f"Invalid {key}: {vals[key]}")
    for label, expected in [("Number of tokens in prefill", trial["prefill_tokens"]),
                            ("Number of tokens in decode", trial["decode_tokens"]),
                            ("Max number of tokens", trial["max_num_tokens"])]:
        if not re.search(re.escape(label) + r"\s*:\s*" + str(expected) + r"\b", text, flags=re.I):
            raise ValueError(f"Output failed validation: expected '{label}: {expected}'")
    if not re.search(r"\bBackend\s*:\s*" + re.escape(trial["backend"]) + r"\b", text, re.I):
        raise ValueError("Backend output does not match requested backend")
    return vals


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def prepare_output(folder, spec, plan, rejected, prefix):
    manifest_path = folder / "plan.json"
    incoming = {"schema_version": 1, "spec": spec, "plan": plan,
                "skipped_invalid": rejected, "command_prefix": prefix}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing != incoming:
            raise ValueError(f"{manifest_path} exists with different settings. "
                             "Use the ORIGINAL arguments, or choose a NEW --output directory.")
    else:
        # Never merge into a nonempty directory from an unrelated experiment.
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"Output directory {folder} is not empty and has no plan.json")
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest_path, incoming)
        atomic_json(folder / "environment.json", {"created_utc": utcnow(),
            "platform": platform.platform(), "python": sys.version,
            "model_exists": Path(spec["model"]).is_file(),
            "model_file_size": Path(spec["model"]).stat().st_size if Path(spec["model"]).is_file() else None,
            "command_prefix": prefix, "note": "Warmup and compiled-artifact cache can affect measurements; see README."})


def run_trial(folder, prefix, spec, trial, timeout):
    tid = trial["trial_id"]
    trial_dir = folder / "trials" / tid
    trial_dir.mkdir(parents=True, exist_ok=True)
    record_path = trial_dir / "record.json"
    log_path = trial_dir / "native.log"
    cmd = command_for(prefix, spec, trial)
    before = read_temp()
    th_before = read_throttle()
    started = time.perf_counter()
    output = ""
    ret = None
    error = ""
    status = "error"
    measures = {k: None for k in METRICS}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        ret = p.returncode
        output = f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}\n"
        if p.returncode:
            error = f"CLI exited with code {p.returncode}"
        else:
            measures = parse_native(p.stdout + "\n" + p.stderr, trial)
            status = "ok"
    except subprocess.TimeoutExpired as ex:
        status = "timeout"
        error = f"CLI exceeded {timeout} s; subprocess terminated"
        def to_text(v):
            return v.decode(errors="replace") if isinstance(v, bytes) else (v or "")
        output = "STDOUT (partial):\n" + to_text(ex.stdout) + "\nSTDERR (partial):\n" + to_text(ex.stderr)
    except (OSError, ValueError) as ex:
        error = f"{type(ex).__name__}: {ex}"
        output = output or error
    log_path.write_text("COMMAND: " + shlex.join(cmd) + "\n" + output, encoding="utf-8")
    record = {**trial, "status": status, **measures,
              "temperature_before_c": before, "temperature_after_c": read_temp(),
              "throttle_before": th_before, "throttle_after": read_throttle(),
              "elapsed_wall_s": round(time.perf_counter() - started, 4),
              "timestamp_utc": utcnow(), "returncode": ret, "error": error,
              "command": cmd, "log_path": str(log_path.relative_to(folder)),
              "record_path": str(record_path.relative_to(folder))}
    atomic_json(record_path, record)
    return record


def quantile(values, p):
    xs = sorted(values)
    if not xs: return None
    pos = (len(xs)-1) * p
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def make_summaries(folder, plan):
    records = []
    for t in plan:
        path = folder / "trials" / t["trial_id"] / "record.json"
        if path.exists():
            rec = json.loads(path.read_text())
            if any(rec.get(k) != t[k] for k in ("trial_id", *CONFIG_FIELDS, "block")):
                raise ValueError(f"Trial record does not match plan: {path}")
            records.append(rec)
    with (folder / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALL_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    groups = {}
    for t in plan:
        key = tuple(t[k] for k in CONFIG_FIELDS)
        groups.setdefault(key, {"expected_repeats": 0, "records": []})["expected_repeats"] += 1
    for rec in records:
        groups[tuple(rec[k] for k in CONFIG_FIELDS)]["records"].append(rec)
    columns = [*CONFIG_FIELDS, "expected_repeats", "n_ok", "n_failed", "n_pending"]
    for metric in METRICS: columns += [metric + suffix for suffix in ("_median", "_mean", "_p10", "_p90", "_sd")]
    summaries = []
    for key, group in sorted(groups.items()):
        rs = group["records"]
        good = [r for r in rs if r["status"] == "ok"]
        row = {**dict(zip(CONFIG_FIELDS, key)), "expected_repeats": group["expected_repeats"],
               "n_ok": len(good), "n_failed": len(rs) - len(good),
               "n_pending": group["expected_repeats"] - len(rs)}
        for metric in METRICS:
            vals = [r[metric] for r in good]
            row.update({metric + "_median": statistics.median(vals) if vals else None,
                        metric + "_mean": statistics.mean(vals) if vals else None,
                        metric + "_p10": quantile(vals, .10),
                        metric + "_p90": quantile(vals, .90),
                        metric + "_sd": statistics.stdev(vals) if len(vals) > 1 else None})
        summaries.append(row)
    with (folder / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(summaries)
    state = {"updated_utc": utcnow(), "total_trials": len(plan), "completed_trials": len(records),
             "successful_trials": sum(r["status"] == "ok" for r in records),
             "failed_trials": sum(r["status"] != "ok" for r in records),
             "pending_trials": len(plan) - len(records)}
    atomic_json(folder / "status.json", state)
    return state


def main(argv=None):
    a = args_parser().parse_args(argv)
    try:
        spec = make_spec(a)
        plan, rejected = make_plan(spec)
        folder = Path(a.output).expanduser().resolve()
        print(f"Valid configurations: {len(plan)//a.repeats}; skipped invalid: {len(rejected)}; "
              f"repeats: {a.repeats}; total trials: {len(plan)}")
        if a.dry_run:
            try: prefix = cli_prefix(a.command)
            except FileNotFoundError: prefix = ["litert", "lm", "benchmark"]
            for t in plan[:min(8, len(plan))]:
                print(t["trial_id"] + ": " + shlex.join(command_for(prefix, spec, t)))
            print("Dry run only: no model loaded, no files written.")
            return 0
        if not Path(spec["model"]).is_file():
            raise FileNotFoundError(f"Model file not found: {spec['model']}")
        prefix = cli_prefix(a.command)
        if not a.skip_cli_check:
            cli_check(prefix, spec["backend"], a.timeout)
        prepare_output(folder, spec, plan, rejected, prefix)
        pending = 0
        for i, t in enumerate(plan, 1):
            record_path = folder / "trials" / t["trial_id"] / "record.json"
            if record_path.exists():
                rec = json.loads(record_path.read_text())
                if rec.get("status") == "ok" or not a.rerun_failed: continue
            if a.max_trials and pending >= a.max_trials: break
            print(f"[{i}/{len(plan)}] {t['trial_id']} ...", flush=True)
            result = run_trial(folder, prefix, spec, t, a.timeout)
            pending += 1
            if result["status"] == "ok":
                print(f"  TTFT {result['ttft_seconds']:.4f}s | "
                      f"prefill {result['prefill_tokens_per_s']:.2f} tok/s | "
                      f"decode {result['decode_tokens_per_s']:.2f} tok/s", flush=True)
            else:
                print("  " + result["status"].upper() + ": " + result["error"], flush=True)
            make_summaries(folder, plan)  # checkpoint after EVERY trial
        state = make_summaries(folder, plan)
        print("Saved results to", folder)
        print("Status:", state)
        return 0 if state["failed_trials"] == 0 else 2
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
        print("ERROR:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
