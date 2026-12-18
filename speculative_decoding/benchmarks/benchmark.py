"""Run a fresh process per block/arm using the LiteRT-LM 0.18.1 Python API."""
import argparse
import csv
import ctypes
from dataclasses import asdict
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
from time import monotonic_ns

from .inputs import digest, load_samples
from pipeline.inference import make_prompt
from pipeline.metrics import chrf_score

ROUTES = {"R": 0, "U": 2, "D": 3}
Q3_ORDER = [
    ("official", "official-mtp", "q3-mtp", "q3"),
    ("official-mtp", "q3", "official", "q3-mtp"),
    ("q3", "q3-mtp", "official-mtp", "official"),
    ("q3-mtp", "official", "q3", "official-mtp"),
]


def plan(study, rows):
    blocks = {"kv": 10, "final": 5, "q3": 8}[study]
    for j in range(blocks):
        batch = rows[j::blocks]
        random.Random(20261202 + j).shuffle(batch)
        if study == "kv":
            arms = ("4096", "1024")[::1 if j % 2 == 0 else -1]
        elif study == "final":
            arms = "OMRUD"[j:] + "OMRUD"[:j]
        else:
            arms = Q3_ORDER[j % 4]
            batch = rows[j*50:(j+1)*50]
        for arm in arms:
            yield j, arm, batch


def generate(engine, row, seed):
    from litert_lm import interfaces
    sampler = interfaces.SamplerConfig(top_k=1, temperature=0, seed=seed)
    thinking = interfaces.ThinkingConfig(enable_thinking=False, thinking_token_budget=0)
    request = {"role": "user", "content": make_prompt(row)}
    chunks = []
    with engine.create_conversation(sampler_config=sampler, thinking_config=thinking) as conv:
        start = monotonic_ns()
        for chunk in conv.send_message_async(request, max_output_tokens=256):
            content = chunk.get("content") or []
            text = content if isinstance(content, str) else "".join(
                x.get("text", "") for x in content if isinstance(x, dict))
            if text:
                if not chunks:
                    first = monotonic_ns()
                chunks.append(text)
        end = monotonic_ns()
        stats = asdict(conv.get_benchmark_info())
    count = stats["last_decode_token_count"]
    if not chunks or not 0 < count < 256:
        raise RuntimeError(f"Missing output or cap reached for {row.get('id', 'warmup')}")
    pred = "".join(chunks)
    return dict(prediction=pred, request_s=(end-start)/1e9, ttft_s=(first-start)/1e9,
                decode_s=count/stats["last_decode_tokens_per_second"],
                visible_tokens=len(engine.tokenize(pred)), output_sha256=digest(pred),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def worker(args, block, arm, rows):
    import litert_lm
    from litert_lm import _ffi, interfaces
    if arm in ROUTES:
        _ffi._LIB = ctypes.CDLL(str(args.library.resolve()))
        _ffi._setup_lib_signatures(_ffi._LIB)
        select = _ffi._LIB.hpml_int2_route
        select.argtypes = [ctypes.c_int]
        select.restype = ctypes.c_int
        if select(ROUTES[arm]) or select(-1) != ROUTES[arm]:
            raise RuntimeError("Could not set dispatch before engine creation")
    model = args.q3 if arm.startswith("q3") else args.model
    cache = args.output / ("q3-cache" if arm.startswith("q3") else "official-cache")
    cache.mkdir(exist_ok=True)
    seed = 20261201 if args.study == "q3" else 20261202
    options = {} if args.study == "q3" else {"enable_ynnpack": False}
    with litert_lm.Engine(model_path=str(model), backend=interfaces.CPU(thread_count=4),
                          cache_dir=str(cache), max_num_tokens=int(arm) if args.study == "kv" else 1024,
                          enable_speculative_decoding=arm in ("M", "R", "U", "D") or arm.endswith("-mtp"),
                          enable_benchmark=True, **options) as engine:
        for direction, source in [("en-zh", "Hello."), ("zh-en", "你好。")]:
            generate(engine, dict(direction=direction, source=source), seed)
        with (args.output / f"{block}-{arm}.jsonl").open("x") as f:
            for row in rows:
                result = dict(row, block=block, arm=arm, **generate(engine, row, seed))
                print(json.dumps(result, ensure_ascii=False), file=f, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["kv", "q3", "final"])
    for name in ("model", "data", "output", "library", "q3"):
        p.add_argument("--" + name, type=Path, required=name in ("model", "data", "output"))
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        block, arm = args.worker
        return worker(args, int(block), arm, json.load(sys.stdin))
    if args.study == "final" and not args.library or args.study == "q3" and not args.q3:
        p.error("final needs --library and q3 needs --q3")
    rows = load_samples(args.study, args.data)
    args.output.mkdir(parents=True)
    results = []
    jobs = []
    if args.study == "final":
        warm = load_samples("warm", args.data)
        random.Random(20261202 + 88).shuffle(warm)
        jobs.extend((88, a, warm) for a in ("M", "D"))
    jobs.extend(plan(args.study, rows))
    for block, arm, batch in jobs:
        print(block, arm, flush=True)
        subprocess.run([sys.executable, "-m", __spec__.name, *sys.argv[1:], "--worker",
                        str(block), arm], input=json.dumps(batch), text=True, check=True)
        if block == 88:
            continue
        file = args.output / f"{block}-{arm}.jsonl"
        results.extend(json.loads(x) for x in file.read_text().splitlines())
    with (args.output / "requests.csv").open("x") as f:
        fields = [k for k in results[0] if k not in {"source", "reference", "prediction"}]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    for arm in sorted({r["arm"] for r in results}):
        for d in ("zh-en", "en-zh"):
            group = [r for r in results if r["arm"] == arm and r["direction"] == d]
            print(arm, d, "chrF++", chrf_score([r["prediction"].strip() for r in group],
                                               [r["reference"] for r in group]))


if __name__ == "__main__":
    main()
