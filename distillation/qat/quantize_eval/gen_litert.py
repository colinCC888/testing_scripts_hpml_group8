"""Greedy translations of qat/quantize_eval/dev.jsonl with a .litertlm on the CPU, one fresh conversation per
sentence, thinking off. Usage: gen_litert.py <model.litertlm> <out> [limit]"""
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent  # dev.jsonl and out/ live here
import litert_lm
path, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(HERE / "dev.jsonl")][: int(sys.argv[3]) if len(sys.argv) > 3 else None]
litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
t0 = time.perf_counter()
with litert_lm.Engine(path, backend=litert_lm.Backend.CPU(thread_count=os.cpu_count()), max_num_tokens=1024) as engine:
    load_s = time.perf_counter() - t0
    done = 0
    with open(out, "w") as f:
        t = time.perf_counter()
        for r in rows:
            with engine.create_conversation(
                thinking_config=litert_lm.ThinkingConfig(enable_thinking=False, thinking_token_budget=0),
                sampler_config=litert_lm.SamplerConfig(top_k=1, temperature=0.0, seed=0),
            ) as conversation:
                hyp = "".join(str(chunk) for chunk in conversation.send_message_async(r["prompt"])).strip()
            f.write(json.dumps({"hyp": hyp}, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
print(f"{os.path.basename(path)}: load {load_s:.0f}s, {done} sentences in {time.perf_counter() - t:.0f}s")
