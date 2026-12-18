"""Greedy bf16 translations of qat/quantize_eval/dev.jsonl on the GPU. Usage: gen_vllm.py <model> <revision|-> <out>"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent  # dev.jsonl and out/ live here
from vllm import LLM, SamplingParams
model, revision, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(HERE / "dev.jsonl")]
llm = LLM(model=model, revision=None if revision == "-" else revision, language_model_only=True, max_model_len=2048)
t = time.perf_counter()
results = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows],
                   SamplingParams(temperature=0, max_tokens=512), chat_template_kwargs={"enable_thinking": False})
print(f"{model}: {time.perf_counter() - t:.0f}s")
with open(out, "w") as f:
    for r in results:
        f.write(json.dumps({"hyp": r.outputs[0].text.strip()}, ensure_ascii=False) + "\n")
