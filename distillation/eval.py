"""Score a model with chrF++ on IWSLT 2017 and WMT24++ and log quality and speed to W&B."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import wandb
from huggingface_hub import HfApi
from sacrebleu.metrics import CHRF
from vllm import LLM, SamplingParams

from data import (
    REVISIONS,
    ROLES,
    add_wandb_arguments,
    configure_wandb,
    load_iwslt,
    load_wmt24pp,
    translation_prompt,
    write_run_info,
)


SEED = 3407
SAMPLE_TABLE_ROWS = 100
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub ID or local merged checkpoint directory.")
    parser.add_argument("--name", required=True, help="W&B run name and folder under artifacts/eval/.")
    parser.add_argument("--role", choices=ROLES, required=True, help="The model's place in the comparison.")
    parser.add_argument("--group", default="comparison", help="W&B group that compare.py reads.")
    parser.add_argument("--limit", type=int, help="Score only the first N segments of each set.")
    parser.add_argument("--latency-samples", type=int, default=32)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    configure_wandb(args)
    if args.latency_samples < 2:
        parser.error("--latency-samples must be at least 2.")

    iwslt, wmt24pp = load_iwslt("test"), load_wmt24pp()
    eval_sets = {
        "iwslt2017_en-zh": (iwslt, "en", "zh"),
        "iwslt2017_zh-en": (iwslt, "zh", "en"),
        "wmt24pp_en-zh_CN": (wmt24pp, "en", "zh"),
    }
    # Hub models use their pinned commit; local checkpoints have no revision.
    revision = REVISIONS.get(args.model)
    model_size_gb = checkpoint_size_gb(args.model, revision)
    llm = LLM(
        model=args.model,
        revision=revision,
        tokenizer_revision=revision,
        language_model_only=True,
        max_model_len=2048,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=SEED,
    )
    params = SamplingParams(temperature=0, max_tokens=512)
    run = wandb.init(
        name=args.name,
        group=args.group,
        job_type="eval",
        tags=[args.role],
        config={
            "role": args.role,
            "model": args.model,
            "revision": revision,
            "limit": args.limit,
            "gpu": torch.cuda.get_device_name(),
            "tensor_parallel_size": args.tensor_parallel_size,
        },
    )
    output_dir = Path("artifacts") / "eval" / args.name
    output_dir.mkdir(parents=True, exist_ok=True)

    chrf = CHRF(word_order=2)
    metrics = {"model_size_gb": model_size_gb}
    generate(llm, params, [conversation(wmt24pp[0], "en", "zh")])  # Warm up before timing.
    for set_name, (pairs, source_code, target_code) in eval_sets.items():
        pairs = pairs[: args.limit]
        start = time.perf_counter()
        results = generate(llm, params, [conversation(pair, source_code, target_code) for pair in pairs])
        elapsed = time.perf_counter() - start

        hypotheses = [result.outputs[0].text.strip() for result in results]
        references = [pair[target_code] for pair in pairs]
        output_tokens = sum(len(result.outputs[0].token_ids) for result in results)
        metrics |= {
            f"chrf++/{set_name}": chrf.corpus_score(hypotheses, [references]).score,
            f"throughput_segments_per_s/{set_name}": len(pairs) / elapsed,
            f"throughput_output_tokens_per_s/{set_name}": output_tokens / elapsed,
            f"truncated/{set_name}": sum(result.outputs[0].finish_reason != "stop" for result in results),
        }

        rows = [
            {"source": pair[source_code], "reference": reference, "hypothesis": hypothesis}
            for pair, reference, hypothesis in zip(pairs, references, hypotheses, strict=True)
        ]
        with (output_dir / f"{set_name}.jsonl").open("w", encoding="utf-8") as output:
            output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        table = wandb.Table(columns=["source", "reference", "hypothesis"])
        for row in rows[:SAMPLE_TABLE_ROWS]:
            table.add_data(row["source"], row["reference"], row["hypothesis"])
        wandb.log({f"samples/{set_name}": table})

    latency_prompts = [conversation(pair, "en", "zh") for pair in wmt24pp[: args.latency_samples]]
    metrics |= measure_latency(llm, params, latency_prompts)
    wandb.log(metrics)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    write_run_info(output_dir / "eval_run.json", run, role=args.role, model=args.model)
    print(json.dumps(metrics, indent=2))
    run.finish()


def conversation(pair, source_code, target_code):
    return [{"role": "user", "content": translation_prompt(pair[source_code], source_code, target_code)}]


def generate(llm, params, conversations):
    return llm.chat(conversations, params, chat_template_kwargs=CHAT_TEMPLATE_KWARGS, use_tqdm=False)


def measure_latency(llm, params, conversations):
    """Time single requests, as an on-device translator would see them."""
    latencies, per_token = [], []
    for prompt in conversations:
        start = time.perf_counter()
        [result] = generate(llm, params, [prompt])
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)
        per_token.append(elapsed / max(len(result.outputs[0].token_ids), 1))
    return {
        "latency/mean_s": statistics.mean(latencies),
        "latency/p50_s": statistics.median(latencies),
        "latency/p90_s": statistics.quantiles(latencies, n=10)[8],
        "latency/ms_per_output_token": 1000 * statistics.mean(per_token),
    }


def checkpoint_size_gb(model, revision):
    path = Path(model)
    if path.is_dir():
        sizes = [file.stat().st_size for file in path.glob("*.safetensors")]
    else:
        info = HfApi().model_info(model, revision=revision, files_metadata=True)
        sizes = [file.size for file in info.siblings if file.rfilename.endswith(".safetensors")]
    return sum(sizes) / 1e9


if __name__ == "__main__":
    main()
