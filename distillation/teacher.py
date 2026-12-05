"""Generate IWSLT 2017 and News-Commentary translation targets with vLLM's batched chat API."""

import argparse
import json
import random
import time
from pathlib import Path

import wandb
from vllm import LLM, SamplingParams

from data import (
    REVISIONS,
    add_wandb_arguments,
    configure_wandb,
    hardware_info,
    load_iwslt,
    load_news_commentary,
    load_wmt24pp,
    translation_prompt,
    validation_samples,
    write_run_info,
)


SAMPLE_COUNTS = {"smoke": 20, "full": 5_000, "full-20k": 20_000}
DATASET_CONFIG = "en-zh"
DIRECTIONS = (("zh", "en"), ("en", "zh"))
TEACHER = "google/gemma-4-12B-it"
SEED = 3407


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=SAMPLE_COUNTS, default="smoke")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    configure_wandb(args)
    start = time.perf_counter()
    sample_count = SAMPLE_COUNTS[args.profile]

    # Drop any training sentence that also appears in an evaluation set.
    eval_texts = {
        text
        for pair in load_iwslt("test") + load_iwslt("validation") + load_wmt24pp()
        for text in (pair["en"], pair["zh"])
    }
    rng = random.Random(SEED)
    corpora = []
    for corpus in (load_iwslt("train"), load_news_commentary()):
        pairs = [
            pair for pair in corpus
            if all(len(text) <= 512 and text not in eval_texts for text in pair.values())
        ]
        rng.shuffle(pairs)
        corpora.append(pairs)
    # Interleave the shuffled corpora row by row, so every profile's rows are a prefix of a
    # larger profile's rows. The first 5,000 rows of full-20k are the full profile's rows,
    # which lets train.py --continue-from add only the new rows.
    samples = []
    for index in range(sample_count // len(corpora)):
        source_code, target_code = DIRECTIONS[index % len(DIRECTIONS)]
        for pairs in corpora:
            prompt = translation_prompt(pairs[index][source_code], source_code, target_code)
            samples.append(([{"role": "user", "content": prompt}], pairs[index][target_code]))
    conversations = [conversation for conversation, _ in samples]

    load_start = time.perf_counter()
    teacher = LLM(
        model=TEACHER,
        revision=REVISIONS[TEACHER],
        tokenizer_revision=REVISIONS[TEACHER],
        language_model_only=True,
        max_model_len=2048,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    model_load_s = time.perf_counter() - load_start
    generate_start = time.perf_counter()
    results = teacher.chat(
        conversations,
        SamplingParams(temperature=0, max_tokens=512),
        chat_template_kwargs={"enable_thinking": False},
    )
    generate_s = time.perf_counter() - generate_start
    # The teacher's translations of the dev2010 prompts let train.py select the distilled
    # student's checkpoint by how closely it follows the teacher, which is what it trains on.
    validation = validation_samples(args.profile)
    validation_results = teacher.chat(
        [conversation for conversation, _ in validation],
        SamplingParams(temperature=0, max_tokens=512),
        chat_template_kwargs={"enable_thinking": False},
    )

    # Drop rows whose reply is blank or hit the token cap, from both files, rather than
    # discarding the whole generation.
    kept = []
    for (conversation, reference), result in zip(samples, results, strict=True):
        completion = result.outputs[0]
        translation = completion.text.strip()
        if completion.finish_reason == "stop" and translation:
            kept.append((conversation, reference, translation))
    dropped = len(samples) - len(kept)
    if dropped:
        print(f"Dropped {dropped} of {len(samples)} rows with blank or truncated teacher replies.")

    # reference.jsonl pairs the same prompts with the human translations, for the control
    # student that shows how much of the gain comes from the teacher's outputs.
    output_dir = Path("artifacts") / DATASET_CONFIG / args.profile
    output_dir.mkdir(parents=True, exist_ok=True)
    write_conversations(output_dir / "teacher.jsonl", [(c, t) for c, _, t in kept])
    write_conversations(output_dir / "reference.jsonl", [(c, r) for c, r, _ in kept])
    write_conversations(
        output_dir / "validation_teacher.jsonl",
        [
            (conversation, result.outputs[0].text.strip())
            for (conversation, _), result in zip(validation, validation_results, strict=True)
            if result.outputs[0].finish_reason == "stop" and result.outputs[0].text.strip()
        ],
    )

    # The teacher's generation cost is part of what distillation costs.
    prompt_tokens = sum(len(result.prompt_token_ids) for result in results)
    output_tokens = sum(len(result.outputs[0].token_ids) for result in results)
    total_s = time.perf_counter() - start
    run = wandb.init(
        name=f"teacher-{args.profile}",
        job_type="teacher",
        config={
            "model": TEACHER,
            "revision": REVISIONS[TEACHER],
            "profile": args.profile,
            "tensor_parallel_size": args.tensor_parallel_size,
            "hardware": hardware_info(),
        },
    )
    # run.log (not only the summary) so the values also appear in W&B charts.
    run.log({
        "data/examples": len(kept),
        "data/dropped": dropped,
        "tokens/prompt_total": prompt_tokens,
        "tokens/output_total": output_tokens,
        "time/model_load_s": model_load_s,
        "time/generate_s": generate_s,
        "time/total_s": total_s,
        "perf/examples_per_s": len(results) / generate_s,
        "perf/output_tokens_per_s": output_tokens / generate_s,
        "perf/total_tokens_per_s": (prompt_tokens + output_tokens) / generate_s,
        "perf/gpu_hours": total_s / 3600 * args.tensor_parallel_size,
    })
    write_run_info(output_dir / "teacher_run.json", run, dropped=dropped)
    run.finish()


def write_conversations(path, rows):
    path.write_text(
        "".join(
            json.dumps(
                {"conversations": conversation + [{"role": "assistant", "content": target}]},
                ensure_ascii=False,
            )
            + "\n"
            for conversation, target in rows
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
