"""Generate OPUS-100 translation targets with vLLM's batched chat API."""

import argparse
import re
from pathlib import Path

from datasets import Dataset, load_dataset
from vllm import LLM, SamplingParams


SAMPLE_COUNTS = {"smoke": 20, "full": 5_000}
DATASET_CONFIG = "en-zh"
DIRECTIONS = (("zh", "Chinese", "English"), ("en", "English", "Chinese"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=SAMPLE_COUNTS, default="smoke")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    args = parser.parse_args()
    sample_count = SAMPLE_COUNTS[args.profile]

    rows = load_dataset("Helsinki-NLP/opus-100", DATASET_CONFIG, split="train", streaming=True)
    rows = rows.filter(
        lambda row: (
            all(0 < len(text.strip()) <= 512 for text in row["translation"].values())
            and re.search(r"[\u4e00-\u9fff]", row["translation"]["zh"]) is not None
        )
    )
    conversations = []
    for index, row in enumerate(rows.take(sample_count)):
        source_code, source_language, target_language = DIRECTIONS[index % len(DIRECTIONS)]
        source = row["translation"][source_code].strip()
        prompt = (
            f"Translate from {source_language} to {target_language}. "
            f"Return only the {target_language} translation.\n\n{source}"
        )
        conversations.append([{"role": "user", "content": prompt}])
    if len(conversations) != sample_count:
        raise RuntimeError(f"OPUS-100 yielded {len(conversations)} of {sample_count} sources.")

    teacher = LLM(
        model="google/gemma-3-12b-it",
        language_model_only=True,
        max_model_len=2048,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    results = teacher.chat(conversations, SamplingParams(temperature=0, max_tokens=512))

    examples = []
    for index, (conversation, result) in enumerate(zip(conversations, results, strict=True)):
        completion = result.outputs[0]
        translation = completion.text.strip()
        if completion.finish_reason != "stop" or not translation:
            raise RuntimeError(f"Empty or incomplete teacher translation at source row {index}.")
        examples.append({"conversations": conversation + [{"role": "assistant", "content": translation}]})

    output_path = Path("artifacts") / DATASET_CONFIG / args.profile / "teacher.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(examples).to_json(str(output_path))


if __name__ == "__main__":
    main()
