"""Train and merge Gemma 3n E2B for Chinese-English translation."""

# Adapted 2026-12-02 from Unsloth's LGPL-3.0 Gemma 3n conversational notebook.
# https://github.com/unslothai/notebooks/blob/main/nb/Gemma3N_(4B)-Conversational.ipynb

import argparse
import os
from pathlib import Path


PROFILES = {
    "smoke": (20, dict(max_steps=5, warmup_steps=1, learning_rate=2e-4)),
    "full": (5_000, dict(max_steps=-1, warmup_steps=50, learning_rate=2e-5)),
}
MAX_SEQ_LENGTH = 2048
SEED = 3407


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Directory containing teacher.jsonl and receiving the checkpoints.",
    )
    args = parser.parse_args()
    run_dir = args.run_dir or Path("artifacts") / "en-zh" / args.profile
    sample_count, training_args = PROFILES[args.profile]
    teacher_path = run_dir / "teacher.jsonl"
    if not teacher_path.is_file():
        parser.error(f"Missing teacher data: {teacher_path}")

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    # Import Unsloth before TRL so its trainer patches are applied.
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    torch._dynamo.config.recompile_limit = 64
    dataset = load_dataset("json", data_files=str(teacher_path), split="train")
    if len(dataset) != sample_count:
        parser.error(f"Expected {sample_count} rows for {args.profile}, found {len(dataset)}.")

    model, tokenizer = FastModel.from_pretrained(
        model_name="unsloth/gemma-3n-E2B-it",
        dtype=None,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=8,
        lora_alpha=8,
        lora_dropout=0,
        bias="none",
        random_state=SEED,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    def format_conversations(examples):
        texts = [
            tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            ).removeprefix("<bos>")
            for conversation in examples["conversations"]
        ]
        return {"text": texts}

    dataset = dataset.map(format_conversations, batched=True)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=str(run_dir / "checkpoints"),
            max_length=MAX_SEQ_LENGTH,
            dataset_text_field="text",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=1,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=SEED,
            report_to="none",
            **training_args,
        ),
    )
    trainer = train_on_responses_only(trainer)
    trainer.train()

    adapter_dir = str(run_dir / "adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    model.save_pretrained_merged(str(run_dir / "merged"), tokenizer)


if __name__ == "__main__":
    main()
