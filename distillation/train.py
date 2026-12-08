"""Train and merge Gemma 4 E2B for Chinese-English translation."""

# Adapted 2026-12-02 from Unsloth's LGPL-3.0 Gemma 3n conversational notebook.
# https://github.com/unslothai/notebooks/blob/main/nb/Gemma3N_(4B)-Conversational.ipynb

import argparse
import json
import os
import time
from pathlib import Path

from data import (
    HF_NAMESPACE,
    REVISIONS,
    add_wandb_arguments,
    configure_wandb,
    hardware_info,
    validation_samples,
    write_run_info,
)


# (teacher rows, trainer arguments)
PROFILES = {
    "smoke": (20, dict(max_steps=5, warmup_steps=1, learning_rate=2e-4, eval_steps=5)),
    "full": (5_000, dict(max_steps=-1, warmup_steps=50, learning_rate=2e-4, eval_steps=250)),
    "full-20k": (20_000, dict(max_steps=-1, warmup_steps=100, learning_rate=2e-4, eval_steps=250)),
}
LORA_RANK = 16
LORA_ALPHA = 32
MAX_SEQ_LENGTH = 2048
SEED = 3407
STUDENT = "unsloth/gemma-4-E2B-it"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Directory containing teacher.jsonl and reference.jsonl and receiving the checkpoints.",
    )
    parser.add_argument(
        "--targets",
        choices=("teacher", "reference"),
        default="teacher",
        help="Train on the teacher's translations, or on the human references as a control.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run from the latest checkpoint in its checkpoints/ folder.",
    )
    parser.add_argument(
        "--continue-from",
        type=Path,
        help="Earlier profile directory, such as artifacts/en-zh/full. Start from its LoRA adapter "
        "for the same --targets and train only on rows it has not seen.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help=f"Upload the merged model and adapter to a public {HF_NAMESPACE}/ repo.",
    )
    parser.add_argument(
        "--hub-suffix",
        default="",
        help="Appended to the Hugging Face repo name. Write it with =, such as --hub-suffix=-v3.",
    )
    add_wandb_arguments(parser)
    args = parser.parse_args()
    configure_wandb(args)
    start = time.perf_counter()
    run_dir = args.run_dir or Path("artifacts") / "en-zh" / args.profile
    sample_count, training_args = PROFILES[args.profile]
    data_path = run_dir / f"{args.targets}.jsonl"
    if not data_path.is_file():
        parser.error(f"Missing training data: {data_path}")
    output_dir = run_dir if args.targets == "teacher" else run_dir / "reference"
    label = "distilled" if args.targets == "teacher" else "reference"
    hub_repo = f"{HF_NAMESPACE}/gemma-4-e2b-it-en-zh-{label}-{args.profile}{args.hub_suffix}" if args.push_to_hub else None
    if hub_repo:
        from huggingface_hub import HfApi

        HfApi().whoami()  # Fail before training if no Hugging Face token is configured.
    run_info_path = output_dir / "train_run.json"
    if args.resume and run_info_path.is_file():
        # Append to the interrupted run's W&B history instead of starting a new run.
        os.environ["WANDB_RUN_ID"] = json.loads(run_info_path.read_text())["wandb_run_id"]
        os.environ["WANDB_RESUME"] = "allow"

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    # Import Unsloth before TRL so its trainer patches are applied.
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import torch
    import wandb
    from datasets import Dataset, load_dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    torch._dynamo.config.recompile_limit = 64
    dataset = load_dataset("json", data_files=str(data_path), split="train")
    # teacher.py drops the occasional blank or truncated reply, so allow a few missing rows.
    if not 0.95 * sample_count <= len(dataset) <= sample_count:
        parser.error(f"Expected about {sample_count} rows for {args.profile}, found {len(dataset)}.")
    if args.continue_from:
        previous_dir = args.continue_from if args.targets == "teacher" else args.continue_from / "reference"
        with open(args.continue_from / f"{args.targets}.jsonl", encoding="utf-8") as rows:
            seen = {json.loads(row)["conversations"][0]["content"] for row in rows}
        dataset = dataset.filter(lambda row: row["conversations"][0]["content"] not in seen)
        print(f"Continuing from {previous_dir}: training on {len(dataset)} unseen rows.")
    # Validate on dev2010 in both directions against the human references and, when teacher.py
    # wrote them, the teacher's translations. Each student keeps the checkpoint that best matches
    # its own training targets: a distilled student's loss against human references rises as it
    # learns the teacher's style, so selecting on it would keep an early checkpoint. The IWSLT
    # test sets are reserved for the final evaluation and never used here.
    validation = {
        "reference": Dataset.from_list([
            {"conversations": conversation + [{"role": "assistant", "content": reference}]}
            for conversation, reference in validation_samples(args.profile)
        ])
    }
    teacher_validation_path = run_dir / "validation_teacher.jsonl"
    if teacher_validation_path.is_file():
        validation["teacher"] = load_dataset("json", data_files=str(teacher_validation_path), split="train")
    elif args.targets == "teacher":
        parser.error(f"Missing {teacher_validation_path}; rerun teacher.py for this profile.")
    selection_metric = f"eval_{args.targets}_loss"

    load_start = time.perf_counter()
    model, tokenizer = FastModel.from_pretrained(
        model_name=STUDENT,
        revision=REVISIONS[STUDENT],
        dtype=torch.bfloat16,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=False,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        bias="none",
        random_state=SEED,
    )
    if args.continue_from:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        adapter = load_file(previous_dir / "adapter" / "adapter_model.safetensors")
        if set_peft_model_state_dict(model, adapter).unexpected_keys:
            raise RuntimeError(f"{previous_dir / 'adapter'} does not match this LoRA configuration.")
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")
    model_load_s = time.perf_counter() - load_start

    def format_conversations(examples):
        texts = [
            tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            ).removeprefix("<bos>")
            for conversation in examples["conversations"]
        ]
        return {"text": texts}

    dataset = dataset.map(format_conversations, batched=True)
    validation = {name: data.map(format_conversations, batched=True) for name, data in validation.items()}
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        eval_dataset=validation,
        args=SFTConfig(
            output_dir=str(output_dir / "checkpoints"),
            max_length=MAX_SEQ_LENGTH,
            dataset_text_field="text",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=4,
            gradient_accumulation_steps=4,
            num_train_epochs=1,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            eval_strategy="steps",
            save_strategy="steps",
            save_steps=training_args["eval_steps"],
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model=selection_metric,
            greater_is_better=False,
            seed=SEED,
            report_to="wandb",
            run_name=f"train-{args.profile}-{args.targets}",
            **training_args,
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )

    # Count the tokens each training forward pass processes, for throughput.
    tokens = {"train": 0}

    def count_tokens(module, args, kwargs):
        if module.training:
            mask = kwargs.get("attention_mask")
            tokens["train"] += int(mask.sum()) if mask is not None else kwargs["input_ids"].numel()

    model.register_forward_pre_hook(count_tokens, with_kwargs=True)

    class PerformanceCallback(TrainerCallback):
        """Add step time, token throughput, and GPU memory to each step's W&B row."""

        def __init__(self, config):
            self.config = config

        def on_train_begin(self, args, state, control, **kwargs):
            # The Trainer's W&B callback has created the run by now.
            wandb.config.update(self.config, allow_val_change=True)
            write_run_info(run_info_path, wandb.run)

        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.step_start, self.step_tokens = time.perf_counter(), tokens["train"]

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            seconds = time.perf_counter() - self.step_start
            step_tokens = tokens["train"] - self.step_tokens
            # commit=False merges these into the row the Trainer logs for this step.
            wandb.log(
                {
                    "perf/step_time_s": seconds,
                    "perf/step_tokens": step_tokens,
                    "perf/tokens_per_s": step_tokens / seconds,
                    "perf/cumulative_tokens": tokens["train"],
                    "perf/gpu_memory_allocated_gb": torch.cuda.memory_allocated() / 1e9,
                    "perf/gpu_memory_reserved_gb": torch.cuda.memory_reserved() / 1e9,
                    "perf/gpu_memory_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                },
                commit=False,
            )

    trainer.add_callback(PerformanceCallback({
        "profile": args.profile,
        "targets": args.targets,
        "continue_from": str(args.continue_from or ""),
        "student_revision": REVISIONS[STUDENT],
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "selection_metric": selection_metric,
        "hardware": hardware_info(),
    }))
    train_metrics = trainer.train(resume_from_checkpoint=args.resume or None).metrics
    train_runtime = train_metrics["train_runtime"]

    save_start = time.perf_counter()
    adapter_dir = str(output_dir / "adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    model.save_pretrained_merged(str(output_dir / "merged"), tokenizer)
    merge_save_s = time.perf_counter() - save_start
    total_s = time.perf_counter() - start

    parameters = list(model.parameters())
    trainable = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in parameters)
    labels = trainer.train_dataset["labels"] if "labels" in trainer.train_dataset.column_names else []
    final = {
        "params/total": total,
        "params/trainable": trainable,
        "params/trainable_percent": 100 * trainable / total,
        "data/train_examples": len(trainer.train_dataset),
        "data/validation_examples": len(validation["reference"]),
        "data/train_tokens": tokens["train"],
        "data/train_target_tokens": sum(sum(label != -100 for label in row) for row in labels),
        "time/model_load_s": model_load_s,
        "time/train_s": train_runtime,
        "time/merge_save_s": merge_save_s,
        "time/total_s": total_s,
        "perf/avg_tokens_per_s": tokens["train"] / train_runtime,
        "perf/peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "perf/gpu_hours": total_s / 3600 * torch.cuda.device_count(),
        "gpu/name": torch.cuda.get_device_name(),
        "gpu/count": torch.cuda.device_count(),
        # The checkpoint load_best_model_at_end restored, which is the one merged and pushed.
        "select/best_step": int(trainer.state.best_model_checkpoint.rsplit("-", 1)[1]),
        "select/best_metric": trainer.state.best_metric,
    }
    wandb.run.summary.update(final)
    # The Trainer and summary.update keep these end-of-run values in the summary only, which
    # W&B line charts cannot plot. Log the numeric ones once more at the final step.
    wandb.log({
        **{key: value for key, value in {**final, **train_metrics}.items() if isinstance(value, (int, float))},
        "train/global_step": trainer.state.global_step,
    })

    if hub_repo:
        api = HfApi()
        api.create_repo(hub_repo, exist_ok=True)
        api.upload_folder(repo_id=hub_repo, folder_path=output_dir / "merged")
        api.upload_folder(repo_id=hub_repo, folder_path=output_dir / "adapter", path_in_repo="adapter")
        wandb.run.summary["hub/repo"] = hub_repo
    write_run_info(run_info_path, wandb.run, hub_repo=hub_repo)
    if hub_repo:
        api.upload_file(path_or_fileobj=run_info_path, path_in_repo="train_run.json", repo_id=hub_repo)


if __name__ == "__main__":
    main()
