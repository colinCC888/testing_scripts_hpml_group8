"""Quantization-aware training of the v3 student for LiteRT's g_mixed48 recipe.

The student starts from the unquantized (bf16) merged model. Its transformer FC weights are
trained in fp32 and fake-quantized in every forward pass exactly as LiteRT Quantizer will
quantize them (int4, symmetric, one scale per output channel), with a straight-through
estimator for the gradient. The embedding tables (int4) and per-layer-embedding FCs (int8)
are quantized once and frozen. The loss is the KL divergence to the frozen bf16 model's
next-token distribution on the response tokens (self-distillation with soft labels).

Dev: the bf16 model first translates the dev2010 prompts itself (greedy, cached in
<out>/dev_bf16.jsonl), and the dev KL is measured on those translations, the text the model
writes when deployed. The IWSLT test sets are never used.

The saved checkpoint holds the quantized-then-dequantized weights in bf16, so
quantization/export_variants.sh with g_mixed48 reproduces the trained int4 values.

Usage: python qat/train_qat.py --merged artifacts/en-zh/full-20k/merged \
           --data artifacts/en-zh/full-20k/teacher.jsonl \
           --dev artifacts/en-zh/full-20k/validation_teacher.jsonl --out artifacts/qat/g_mixed48
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402,F401  (loads .env for W&B)
from fakequant import fake_quant, group  # noqa: E402


def ste_linear(module, bits):
    """Make an nn.Linear train an fp32 master weight through int-N fake quantization."""
    module.weight = torch.nn.Parameter(module.weight.detach().float(), requires_grad=True)

    def forward(x):
        w = module.weight
        with torch.no_grad():
            q = fake_quant_gpu(w, bits)
        w = w + (q - w).detach()  # straight-through estimator
        return F.linear(x, w.to(x.dtype), module.bias)

    module.forward = forward


def fake_quant_gpu(w, bits):
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax if bits >= 8 else -(2 ** (bits - 1))
    scale = (w.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-9)
    return torch.round(w / scale).clamp(qmin, qmax) * scale


def encode(tokenizer, prompt, response, max_len):
    p = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
        tokenize=False, enable_thinking=False)
    assert full.startswith(p)
    p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
    r_ids = tokenizer(full[len(p):], add_special_tokens=False)["input_ids"]
    ids = (p_ids + r_ids)[:max_len]
    return ids, len(p_ids)


def batches(examples, batch_size, pad_id, device):
    for i in range(0, len(examples) - batch_size + 1, batch_size):
        chunk = examples[i:i + batch_size]
        length = max(len(ids) for ids, _ in chunk)
        input_ids = torch.full((len(chunk), length), pad_id, dtype=torch.long)
        attention = torch.zeros((len(chunk), length), dtype=torch.long)
        mask = torch.zeros((len(chunk), length), dtype=torch.bool)  # positions predicting a response token
        for row, (ids, start) in enumerate(chunk):
            input_ids[row, :len(ids)] = torch.tensor(ids)
            attention[row, :len(ids)] = 1
            mask[row, start - 1:len(ids) - 1] = True
        yield input_ids.to(device), attention.to(device), mask.to(device)


@torch.no_grad()
def translate(model, tokenizer, prompts, device, batch_size=16, max_new_tokens=512):
    """Greedy translations of `prompts` by `model`, decoded without special tokens."""
    pad_side, tokenizer.padding_side = tokenizer.padding_side, "left"
    outputs = []
    for i in range(0, len(prompts), batch_size):
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                 for q in prompts[i:i + batch_size]]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        outputs += [t.strip() for t in tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                                              skip_special_tokens=True)]
    tokenizer.padding_side = pad_side
    return outputs


def kl_loss(student_logits, teacher_logits, mask):
    s = student_logits[mask].float()
    t = teacher_logits[mask].float()
    t_logp = F.log_softmax(t, dim=-1)
    return (t_logp.exp() * (t_logp - F.log_softmax(s, dim=-1))).sum(-1).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merged", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True,
                   help="validation_teacher.jsonl from teacher.py; only its dev2010 prompts are used")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=0, help="0 = one epoch")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--fc-bits", type=int, default=4)
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    torch.manual_seed(0)
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(a.merged)
    rows = [json.loads(line)["conversations"] for line in open(a.data)]
    train = [encode(tokenizer, c[0]["content"], c[1]["content"], a.max_len) for c in rows]
    random.Random(0).shuffle(train)
    steps = a.max_steps or len(train) // a.batch_size

    teacher = Gemma4ForConditionalGeneration.from_pretrained(a.merged, dtype=torch.bfloat16).to(device).eval()
    teacher.requires_grad_(False)
    # Dev: the dev2010 prompts (never the test sets), answered by the bf16 model itself. The dev
    # KL on these tracks how closely the quantized model follows the text the bf16 model writes.
    dev_prompts = [json.loads(line)["conversations"][0]["content"] for line in open(a.dev)]
    dev_cache = a.out / "dev_bf16.jsonl"
    if dev_cache.exists():  # reuse on resume, so every dev KL uses the same translations
        dev_hyps = [json.loads(line)["hyp"] for line in open(dev_cache)]
    else:
        dev_hyps = translate(teacher, tokenizer, dev_prompts, device)
        with open(dev_cache, "w") as f:
            for q, h in zip(dev_prompts, dev_hyps):
                f.write(json.dumps({"prompt": q, "hyp": h}, ensure_ascii=False) + "\n")
    dev = [encode(tokenizer, q, h, a.max_len) for q, h in zip(dev_prompts, dev_hyps)]
    print(f"train {len(train)} rows, dev {len(dev)}, {steps} steps of batch {a.batch_size}", flush=True)
    student = Gemma4ForConditionalGeneration.from_pretrained(a.merged, dtype=torch.bfloat16).to(device)
    student.requires_grad_(False)
    counts = {}
    with torch.no_grad():
        for name, param in student.named_parameters():
            g = group(name)
            if g in ("emb", "ple_emb"):
                param.copy_(fake_quant(param.data, 4).to(device))
            elif g == "ple_fc":
                param.copy_(fake_quant_gpu(param.data.float(), 8).to(param.dtype))
            if g:
                counts[g] = counts.get(g, 0) + 1
    trainable = []
    for name, module in student.named_modules():
        if isinstance(module, torch.nn.Linear) and group(name + ".weight") == "fc":
            ste_linear(module, a.fc_bits)
            trainable.append(module.weight)
    counts["fc_trainable"] = len(trainable)
    print("groups:", counts, f"trainable params {sum(t.numel() for t in trainable) / 1e9:.2f}B", flush=True)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False

    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(trainable, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

    ckpt = a.out / "resume.pt"
    start = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for t, saved in zip(trainable, state["weights"]):
                t.copy_(saved)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start = state["step"]
        print(f"resumed at step {start}", flush=True)

    run = None
    if a.wandb:
        import wandb
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", data.WANDB_PROJECT),
                         entity=os.environ.get("WANDB_ENTITY", data.WANDB_ENTITY),
                         name=f"qat-g_mixed48-v3-lr{a.lr:g}", job_type="qat", tags=["v3", "qat", "new-prompt"],
                         config=vars(a) | {"recipe": "g_mixed48", "groups": counts}, resume="allow",
                         id=(a.out / "wandb_id").read_text() if (a.out / "wandb_id").exists() else None)
        (a.out / "wandb_id").write_text(run.id)

    def evaluate():
        student.eval()
        total, n = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for ids, att, mask in batches(dev, 16, tokenizer.pad_token_id, device):
                s = student(input_ids=ids, attention_mask=att).logits
                t = teacher(input_ids=ids, attention_mask=att).logits
                total += kl_loss(s, t, mask).item() * len(ids)
                n += len(ids)
        student.train()
        return total / n

    if start == 0:
        kl0 = evaluate()
        print(f"step 0 dev_kl {kl0:.4f} (quantized, before QAT)", flush=True)
        if run:
            run.log({"dev/kl": kl0, "step": 0})
    student.train()
    it = batches(train, a.batch_size, tokenizer.pad_token_id, device)
    for _ in range(start):
        next(it)
    t0 = time.perf_counter()
    for step in range(start + 1, steps + 1):
        ids, att, mask = next(it)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_logits = teacher(input_ids=ids, attention_mask=att).logits
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s_logits = student(input_ids=ids, attention_mask=att).logits
        loss = kl_loss(s_logits, t_logits, mask)
        del t_logits, s_logits
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            rate = (step - start) / (time.perf_counter() - t0)
            print(f"step {step}/{steps} kl {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{rate:.2f} it/s mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
            if run:
                run.log({"train/kl": loss.item(), "train/lr": sched.get_last_lr()[0], "step": step})
        if step % a.eval_every == 0 or step == steps:
            kl = evaluate()
            print(f"step {step} dev_kl {kl:.4f}", flush=True)
            if run:
                run.log({"dev/kl": kl, "step": step})
            torch.save({"weights": [t.detach().cpu() for t in trainable], "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, str(ckpt) + ".tmp")
            os.replace(str(ckpt) + ".tmp", ckpt)

    # Save quantized-then-dequantized weights in bf16 under the original tensor names.
    merged_dir = a.out / "merged"
    merged_dir.mkdir(exist_ok=True)
    with torch.no_grad():
        for name, module in student.named_modules():
            if isinstance(module, torch.nn.Linear) and group(name + ".weight") == "fc":
                module.weight.data = fake_quant_gpu(module.weight.data, a.fc_bits).to(torch.bfloat16)
    state = student.state_dict()
    out = {}
    # Layers that reuse an earlier layer's KV cache have k/v weights in the checkpoint that the
    # model never loads; copy those unchanged.
    with safe_open(a.merged / "model.safetensors", "pt") as f:
        for n in f.keys():
            tensor = state[n] if n in state else f.get_tensor(n)
            out[n] = tensor.detach().to(torch.bfloat16).cpu().contiguous()
    print(f"saved {sum(n in state for n in out)} trained/frozen tensors, "
          f"{sum(n not in state for n in out)} unused ones copied", flush=True)
    save_file(out, merged_dir / "model.safetensors", metadata={"format": "pt"})
    for f in a.merged.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy(f, merged_dir / f.name)
    print("saved", merged_dir, flush=True)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
