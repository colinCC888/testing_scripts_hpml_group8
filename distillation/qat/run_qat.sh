#!/usr/bin/env bash
# QAT for the g_mixed48 recipe on the v3 distilled model, then export the .litertlm files.
# Quality is measured on the Raspberry Pi, not here; dev KL in the training log and W&B only
# tracks how close the quantized model gets to the bf16 one. Run on the GPU host after the v3
# pipeline (artifacts/en-zh/full-20k: merged/, teacher.jsonl, validation_teacher.jsonl).
# Steps leave markers in logs/steps/, so rerunning after a preemption skips finished steps and
# resumes training from artifacts/qat/<run>/resume.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH" UV_PYTHON_PREFERENCE=only-managed UV_NO_CACHE=1
# Without this, each training run hit one CUDA OOM from fragmentation after step 1500.
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p logs/steps
step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "logs/steps/$name.done" ]; then echo "skip $name (done)"; return; fi
  echo "===== $name $(date -u +%H:%M:%S) ====="
  "$@"
  touch "logs/steps/$name.done"
}
D=artifacts/en-zh/full-20k
REPO=${HF_REPO:-supmine/gemma-4-e2b-it-en-zh-distilled-full-20k-v3-qat}

train() {  # train <out dir> [train_qat.py arguments]
  local out=$1; shift
  .venv-student/bin/python qat/train_qat.py --merged $D/merged --data $D/teacher.jsonl \
    --dev $D/validation_teacher.jsonl --out "$out" --wandb "$@"
  rm -f "$out/resume.pt"  # Finished; free the disk.
}
export_ctx() {  # export_ctx <cache> <prefill lengths>: export, CPU check, upload to litert/ctx<N>/
  CACHE_LENGTH=$1 PREFILL_LENGTHS=$2 HF_REPO=$REPO \
    bash quantization/export_variants.sh $Q/merged $Q/variants-ctx$1 g_mixed48
  rm -rf $Q/variants-ctx$1  # Uploaded; free the disk.
}

Q=artifacts/qat/g_mixed48
step qat-train train $Q --lr 1e-5
step qat-export export_ctx 1024 128,256,512
step qat-export-4096 export_ctx 4096 128,256,512
step qat-export-32000 export_ctx 32000 128,1024

# A second learning rate, to see how sensitive QAT is to it. Compared by dev KL here and by
# simulated chrF++ in qat/quantize_eval/run.sh; it scored worse than 1e-5, so it is not exported.
step qat-train-lr3e-5 train artifacts/qat/g_mixed48_lr3e-5 --lr 3e-5
echo "===== all done $(date -u +%H:%M:%S) ====="
