#!/usr/bin/env bash
# QAT experiment for the g_mixed48 recipe on the v3 distilled model, then compare with PTQ on
# IWSLT dev2010 (chrF++). Run from the repo root on the GPU host, after the v3 pipeline and the
# PTQ evaluation (ptq/dev.jsonl and ptq/out/v3_distilled_bf16.jsonl must exist).
# Steps leave markers in logs/steps/, so rerunning after a preemption skips finished steps and
# resumes training from qat/.../resume.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH" UV_PYTHON_PREFERENCE=only-managed UV_NO_CACHE=1
# Training hit one CUDA OOM from fragmentation after step 1500 without this.
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p logs/steps ptq/out
step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "logs/steps/$name.done" ]; then echo "skip $name (done)"; return; fi
  echo "===== $name $(date -u +%H:%M:%S) ====="
  "$@"
  touch "logs/steps/$name.done"
}
M=artifacts/en-zh/full-20k/merged
DATA=artifacts/en-zh/full-20k/teacher.jsonl
REPO=${HF_REPO:-supmine/gemma-4-e2b-it-en-zh-distilled-full-20k-v3-qat}

train() {  # train <out dir> [train_qat.py arguments]
  local out=$1; shift
  .venv-student/bin/python qat/train_qat.py --merged $M --data $DATA --out "$out" --wandb "$@"
  rm -f "$out/resume.pt"  # Finished; free the disk.
}
sim() {  # sim <out dir> <name>: bf16 vLLM on the quantized-then-dequantized weights
  .venv-teacher/bin/python ptq/gen_vllm.py "$1/merged" - "ptq/out/$2.jsonl" 2>&1 | grep -v "^[WI(]" | tail -2
}
litert() {  # litert <name> <path>
  .venv-runtime/bin/python ptq/gen_litert.py "$2" "ptq/out/$1.jsonl" 2>&1 | grep -v "^[WI][0-9]"
}

Q=artifacts/qat/g_mixed48
step qat-train train $Q --lr 1e-5
step qat-sim sim $Q qat_g_mixed48_sim
step qat-export env CACHE_LENGTH=1024 PREFILL_LENGTHS=128,256,512 HF_REPO=$REPO \
  bash quantization/export_variants.sh $Q/merged $Q/variants-ctx1024 g_mixed48
step qat-litert litert qat_ctx1024_g_mixed48 $Q/variants-ctx1024/gemma4_e2b_g_mixed48.litertlm
# Longer contexts, uploaded to litert/ctx<N>/; drop each folder after upload to free the disk.
export_ctx() {  # export_ctx <cache> <prefill lengths>
  CACHE_LENGTH=$1 PREFILL_LENGTHS=$2 HF_REPO=$REPO \
    bash quantization/export_variants.sh $Q/merged $Q/variants-ctx$1 g_mixed48
  rm -rf $Q/variants-ctx$1
}
step qat-export-4096 export_ctx 4096 128,256,512
step qat-export-32000 export_ctx 32000 128,1024

# A second learning rate, simulated only, to see how sensitive QAT is to it.
Q2=artifacts/qat/g_mixed48_lr3e-5
step qat-train-lr3e-5 train $Q2 --lr 3e-5
step qat-sim-lr3e-5 sim $Q2 qat_g_mixed48_lr3e-5_sim

.venv-runtime/bin/python ptq/score.py | tee ptq/scores.txt
echo "===== all done $(date -u +%H:%M:%S) ====="
