#!/usr/bin/env bash
# Quantize one group of layers at a time and measure the loss in translation quality, to find
# which part of the g_mixed48 recipe hurts most. IWSLT dev2010 only (the validation split, never
# the test sets), chrF++ per direction. The final quality numbers come from the Raspberry Pi.
#
# 1. bf16 baselines with vLLM on the GPU: v3 distilled, v3 reference, base E2B, teacher 12B.
# 2. Per-group fake quantization (qat/fakequant.py, then vLLM in bf16): all of g_mixed48, the
#    FCs only (int4 + PLE FC int8), embed_tokens only (int4), the per-layer embedding only (int4).
# 3. The real v3 .litertlm variants at ctx1024 with litert-lm on the CPU, plus the default bundle.
# 4. The QAT model, if qat/run_qat.sh has run: fake-quantized checkpoint and the real .litertlm.
#    The lr 3e-5 run, if present, is simulated only.
#
# Run on the GPU host after the v3 pipeline. Outputs go to qat/quantize_eval/out/ and
# qat/quantize_eval/scores.txt. Steps leave markers in logs/steps/, so a rerun skips them.
set -euo pipefail
cd "$(dirname "$0")/../.."
E=qat/quantize_eval
mkdir -p logs/steps $E/out
step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "logs/steps/$name.done" ]; then echo "skip $name (done)"; return; fi
  echo "===== $name $(date -u +%H:%M:%S) ====="
  "$@"
  touch "logs/steps/$name.done"
}
D=artifacts/en-zh/full-20k
REPO=supmine/gemma-4-e2b-it-en-zh-distilled-full-20k-v3
Q=artifacts/qat/g_mixed48
vllm() {  # vllm <name> <model> [revision]
  .venv-teacher/bin/python $E/gen_vllm.py "$2" "${3:--}" "$E/out/$1.jsonl"
}
litert() {  # litert <name> <path>
  .venv-runtime/bin/python $E/gen_litert.py "$2" "$E/out/$1.jsonl" 2>&1 | grep -v "^[WI][0-9]"
}
fq() {  # fq <name> <fakequant.py bit options>; bits 0 leaves that group in bf16
  local name=$1; shift
  .venv-student/bin/python qat/fakequant.py $D/merged $E/models/$name "$@"
  vllm "fq_$name" $E/models/$name
  rm -rf $E/models/$name
}
variant() {  # variant <name>: download one ctx1024 variant, translate, delete
  local f=litert/ctx1024/gemma4_e2b_$1.litertlm
  .venv-export/bin/hf download $REPO $f --local-dir $E/models >/dev/null
  litert "v3_ctx1024_$1" "$E/models/$f"
  rm -f $E/models/$f $E/models/$f*.xnnpack_cache
}

step qe-dev .venv-student/bin/python $E/dev_prompts.py

step qe-bf16-v3 vllm v3_distilled_bf16 $D/merged
step qe-bf16-ref vllm v3_reference_bf16 $D/reference/merged
step qe-bf16-base vllm base_e2b_bf16 unsloth/gemma-4-E2B-it d36bdd3855c82a6a1a23f7c459b749f5724ae75d
step qe-bf16-teacher vllm teacher_12b_bf16 google/gemma-4-12B-it 43c9d014b231474fa7212dbb48a762566c2b255d

step qe-fq-all fq g_mixed48_sim
step qe-fq-fc-only fq fc_only --emb 0 --ple-emb 0
step qe-fq-emb-only fq emb_only --fc 0 --ple-fc 0 --ple-emb 0
step qe-fq-pleemb-only fq pleemb_only --fc 0 --ple-fc 0 --emb 0

step qe-default litert v3_default_int8_ctx4096 $D/litert/model.litertlm
for v in dyn_w8 g_mixed48 g_mixed48_b32 g_mixed48_hr dyn_w4_all; do step qe-$v variant $v; done

variant_qat() {  # the QAT .litertlm that run_qat.sh uploaded
  local f=litert/ctx1024/gemma4_e2b_g_mixed48.litertlm
  .venv-export/bin/hf download $REPO-qat $f --local-dir $E/models/qat >/dev/null
  litert qat_ctx1024_g_mixed48 "$E/models/qat/$f"
  rm -rf $E/models/qat
}
if [ -d $Q/merged ]; then
  step qe-qat-sim vllm qat_g_mixed48_sim $Q/merged
  step qe-qat-litert variant_qat
fi
# The second QAT learning rate (qat/run_qat.sh), simulated only.
if [ -d ${Q}_lr3e-5/merged ]; then
  step qe-qat-sim-lr3e-5 vllm qat_g_mixed48_lr3e-5_sim ${Q}_lr3e-5/merged
fi

.venv-runtime/bin/python $E/score.py | tee $E/scores.txt
echo "===== all done $(date -u +%H:%M:%S) ====="
