#!/usr/bin/env bash
# Run the distillation pipeline on one CUDA GPU host.
# Usage: bash run_pipeline.sh <profile> [step] [extra train.py arguments]
#   profile  smoke | full | full-20k
#   step     setup | teacher | train | export | all (default)
# Examples:
#   bash run_pipeline.sh smoke
#   bash run_pipeline.sh full train --resume
#   bash run_pipeline.sh full-20k train --continue-from artifacts/en-zh/full
# The full profiles push models to Hugging Face. Set NO_PUSH=1 to skip the uploads.
# Keys and settings come from .env (see .env.example).
set -euo pipefail
cd "$(dirname "$0")"
# Export the non-empty settings from .env, keeping anything already set in the shell.
if [ -f .env ]; then
  while IFS='=' read -r key value; do
    value=${value%\"}; value=${value#\"}; value=${value%\'}; value=${value#\'}
    if [[ $key =~ ^[A-Z_][A-Z0-9_]*$ && -n $value && -z ${!key:-} ]]; then export "$key=$value"; fi
  done < .env
fi
profile=${1:?Usage: bash run_pipeline.sh <smoke|full|full-20k> [step] [train.py arguments]}
step=${2:-all}
shift $(($# < 2 ? $# : 2))
# uv's own Python builds ship the C headers that Triton compiles against. System Pythons
# on some images, such as Google's Deep Learning VM, lack Python.h.
export UV_NO_CACHE=1 UV_PYTHON_PREFERENCE=only-managed PATH="$HOME/.local/bin:$PATH"
run_dir=artifacts/en-zh/$profile
push=()
if [ "$profile" != smoke ] && [ -z "${NO_PUSH:-}" ]; then push=(--push-to-hub); fi

log() { echo; echo "===== $* $(date -u +%H:%M:%S) ====="; }

setup() {
  log setup
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  if [ ! -x .venv-teacher/bin/python ]; then
    uv venv --python 3.12 .venv-teacher
    uv pip install --python .venv-teacher/bin/python 'vllm==0.34.0' 'wandb==0.31.3'
  fi
  if [ ! -x .venv-student/bin/python ]; then
    uv venv --python 3.12 .venv-student
    uv pip install --python .venv-student/bin/python torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
      --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python .venv-student/bin/python -r requirements-student.txt
  fi
}

teacher() {
  log teacher
  .venv-teacher/bin/python teacher.py --profile "$profile"
  wc -l "$run_dir/teacher.jsonl" "$run_dir/reference.jsonl"
}

train() {
  for targets in teacher reference; do
    log "train $targets"
    .venv-student/bin/python train.py --profile "$profile" --targets "$targets" "${push[@]}" "$@"
  done
}

export_bundle() {
  log export
  local repo=
  if [ ${#push[@]} -gt 0 ]; then repo=${HF_NAMESPACE:-supmine}/gemma-4-e2b-it-en-zh-distilled-$profile; fi
  HF_REPO=$repo bash export_litertlm.sh "$run_dir/merged"
  bash run_litertlm.sh "$run_dir/litert/model.litertlm"
}

case $step in
  setup) setup ;;
  teacher) teacher ;;
  train) train "$@" ;;
  export) export_bundle ;;
  all) setup; teacher; train "$@"; export_bundle ;;
  *) echo "Unknown step $step"; exit 2 ;;
esac
log done
