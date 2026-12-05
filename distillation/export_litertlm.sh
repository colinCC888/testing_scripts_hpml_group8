#!/usr/bin/env bash
# Convert a merged student checkpoint into a .litertlm bundle for on-device inference.
# Run this on a Linux x86-64 host with plenty of RAM, not on the Raspberry Pi.
# Usage: bash export_litertlm.sh [merged_dir] [output_dir]
# Set HF_REPO=<namespace>/<repo> to also upload the bundle to that Hugging Face repo.
# Optional overrides of litert-torch's defaults (cache 4096, prefill 128, INT8 dynamic):
#   CACHE_LENGTH=1024 PREFILL_LENGTHS=128,256,512 QUANTIZATION_RECIPE=none
# QUANTIZATION_RECIPE=none writes a float bundle for quantization/quantize_variants.py.
set -euo pipefail
cd "$(dirname "$0")"
# Export the non-empty settings from .env, keeping anything already set in the shell.
if [ -f .env ]; then
  while IFS='=' read -r key value; do
    value=${value%\"}; value=${value#\"}; value=${value%\'}; value=${value#\'}
    if [[ $key =~ ^[A-Z_][A-Z0-9_]*$ && -n $value && -z ${!key:-} ]]; then export "$key=$value"; fi
  done < .env
fi
merged=${1:-artifacts/en-zh/full/merged}
output=${2:-$(dirname "$merged")/litert}

if [ ! -x .venv-export/bin/litert-torch ]; then
  # litert-torch 0.10.0 imports TensorFlow without declaring it, and litert-lm-builder
  # 0.19.0 and later drop the TfLiteModelType attribute that it uses.
  packages=('litert-torch==0.10.0' 'litert-lm-builder==0.18.1' 'transformers==5.19.0' 'tensorflow-cpu==2.22.0' timm)
  rm -rf .venv-export  # Discard a half-created environment.
  if command -v uv >/dev/null; then
    # uv fetches Python 3.11 itself when the host does not have it.
    UV_PYTHON_PREFERENCE=only-managed uv venv --python 3.11 .venv-export
    uv pip install --python .venv-export/bin/python "${packages[@]}"
  else
    python3.11 -m venv .venv-export
    .venv-export/bin/python -m pip install "${packages[@]}"
  fi
fi

options=()
if [ -n "${CACHE_LENGTH:-}" ]; then options+=(--cache_length="$CACHE_LENGTH"); fi
if [ -n "${PREFILL_LENGTHS:-}" ]; then options+=(--prefill_lengths="$PREFILL_LENGTHS"); fi
if [ -n "${QUANTIZATION_RECIPE:-}" ]; then options+=(--quantization_recipe="$QUANTIZATION_RECIPE"); fi
.venv-export/bin/litert-torch export_hf \
  --model="$merged" \
  --output_dir="$output" \
  --task=text_generation \
  --externalize_embedder=True \
  --use_jinja_template=True \
  "${options[@]}"
ls -la "$output"
sha256sum "$output"/*.litertlm
if [ -n "${HF_REPO:-}" ]; then
  # --private applies only if the repo does not exist yet; train.py creates it private.
  .venv-export/bin/hf upload --private "$HF_REPO" "$output/model.litertlm" litert/model.litertlm
fi
