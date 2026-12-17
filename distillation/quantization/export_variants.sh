#!/usr/bin/env bash
# Export a merged checkpoint as quantized .litertlm variants, the way the team builds them:
# one float bundle from export_litertlm.sh, then quantize_variants.py for each variant.
# Run on a Linux x86-64 host with plenty of RAM, from anywhere in the repo.
# Usage: bash quantization/export_variants.sh <merged_dir> [output_dir] [variant ...]
#   Default variants: the five in the team's inspection report.
#   CACHE_LENGTH (default 1024) and PREFILL_LENGTHS (default 128,256,512) set the context.
#   HF_REPO=<namespace>/<repo> also uploads the variants to litert/ctx<CACHE_LENGTH>/.
#   CHECK=0 skips the CPU translation check; KEEP_FLOAT=1 keeps the float bundle.
set -euo pipefail
cd "$(dirname "$0")/.."
# Export the non-empty settings from .env, keeping anything already set in the shell.
if [ -f .env ]; then
  while IFS='=' read -r key value; do
    value=${value%\"}; value=${value#\"}; value=${value%\'}; value=${value#\'}
    if [[ $key =~ ^[A-Z_][A-Z0-9_]*$ && -n $value && -z ${!key:-} ]]; then export "$key=$value"; fi
  done < .env
fi
merged=${1:?Usage: bash quantization/export_variants.sh <merged_dir> [output_dir] [variant ...]}
export CACHE_LENGTH=${CACHE_LENGTH:-1024} PREFILL_LENGTHS=${PREFILL_LENGTHS:-128,256,512}
output=${2:-$(dirname "$merged")/variants-ctx$CACHE_LENGTH}
shift $(($# < 2 ? $# : 2))
variants=("$@")
if [ ${#variants[@]} -eq 0 ]; then variants=(g_mixed48 dyn_w8 g_mixed48_b32 g_mixed48_hr dyn_w4_all); fi
float_dir=$(dirname "$merged")/litert-float-ctx$CACHE_LENGTH

# 1. Float bundle with the requested context. HF_REPO is cleared so it is not uploaded.
# The .done marker is written only after a full export, so a run cut off midway (full disk,
# preemption) exports again instead of quantizing a truncated file.
if [ ! -f "$float_dir/.done" ]; then
  rm -rf "$float_dir"
  QUANTIZATION_RECIPE=none HF_REPO= bash export_litertlm.sh "$merged" "$float_dir"
  touch "$float_dir/.done"
fi

# 2. Quantize. litert-quantizer needs ai-edge-litert 2.4.1, which conflicts with
# litert-torch 0.10.0, so it gets its own environment.
if [ ! -x .venv-quant/bin/python ]; then
  rm -rf .venv-quant  # Discard a half-created environment.
  if command -v uv >/dev/null; then
    UV_PYTHON_PREFERENCE=only-managed uv venv --python 3.11 .venv-quant
    uv pip install --python .venv-quant/bin/python 'litert-quantizer==0.12.0'
  else
    python3.11 -m venv .venv-quant
    .venv-quant/bin/python -m pip install 'litert-quantizer==0.12.0'
  fi
fi
.venv-quant/bin/python quantization/quantize_variants.py \
  --src "$float_dir/model.litertlm" --out-dir "$output" --only "${variants[@]}"
ls -la "$output"

# 3. Every variant must load and translate on the CPU.
if [ "${CHECK:-1}" != 0 ]; then
  for name in "${variants[@]}"; do
    echo "--- $name"
    bash run_litertlm.sh "$output/gemma4_e2b_$name.litertlm"
  done
  rm -f "$output"/*.xnnpack_cache  # LiteRT-LM's runtime caches, 1-2 GB each.
fi

# 4. Optional upload, then drop the float bundle to free disk.
if [ -n "${HF_REPO:-}" ]; then
  .venv-export/bin/hf upload "$HF_REPO" "$output" "litert/ctx$CACHE_LENGTH" --include "*.litertlm" --include "*.recipe.json"
fi
if [ "${KEEP_FLOAT:-0}" != 1 ]; then rm -rf "$float_dir"; fi
