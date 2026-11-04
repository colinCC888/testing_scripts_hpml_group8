#!/usr/bin/env bash
# Export Gemma 4 E2B to an UNQUANTIZED .litertlm once; quantize_variants.py builds every
# variant from it. Run on x86 Linux with lots of RAM and disk (fp32 E2B is roughly 4 bytes x total params; check free disk first).
#
# Usage: ./export_float.sh [out_dir]
set -euo pipefail

OUT="${1:-$(cd "$(dirname "$0")" && pwd)/out/float}"
mkdir -p "$OUT"

# --quantization_recipe='' disables the default dynamic_wi8_afp32 recipe
# (the same flag Google's NPU examples use to get an unquantized model).
litert-torch export_hf \
  --model="${MODEL:-google/gemma-4-E2B-it}" \
  --output_dir="$OUT" \
  --externalize_embedder \
  --jinja_chat_template_override="${TEMPLATE:-litert-community/gemma-4-E2B-it-litert-lm}" \
  --quantization_recipe='' \
  --cache_length="${CACHE_LEN:-1024}" \
  --prefill_lengths="${PREFILL:-128,256,512}" \
  2>&1 | tee "$OUT/export.log"

ls -lh "$OUT"/*.litertlm

# Quick alternative for built-in recipes only, no Python needed:
#   aeq --model_file="$OUT/<name>.litertlm" --recipe=gemma4_mixed48_b32 --output_dir=out/variants
