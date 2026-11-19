#!/usr/bin/env bash
# Run the translation pipeline once per quantized Gemma 4 E2B variant, so the model file is
# the only thing that changes between runs. Variants come from the Hugging Face repo built by
# quantize_variants.py; each is imported into litert-lm under its own ID. The name "official"
# runs Google's released file as the baseline, with the same config.
#
# Usage: ./run_variants.sh [official|variant ...]  (default: official, then every variant)
# Env:   CONFIG         experiment config       (configs/translation_local.json)
#        SETUP          machine setup to extend (configs/setups/nvidia.example.json)
#        OUT            output root             (runs/quant-<timestamp>)
#        MODELS         download directory      (quantization/out; <MODELS>/variants, <MODELS>/official)
#        REPO           variants repo           (supmine/gemma4-e2b-quant-variants)
#        BASELINE_REPO  official repo           (litert-community/gemma-4-E2B-it-litert-lm)
#        BASELINE_FILE  official file           (gemma-4-E2B-it.litertlm)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-configs/translation_local.json}"
SETUP="${SETUP:-configs/setups/nvidia.example.json}"
OUT="${OUT:-runs/quant-$(date +%Y%m%d-%H%M%S)}"
MODELS="${MODELS:-quantization/out}"
REPO="${REPO:-supmine/gemma4-e2b-quant-variants}"
BASELINE_REPO="${BASELINE_REPO:-litert-community/gemma-4-E2B-it-litert-lm}"
BASELINE_FILE="${BASELINE_FILE:-gemma-4-E2B-it.litertlm}"
if [ $# -gt 0 ]; then
  VARIANTS=("$@")
else
  # Baseline first; dyn_w2_b32 is expected to break (lower bound), so it runs last.
  VARIANTS=(official dyn_w8 g_mixed48 g_mixed48_b32 g_mixed48_hr wo_w4 wo_fp16 dyn_w4_all dyn_w2_b32)
fi

for tool in hf litert-lm "$PYTHON"; do
  command -v "$tool" >/dev/null || { echo "Missing $tool on PATH" >&2; exit 1; }
done
[ -f "$CONFIG" ] && [ -f "$SETUP" ] || { echo "Missing $CONFIG or $SETUP" >&2; exit 1; }

# Only the requested variants; the float export in the repo is large and unused here.
includes=()
for v in "${VARIANTS[@]}"; do
  if [ "$v" = official ]; then
    hf download "$BASELINE_REPO" "$BASELINE_FILE" --local-dir "$MODELS/official"
  else
    includes+=(--include "variants/gemma4_e2b_$v.litertlm")
  fi
done
# Without --include, hf would fetch the whole repo.
if [ ${#includes[@]} -gt 0 ]; then
  hf download "$REPO" "${includes[@]}" --local-dir "$MODELS"
fi
MODELS="$(cd "$MODELS" && pwd)"

mkdir -p "$OUT"
# Generated setups sit next to the base setup so its relative paths still resolve;
# the local* prefix keeps them out of git if cleanup is skipped.
SETUP_DIR="$(dirname "$SETUP")"
trap 'rm -f "$SETUP_DIR"/local-variant-*.json' EXIT

failed=()
for v in "${VARIANTS[@]}"; do
  if [ "$v" = official ]; then
    file="$MODELS/official/$BASELINE_FILE"
  else
    file="$MODELS/variants/gemma4_e2b_$v.litertlm"
  fi
  id="gemma4-e2b-$v"
  echo "=== $v ($id)"
  if [ ! -f "$file" ]; then
    echo "Missing $file" >&2; failed+=("$v"); continue
  fi
  # Similar IDs make a wrong alias easy to miss; verify_loaded_file checks the file the server opened.
  if ! grep -Fqw -- "$id" <<< "$(litert-lm list)"; then
    litert-lm import "$file" "$id" || { echo "Import failed: $v" >&2; failed+=("$v"); continue; }
  fi
  # The server opens the registered copy (a hard link under the models directory), so
  # point model.path there; verify_loaded_file compares paths, and the hash is unchanged.
  registered="$(litert-lm list | sed -n 's/^Listing models in: //p')/$id/model.litertlm"
  [ -f "$registered" ] && file="$registered"
  setup="$SETUP_DIR/local-variant-$v.json"
  "$PYTHON" - "$SETUP" "$setup" "$file" "$id" <<'EOF'
import json, sys
base, out, path, model_id = sys.argv[1:]
setup = json.load(open(base))
setup.setdefault('model', {}).update(path=path, id=model_id, verify_loaded_file=True)
json.dump(setup, open(out, 'w'), indent=2)
EOF
  "$PYTHON" -m pipeline --config "$CONFIG" --setup "$setup" --out "$OUT/$v" || failed+=("$v")
  rm -f "$setup"
done

echo "Results: $OUT"
if [ ${#failed[@]} -gt 0 ]; then
  printf '%s\n' "${failed[@]}" > "$OUT/failed.txt"
  echo "Failed: ${failed[*]} (see $OUT/<variant>/manifest.json)" >&2
  exit 1
fi
