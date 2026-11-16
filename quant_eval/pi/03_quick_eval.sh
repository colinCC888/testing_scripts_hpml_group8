#!/usr/bin/env bash
# Smoke test: first QUICK_LIMIT sentences per dataset for every model (official first = baseline).
# Minutes per model. Catches broken variants before the long full evaluation.
source "$(dirname "$0")/common.sh"
need_models_tsv
[[ -f sweep/data/prepared/manifest.json ]] || "$PI_EVAL/00_prepare_data.sh"
ids=$(cut -f2 "$MODELS_TSV" | tr '\n' ' ')
python3 quantization/quick_eval.py --models $ids --limit "$QUICK_LIMIT" \
  --backend "$BACKEND" --threads "$THREADS" --max-tokens "$DECODE" \
  --out "$RESULTS_DIR/quick_eval" "$@"
