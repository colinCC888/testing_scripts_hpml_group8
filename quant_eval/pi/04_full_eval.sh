#!/usr/bin/env bash
# Full evaluation per model with the team's pipeline (sweep/run_all.py):
#   speed:   litert lm benchmark, RUNS repetitions (prefill/decode tok/s, TTFT, init)
#   quality: litert lm serve + chrF++ on the first EVAL_LIMIT sentences of IWSLT (zh->en)
#            and WMT24++ (en->zh), plus device telemetry (RSS, temperature, CPU)
# One config for every model. Resumable (--resume). Usage:
#   quant_eval/pi/04_full_eval.sh                 # all models in models.tsv
#   quant_eval/pi/04_full_eval.sh official g_mixed48
source "$(dirname "$0")/common.sh"
need_models_tsv
[[ -f sweep/data/prepared/manifest.json ]] || "$PI_EVAL/00_prepare_data.sh"
only=" $* "
while IFS=$'\t' read -r name id path; do
  [[ $# -eq 0 || "$only" == *" $name "* ]] || continue
  [[ -f "$path" ]] || { echo "[missing] $path"; continue; }
  out="$REPO/$RESULTS_DIR/full/$name"; mkdir -p "$out"
  printf '{"name": "%s", "model_id": "%s", "model_path": "%s", "model_bytes": %s}\n' \
    "$name" "$id" "$path" "$(stat -c %s "$path")" > "$out/model_info.json"
  echo "=== $name ($id) $(date)"
  (cd sweep && python3 run_all.py --model "$path" --model-id "$id" --out "$out" --name "pi-$name" \
      --mode grid --backend "$BACKEND" \
      --prefill-tokens "$PREFILL" --decode-tokens "$DECODE" --cpu-thread-count "$THREADS" \
      --base-prefill "$PREFILL" --base-decode "$DECODE" --base-threads "$THREADS" \
      --runs "$RUNS" --eval-limit "$EVAL_LIMIT" \
      --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY" --wandb-mode "$WANDB_MODE" \
      --resume) || echo "[FAILED] $name (see output above); continuing"
done < "$MODELS_TSV"
python3 "$PI_EVAL/summarize.py"
