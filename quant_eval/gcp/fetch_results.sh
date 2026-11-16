#!/usr/bin/env bash
# Run on your Mac when all three jobs are DONE (./vm.sh status).
# Builds the combined table on the VM, then copies everything into ./results/ next to this script.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/config.env"
G=(gcloud); [[ -n "$PROJECT" ]] && G+=(--project "$PROJECT")
"${G[@]}" compute ssh "$VM" --zone "$ZONE" --command "cd ~/$REMOTE_DIR && . .venv/bin/activate && \
  HF_HUB_OFFLINE=1 python run_chrf.py --summarize-only --out $OUT && \
  tar czf results.tgz $OUT cpu*.log chrf_work/data"
mkdir -p "$HERE/results"
"${G[@]}" compute scp --zone "$ZONE" "$VM:~/$REMOTE_DIR/results.tgz" "$HERE/results/"
tar xzf "$HERE/results/results.tgz" -C "$HERE/results"
echo; cat "$HERE/results/$OUT/chrf_summary.csv"
echo; echo "Saved in $HERE/results/. Check it, then: ./vm.sh delete"
