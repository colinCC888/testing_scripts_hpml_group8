#!/usr/bin/env bash
# Runs on the VM, after the models are downloaded (see README step 4).
# Starts three CPU jobs in tmux (cpu1..cpu3). Each one retries up to 5 times; the script resumes,
# so a retry only redoes the sentence that was interrupted. Offline mode: no token needed here.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-chrf_out_cpu}"
THREADS="${THREADS:-$(( $(nproc) / 3 ))}"; (( THREADS >= 1 )) || THREADS=1
JOBS=(
  "--models wo_fp16 dyn_w2_b32"                                  # + official (baseline)
  "--skip-official --models dyn_w8 g_mixed48 g_mixed48_hr"
  "--skip-official --models wo_w4 g_mixed48_b32 dyn_w4_all"
)
for i in 0 1 2; do
  name="cpu$((i + 1))"
  if tmux has-session -t "$name" 2>/dev/null; then echo "$name already running"; continue; fi
  cmd="cd $PWD && . .venv/bin/activate && export HF_HUB_OFFLINE=1 && \
for a in 1 2 3 4 5; do python run_chrf.py --backend cpu --threads $THREADS ${JOBS[$i]} --out $OUT \
>> $name.log 2>&1 && break; echo \"ATTEMPT \$a FAILED\" >> $name.log; sleep 30; done; echo JOB_DONE >> $name.log"
  tmux new-session -d -s "$name" "$cmd"
  echo "started $name: ${JOBS[$i]}  (threads $THREADS)"
done
