#!/usr/bin/env bash
# Runs on the VM: last progress line of each job, and whether it finished.
cd "$(dirname "$0")"
for n in cpu1 cpu2 cpu3; do
  [[ -f $n.log ]] || { echo "$n: no log yet"; continue; }
  state=$(grep -q JOB_DONE $n.log && echo DONE || (tmux has-session -t $n 2>/dev/null && echo running || echo STOPPED))
  echo "== $n [$state]  $(grep -cE 'FAILED to load|ATTEMPT .* FAILED' $n.log) failures"
  grep -E "chrF\+\+ .* s/sent|=== |done already" $n.log | tail -2
done
uptime
