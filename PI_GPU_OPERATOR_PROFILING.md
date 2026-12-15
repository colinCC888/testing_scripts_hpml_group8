# Pi 5 GPU profiling

## Run the V3D diagnostic

```sh
cd /home/team8/testing_scripts_hpml_group8
source .venv/bin/activate
sudo -v
OUT="runs/pi-gpu-check-$(date +%Y%m%d-%H%M%S)"
python -m pipeline --config configs/pi/pi-gpu-baseline.json --out "$OUT"
```

Run this as your normal user. `sudo -v` authorizes the privileged tracebox
process before the benchmark; the model server and W&B still run as your user.
The baseline config selects the V3D GPU, `trace` mode, and W&B upload. For V3D GPU tracing, the pipeline sets the V3D WebGPU override and, when
available, selects the Broadcom Vulkan driver unless a Vulkan driver is already
configured. It logs the selected environment in `events.jsonl`. This combination captured V3D jobs on this
Pi; without it, the previous run used the software Vulkan path. Treat output
and performance as diagnostic until separately validated: the override may
expose features the driver reports as unsupported.

## Check the result

```sh
SUMMARY=$(find "$OUT/trials" -name summary.json -print -quit)
python -m json.tool "$SUMMARY" | less
```

In `profiling`, check:

- `status` is `complete` and `gpu_events_captured` is `true`.
- `v3d_csd_submit_events`, `v3d_csd_irq_events`, and
  `kernel_gpu_scheduler_events` are positive.
- `gpu_litert_attribution` is `confirmed`. `gpu_attributed_submitters` lists
  matching process IDs; `request_events` counts submissions during requests.
- CPU samples, request spans, TTFT markers, and phase proxy spans are positive,
  and `loss_or_error_stats` is empty.

If the only loss statistic is `perf_samples_skipped`, CPU coverage is
unvalidated. The raw trace can still be uploaded as `raw_unvalidated`.

The trace is at `$OUT/trials/<trial-id>/trace.perfetto-trace`. The trial also
contains `profiler.log`, `events.jsonl`, and `summary.json`. Open the trace in
[Perfetto](https://ui.perfetto.dev/). With `wandb.upload_gpu_traces: true`, an
eligible trace is also uploaded to the W&B sweep overview. A failed validation
is not uploaded; an unvalidated raw trace is labeled `raw_unvalidated`.

`trace_processor_shell` is needed for automatic SQL validation. The GPU capture
can also find a versioned binary in `~/.local/share/perfetto/prebuilts`. Without it,
a captured trace is `captured_unvalidated`: its size alone does not establish
that GPU jobs were recorded. If request markers are unavailable, the trace also
remains unvalidated. A zero-job trace fails GPU validation when SQL is available.

## If capture is skipped

Check `profiling.profiling_skipped` in the summary and `profiler.log`. For a
tracefs permission error, run these in the same terminal before retrying:

```sh
sudo -v
sudo -n true && echo 'sudo access: OK'
sudo -n test -w /sys/kernel/tracing/tracing_on && echo 'tracefs write access: OK'
sudo -n cat /sys/kernel/tracing/available_events | grep -E 'v3d:|gpu_scheduler:' | head -20
command -v trace_processor_shell || ls "$HOME"/.local/share/perfetto/prebuilts/trace_processor_shell-*
```

The pipeline checks available GPU tracepoints and records those enabled in
`events.jsonl`. It needs writable `trace_marker` access for request markers and
permission to sample CPU callstacks. `full` mode also needs `profiling.mesa_build`
and requires Mesa stage and counter data to validate producer connectivity.

## What the trace shows

Capture starts before the LiteRT-LM server executes and includes initialization,
warmup, and scored requests. GPU and kernel scheduler events are system-wide so
asynchronous driver work is not lost; CPU callstack sampling targets the server.
The trace and client markers use a common Perfetto time base.

- `first_text:*` marks client-observed TTFT. `phase_proxy:prefill:*` runs from
  request start to first text; `phase_proxy:decode:*` runs from first text to
  response completion. These are proxies, not native engine phase boundaries.
- V3D events identify jobs, not Gemma operators. The Python server does not
  currently expose timestamped LiteRT operator events.
- A CSD submit-to-IRQ interval measures elapsed time between those events, not
  pure shader execution. Attribution is confirmed only when a submit or
  submit-ioctl event matches an observed server process; a submit during
  initialization can be attributable without overlapping a request.

## Investigate long GPU jobs

Set `TRACE` to the captured file and `TRACE_PROCESSOR` to the installed
`trace_processor_shell`. First inspect event counts and available arguments:

```sh
TRACE="$OUT/trials/<trial-id>/trace.perfetto-trace"
TRACE_PROCESSOR="$HOME/.local/share/perfetto/prebuilts/trace_processor_shell-a08e4836171c87be"
"$TRACE_PROCESSOR" -Q "
SELECT e.name, a.flat_key, COUNT(*) AS events
FROM ftrace_event e LEFT JOIN args a USING (arg_set_id)
WHERE e.name GLOB 'v3d_*' OR e.name GLOB 'drm_*'
GROUP BY e.name, a.flat_key ORDER BY e.name, a.flat_key;
" "$TRACE"
```

If the kernel exposes a matching `seqno` on submit and IRQ events, inspect the
longest submit-to-IRQ intervals:

```sh
"$TRACE_PROCESSOR" -Q "
WITH submits AS (
  SELECT ts, extract_arg(arg_set_id, 'seqno') AS seqno
  FROM ftrace_event WHERE name = 'v3d_submit_csd'
), irqs AS (
  SELECT ts, extract_arg(arg_set_id, 'seqno') AS seqno
  FROM ftrace_event WHERE name = 'v3d_csd_irq'
)
SELECT s.seqno, s.ts AS submit_ts, i.ts AS irq_ts,
       (i.ts - s.ts) / 1e6 AS submit_to_irq_ms
FROM submits s JOIN irqs i USING (seqno)
WHERE i.ts >= s.ts ORDER BY submit_to_irq_ms DESC LIMIT 100;
" "$TRACE"
```

Check the kernel's actual argument names and whether sequence numbers are
unique before pairing events. Similarly, calculate queue-to-run and run-to-done
only when scheduler events expose a stable shared job ID; do not pair jobs by
order alone. Compare outliers with reset events and kernel messages:

```sh
journalctl -k --since '10 minutes ago' | grep -Ei 'v3d|drm|timeout|reset|fault'
```

A long queue interval suggests delay before execution; a long submit-to-IRQ
interval can reflect computation, a stall, or synchronization. A nearby reset
or timeout message is evidence of recovery; a ~500 ms interval alone is not.
Preserve the trace, generated config, profiler log, and relevant kernel journal
for further analysis.
