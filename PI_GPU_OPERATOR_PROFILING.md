# Pi 5 GPU profiling

## Run with inferred operation labels

First build the instrumented driver and create its ICD file using the
[Mesa diagnostic guide](diagnostics/mesa/README.md). Then run:

```sh
cd /home/team8/testing_scripts_hpml_group8
source .venv/bin/activate
WORK="$PWD/gpu-shader-debug/mesa-build"
if test -f "$WORK/icd.json" && test -f "$WORK/build/src/broadcom/vulkan/libvulkan_broadcom.so"; then
  sudo -v
  OUT="runs/pi-gpu-check-$(date +%Y%m%d-%H%M%S)"
  HPML_V3DV_SHADER_MAP=1 HPML_GPU_OPERATION_LABELS=1 VK_DRIVER_FILES="$WORK/icd.json" \
    python -m pipeline --config configs/pi/pi-gpu-baseline.json --out "$OUT"
else
  echo 'Instrumented driver missing; build it using the Mesa diagnostic guide.'
fi
```

When enabled, W&B uploads the original trace, labeled trace, and mapping report
in the same Perfetto artifact.

## Run without operation labels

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

If the only reported statistic is `perf_samples_skipped`, the GPU events can
still be checked, but the run is `captured_unvalidated`: CPU sampling may have
missed an entire process. The raw trace can still be uploaded with the
`raw_unvalidated` label. Other loss or parser errors still fail validation.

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

## Shader investigation (offline)

This analysis does not alter capture or inference. After a run, use:

```sh
TRACE="$OUT/trials/<trial-id>/trace.perfetto-trace"
python -m pipeline.gpu_shader_map --trace "$TRACE" \
  --processor "$HOME/.local/share/perfetto/prebuilts/trace_processor_shell-a08e4836171c87be" \
  --out /tmp/gpu-shader-map.json
```

The report pairs hardware submit and IRQ events by device and sequence number.
It links ioctls to scheduler queue events on the same submitting thread, joins
queue and run using fence context and sequence, and links run to the hardware
submit on the worker thread. These links are **unconfirmed**: ioctl tracepoints
do not carry fence IDs, an ioctl may fail, and missing or retried events can
break the chain. The report records event counts, submitters, clients, devices,
loss diagnostics, duplicate and unmatched events, reset events, and confidence.
Its per-`cfg5` rankings are provisional, not verified shader identities.

For an optional SPIR-V diagnostic, run a separate experiment with a writable
existing dump directory and a disabled Mesa shader cache:

```sh
mkdir -p "$PWD/gpu-shader-debug/shaders"
sudo -v
OUT="runs/pi-gpu-shaders-$(date +%Y%m%d-%H%M%S)"
MESA_SPIRV_DUMP_PATH="$PWD/gpu-shader-debug/shaders" MESA_SHADER_CACHE_DISABLE=1 \
  python -m pipeline --config configs/pi/pi-gpu-baseline.json --out "$OUT"
```

The installed Mesa driver must support dumping. This changes caching and is not
a comparable benchmark. SPIR-V filenames do not map themselves to `cfg5` or
model operators. Reliable identification needs additional Mesa/runtime metadata;
this repository does not currently provide a verified bridge.

An experimental Mesa pipeline/shader-key patch and build procedure are in
[diagnostics/mesa/README.md](diagnostics/mesa/README.md). The patch was built and run on the Pi; job-to-ioctl associations remain
unconfirmed.

## Show operation labels in Perfetto

For an instrumented Mesa run, generate a labeled **copy** of the trace using its
same-run `server.log`. The original trace is not modified:

```sh
TRIAL="$OUT/trials/<trial-id>"
python -m pipeline.gpu_shader_map \
  --trace "$TRIAL/trace.perfetto-trace" \
  --mesa-log "$TRIAL/server.log" \
  --processor "$HOME/.local/share/perfetto/prebuilts/trace_processor_shell-a08e4836171c87be" \
  --out /tmp/gpu-shader-map.json \
  --annotated-trace /tmp/gpu-operations.pftrace
```

Open `gpu-operations.pftrace` in Perfetto and find the **V3D operations
(inferred)** track. Each slice spans hardware submit to IRQ and includes its
sequence number, configuration and shader key. The analyzed 2-bit shader is
labeled `Inferred: 2-bit dequantize + dot product + tanh`; other shaders are
labeled unknown. The job-to-shader link is inferred, and these labels are not
native LiteRT operator or Gemma layer names. Generation requires the same-run instrumented Mesa log, a
trace without GPU-relevant loss or parser errors, and a supported BOOTTIME
trace clock. A skipped CPU perf sample is retained as a CPU coverage warning.

To create the labeled copy automatically after an instrumented V3D GPU run,
set `HPML_GPU_OPERATION_LABELS=1` alongside `HPML_V3DV_SHADER_MAP=1` and the
instrumented driver's `VK_DRIVER_FILES` setting shown in
[the Mesa diagnostic guide](diagnostics/mesa/README.md). After GPU SQL
validation, the trial contains `trace.operations.perfetto-trace` and
`gpu_shader_map.json`; `profiling.operation_trace` reports success or failure.
This postprocessing is opt-in, runs after inference, and needs extra disk space.
With W&B GPU trace upload enabled, successful labeled output and its report are
included alongside the original trace in the Perfetto artifact.
