# Actionable refactor plan: traceable translation profiling

## Target behavior

Every profiling run must evaluate the prepared translation datasets. Optional `max_num_tokens` is a real-translation configuration axis, not an instruction to generate synthetic input. Warm-up also draws from prepared translation pairs and stays outside scored counts. Record capacity in server configs, prediction rows, manifests, and W&B; do not equate configured token capacity with measured KV bytes.

One command runs a model over prepared source/reference pairs for each requested parameter configuration. Each configuration gets warm-up, real translation inference, request timings, device telemetry, perf recording, and Perfetto capture. Predictions are saved before scoring; chrF++ is calculated from those saved predictions. W&B receives results with the same identities as the local files.

**Every score and profile must be traceable to the requests that produced it.** Keep the code small by retaining the existing inference/scoring logic and using a straight-line runner with explicit inputs, outputs, and cleanup.

This document is the implementation and acceptance checklist. The `pipeline/` package now contains the runner and capture lifecycle; local mode writes client spans for Perfetto, while full mode requires Linux tools. Acceptance checks remain unexecuted at the user's request. Use [LOCAL_RUN.md](LOCAL_RUN.md) to verify the local macOS path manually. Do not treat unchecked items below as verified functionality.

## 1. Establish the behavior to preserve

**Read:** `sweep/run_all.py`, `sweep/evaluate_translations.py`, `sweep/prepare_datasets.py`, `sweep/device_monitor.py`, and `sweep/test_per_config.py`.

- [ ] Capture a small fixed dataset fixture and recorded/mock SSE responses, including usage, errors, and an output-limit finish reason.
- [ ] Record expected outputs from the current evaluator: prompt text, generated text, corpus/domain chrF++, completeness, truncation counts, and timing/usage aggregation. Use real SacreBLEU scoring in the score fixture; a mocked score alone cannot establish equivalence.
- [ ] Preserve IWSLT zh→en and WMT en→zh mapping, reference selection, filtering, dataset revisions/hashes, deterministic runtime settings, and warm-up exclusion.
- [ ] Document intentional changes separately: no synthetic benchmark prerequisite; explicit truncation policy; no cached-prediction reuse in a profiled run; nonzero exit for incomplete required inference/profiling.

**Acceptance:** the programmer has a small reproducible comparison fixture. Code moves can be checked independently of intentional behavior changes. Preserve the old scripts while this comparison is underway.

## 2. Create one small package with clear ownership

- [ ] Create the following files; keep ordinary functions and context managers rather than introducing a framework.

| File | Owns | Existing code to reuse |
| --- | --- | --- |
| `pipeline/__main__.py` | CLI, config validation, sweep expansion, stage logging, experiment lifecycle | `run_all.main`, provenance/settings checks |
| `pipeline/data.py` | Preparation, manifest validation, selected examples | `prepare_datasets.py`, `load_pairs`, shared file hashing |
| `pipeline/inference.py` | Server lifecycle, prompt, SSE, one-request result | `make_server_config`, `launch_server`, `stop_server`, `identify_model_id`, `make_prompt`, `chat_stream` |
| `pipeline/metrics.py` | Scores and timing/usage summaries from saved records | `chrf_score`, `aggregate`, distributions, repetition summaries |
| `pipeline/profiling.py` | Telemetry, perf/Perfetto commands and processes, markers, capture validation | `DeviceMonitor`, relevant CPU collector options, Mesa wrapper lifecycle |
| `pipeline/reporting.py` | Final local summary/manifest and optional W&B output | Existing table/scalar/artifact logging |

- [ ] Use package-relative imports. Eliminate new uses of `sys.path` manipulation and imports from executable scripts.
- [ ] Put short input/output docstrings on the functions crossing these boundaries. Document units and measurement scope next to recorded fields.
- [ ] Keep orchestration visible in `__main__.py`: `main()`, `expand_trials()`, and `run_trial()` should let a reader follow the whole lifecycle. Modules do not run experiments or initialize W&B at import time.

**Acceptance:** `python -m pipeline --help` works without a model, network, W&B credentials, or profiler startup. No new module depends on the synthetic benchmark runner.

## 3. Define the sweep explicitly

- [ ] Add `configs/translation_sweep.json`. Prefer an explicit configuration list over grid/OFAT machinery in version one.
- [ ] Support `--config`, `--out`, and `--dry-run`. Reject unknown keys, duplicate configurations, invalid values, and nonempty output directories before starting inference.
- [ ] Resolve paths relative to the config file, expand home paths, and save absolute resolved paths. Require a model alias and file; verify their binding in step 5.
- [ ] Prepare/verify data once, then expand configurations × repetitions into a deterministic ordered trial list. Run trials sequentially, with a fresh server and warm-up per trial.
- [ ] Do not include synthetic prefill size as a translation parameter. Keep existing synthetic sweeps outside this command.

Example target config; paths are placeholders to replace on the target device:

```json
{
  "model": {"path": "/absolute/path/model.litertlm", "id": "registered-model-alias"},
  "data": {
    "directory": "../data/prepared",
    "prepare_if_missing": false,
    "datasets": ["iwslt2017", "wmt24pp"],
    "limit_per_dataset": 10
  },
  "configurations": [
    {"backend": "cpu", "cpu_threads": 1, "max_output_tokens": 256},
    {"backend": "cpu", "cpu_threads": 4, "max_output_tokens": 256}
  ],
  "repetitions": 1,
  "warmup_requests": 1,
  "request_timeout_seconds": 300,
  "allow_truncation": true,
  "slo_latency_seconds": null,
  "telemetry_interval_seconds": 2,
  "power_command": null,
  "profiling": {
    "mode": "full",
    "perf": "/absolute/path/perf",
    "tracebox": "/absolute/path/tracebox",
    "trace_processor": "/absolute/path/trace_processor_shell",
    "mesa_build": null,
    "gpu_icd": null
  },
  "wandb": {
    "mode": "offline",
    "project": "hpml-gemma-translation",
    "entity": null,
    "upload_predictions": false,
    "upload_traces": false
  }
}
```

`allow_truncation: true` explicitly preserves current integrated behavior. A strict experiment sets it to `false`. `profiling.mode` is `none` or `full`; full requires perf and Perfetto, plus Mesa prerequisites for a GPU configuration. Retain existing fixed sampling settings: temperature zero, thinking off, speculative decoding off.

**Acceptance:** dry-run prints every trial, selected example counts, resolved runtime settings, profiling mode, and expected output paths. It loads local metadata but does not download, launch native processes, or initialize W&B. Missing prepared data is reported as unresolved, not silently treated as an empty dataset.

## 4. Define identities and the audit trail before wiring inference

- [ ] Use an `experiment_id` for the command, a stable `config_id` from resolved inference settings/model identity, and a `trial_id` combining config ID and repetition. Do not include timestamps/output paths in the config hash.
- [ ] Make each `request_id` unique within the experiment: trial ID + dataset + example ID. Keep the original dataset/example IDs in separate fields.
- [ ] Use one event writer that appends `events.jsonl` and prints readable stage/progress messages. Record `stage`, `event`, IDs, `monotonic_ns`, and `wall_time_unix_ns`; include command/PID, elapsed time, or error where relevant.
- [ ] Add request start/first-text/end monotonic timestamps to prediction records, including a terminal timestamp/error for failed attempts. Preserve existing client timing definitions and aggregate formulas; keep absolute timestamps at full precision.
- [ ] Write predictions immediately after each request and flush. Do not hide raw text/finish reason when a truncation policy rejects a response. Write summaries atomically and preserve partial files on failure.

Target output layout:

```text
runs/example/
  manifest.json                 # Resolved config, ordered trials, identities, final status
  summary.json                  # Cross-trial comparison and repetition aggregates
  trials/<trial_id>/
    manifest.json               # Commands, PIDs, identities, boundaries, file checksums
    events.jsonl                # Execution history; also printed as readable progress
    native_server_config.json   # Exact config passed to the server
    predictions.jsonl           # All scored-dataset attempts, tagged by dataset
    telemetry.csv               # System/server samples with monotonic timestamps
    summary.json                # Per-dataset scores, timing, telemetry, trace checks
    server.log
    profiler.log
    perf.data                   # Required in full mode
    trace.perfetto-trace         # Required in full mode
```

W&B may add its own local directory. Avoid redundant CSV copies of these canonical records. Manifests hash data/log/trace artifacts, not themselves; record publication status separately from measurement status.

**Acceptance:** given a request ID, a programmer can locate its prediction, event history, dataset identity, runtime settings, and corresponding profile files without joining on filenames guessed from parameters.

## 5. Extract one working inference trial, without profiling first

- [ ] Move preparation/mapping logic into `data.py`; validate file hashes, required fields, and unique example IDs within each dataset. Save the selected IDs/counts so a prefix subset is explicit and reproducible.
- [ ] Move server helpers into `inference.py`. Keep private per-trial configs and deterministic flags. Probe the configured port and preserve the existing occupied-port failure behavior.
- [ ] Verify the registered alias points to the hashed model using supported runtime metadata/configuration. If the binding cannot be established, fail identity validation; a matching alias string is insufficient. Record requested backend separately from evidence of actual execution.
- [ ] Expose a simple `predict_one(pair, settings, server)` result. Keep existing prompt/SSE handling; separate it from file writing, aggregate scoring, and W&B calls.
- [ ] Warm up after server readiness and before dataset requests. Record warm-up boundaries/results in events, including failure; exclude warm-up from `predictions.jsonl` and scored request counts.
- [ ] Iterate datasets/examples explicitly in `run_trial()`, write each result, and continue after individual request errors while preserving them. An unusable server or failed warm-up aborts that trial. Always stop owned server processes and close logs.
- [ ] Remove benchmark-summary loading/gating from this path. Use fresh outputs only; do not resume or retry in version one.

**Acceptance:** one trial in profiling/W&B disabled mode performs only real translation requests plus warm-up. Its saved text matches the step 1 fixture, wrong-model startup fails, and a request error is retained and makes the final trial incomplete.

## 6. Score only the saved predictions

- [ ] Move existing scoring/aggregation functions to `metrics.py`. Have `score_predictions(selected_pairs, prediction_path, settings)` read saved records; validate IDs/counts against the selected examples.
- [ ] Preserve corpus chrF++ parameters: `char_order=6`, `word_order=2`, `beta=2`. Preserve domain scores and full-versus-partial semantics. Report requested, attempted, successful, failed/missing, and truncated counts per dataset.
- [ ] Preserve latency/TTFT distributions, optional latency-SLO goodput, and token-usage coverage. Keep unknown measurements null. Label client TTFT, approximate TPOT, successful-request throughput, and unavailable true token-level ITL accurately.
- [ ] Compute summaries after inference capture ends. Keep request-only metrics separate from startup/warm-up/shutdown timings and capture-wide device measurements.
- [ ] Aggregate repetitions only when all expected repeats for that config/dataset are complete. Do not average sentence scores to obtain corpus chrF++.

**Acceptance:** the fixed prediction fixture produces the same corpus/domain scores and aggregate formulas as the old evaluator. Missing rows cannot produce a full score. Both truncation policies are tested; accepted truncated outputs remain visibly counted.

Sentence-level chrF++ can be added later for ranking slow/poor translations. It is not required to validate the core corpus evaluation pipeline.

## 7. Capture the native execution with perf and Perfetto

**Read:** `cpu-inference-profiling/src/collector.py`, `gpu_profiling/profile_mesa.sh`, and `gpu_profiling/scheduling.cfg`. Reuse their relevant commands/options; do not import the synthetic FFI worker.

- [ ] Preflight the Linux tools, permissions, available events, symbol/build information, and trace-validation executable. Record the exact commands/tool versions and actionable errors. Do not change shared machine settings automatically.
- [ ] Implement a managed `capture()` context in `profiling.py`. Start Perfetto and system telemetry before native startup; confirm source readiness. Launch the server under perf recording so model loading and its worker threads/children are in scope. Record wrapper PID and actual native PID separately.
- [ ] Update the monitor to track the identified native server and descendants and add monotonic sample timestamps. Preserve system-wide CPU scope, approximate RSS semantics, and null power/energy without a configured meter. Surface sampler failures explicitly.
- [ ] For GPU configurations, launch the actual server in the instrumented Mesa/Vulkan environment and start required producers. For CPU configurations, require scheduler/process sources without requiring Mesa.
- [ ] Add a small request-span helper used directly around `predict_one()`: emit begin/end markers with the request ID and emit first-text timing from the SSE path. Use a supported trace marker mechanism selected and proven on the Pi; do not treat console messages alone as captured trace markers.
- [ ] Record explicit startup, warm-up, dataset, request, and shutdown boundaries. Align prediction/telemetry/perf/Perfetto timestamps using recorded clock information; verify mapping rather than assuming wall time equals a trace clock.
- [ ] Tie collection lifetime to the trial instead of a fixed 60-second capture. Plan buffer/streaming capacity for the selected workload, monitor premature profiler exits, and finalize after the server stops.
- [ ] On errors/interrupts, terminate owned server workers, finalize captures, close telemetry/logs, and preserve partial artifacts. Keep cleanup idempotent and never kill unrelated model servers.

**Acceptance:** a short Pi run shows the actual native server, warm-up, and every scored request in the capture. perf contains usable native stacks and relevant workers. Captures include server startup and shutdown boundaries; scoring/upload happen afterward.

CPU stack samples plus scheduling are the initial bottleneck evidence. Fine-grained engine prefill/decode ranges and additional `perf stat` counter sets remain follow-ups; client spans alone cannot supply engine phase attribution.

## 8. Make success mean the required work completed

- [ ] Validate traces after finalization using saved commands/check results. Verify request marker pairing/IDs, first/last boundaries, required process/thread and scheduling coverage, clock alignment, and loss/buffer-overrun diagnostics. Check required Mesa sources for GPU runs.
- [ ] Record `inference_complete`, `quality_complete`, and `profiling_complete` separately. In `none` mode profiling is `not_requested`, never implicitly complete. A passing trace check requires evidence; missing validation support is not a pass.
- [ ] Record requested versus observed backend evidence; fail full GPU profiling when the required GPU activity cannot be established. State gaps in native symbol resolution in the summary.
- [ ] Mark a trial failed for a required request error, disallowed truncation, identity mismatch, failed telemetry/profiler, or incomplete required capture. Preserve partial scores/profiles with the failure reason.
- [ ] Continue to the next independent trial after cleanup when possible. Mark unstarted trials if a global problem aborts the sweep. Return nonzero if any requested trial fails or remains unstarted.

**Acceptance:** deliberately kill a profiler, simulate a missing final request marker, and interrupt inference. Each case preserves evidence and reports failure instead of treating file existence or server exit as success.

## 9. Publish the same records to W&B

- [ ] Consolidate W&B code in `reporting.py`, imported lazily; disabled mode must work without the W&B package.
- [ ] Use one W&B run per trial with the experiment ID as its group and trial/config IDs in configuration. Publish saved per-dataset summaries and a typed request table with IDs, TTFT, latency, usage, and status.
- [ ] Attach the manifest and explicitly selected prediction/trace files as an artifact. Keep large files and text uploads controlled by config.
- [ ] Publish after local capture/scoring is finalized. Metrics are collected during inference; remote upload is outside the capture window. Defer live network logging so it cannot obscure inference measurements.
- [ ] Store W&B run/artifact references and publication status locally. An upload failure must be visible and make the command nonzero, while preserving the separate successful measurement status and reusable local results.

**Acceptance:** local summary values match W&B values by trial/dataset/request ID. Disabled/offline runs need no network. Simulated upload failure retains all inference evidence and records the publication failure explicitly.

## 10. Wire the final command and document the reader's path

- [ ] Keep the final `run_trial()` readable in this order; use `try/finally` or context managers around resource ownership, not hidden stage dispatch:

```text
write initial trial manifest
start capture (or explicitly select none)
  launch native server (under perf in full mode)
  verify readiness and served model
  identify native PID and attach telemetry
  warm up with labeled spans
  for each dataset:
    for each selected example:
      open request span → predict → close span → persist record
  stop native server
finalize capture and telemetry
score saved predictions
validate capture and required outputs
write local summary and finalized artifact manifest
publish to W&B if enabled
record publication outcome and return trial status
```

The failure path also finalizes available evidence and writes status; the happy path is not the only path that produces a summary.

- [ ] Update `README.md` with the six-module map, one small config, command, output layout, and the exact walkthrough below.

| To answer… | Follow this path |
| --- | --- |
| Which examples ran? | Experiment manifest → trial manifest → selected dataset/example IDs |
| What did the model receive/generate? | `inference.make_prompt()` + saved source/settings → prediction record |
| Where did this score come from? | Trial summary dataset entry → successful prediction IDs → `metrics.chrf_score()` |
| What occupied a slow request? | Prediction request ID/timestamps → trace request span → native PID/TIDs → perf stacks |
| Was warm-up excluded? | Warm-up events/spans → scored prediction counts and timing denominators |
| What reached W&B? | Publication references → trial ID → saved summary/request table/artifact |
| Why did a run fail? | Manifest final status → named validation result → event/log and partial records |

- [ ] Document the finished commands (examples below are targets until implemented):

```sh
python -m pipeline --config configs/translation_sweep.json --out runs/check --dry-run
python -m pipeline --config configs/translation_sweep.json --out runs/experiment
```

**Acceptance:** another programmer can follow one request from dataset row to prompt, prediction, score, profile, and W&B without reading the historical studies. No synthetic benchmark is needed to run the command.

## 11. Verify the migration, then retire duplicate entry points

- [ ] Run focused fixture checks for dataset mapping, SSE parsing, score equivalence, truncation, missing requests, and failure/cleanup. Adapt relevant tests from `sweep/test_per_config.py`; keep synthetic/resume tests with their legacy studies.
- [ ] Run a small CPU sweep on the Pi: two thread settings, ten examples per dataset, one warm-up per trial. Check IDs, counts, model identity, native stacks, marker alignment, capture coverage, and artifact hashes.
- [ ] Compare a matched unprofiled run with the full-profile run to report overhead. They are separate executions. Validate GPU profiling separately before advertising GPU support. Use separately labeled passes if tools interfere; do not claim simultaneous coverage in that case.
- [ ] Inspect callers such as `quantization/quick_eval.py`. Replace imports from executable scripts with the new public functions, then validate equivalent subset behavior before retiring the old API.
- [ ] Consolidate core requirements and make W&B optional. Keep platform/runtime prerequisites explicit and generated runs ignored.
- [ ] Only after acceptance, archive or retire obsolete translation entry points and duplicate collection code. Keep standalone synthetic/KV-cache/quantization studies and historical reproduction data/checksums intact. Do not reorganize those unrelated studies just to land this refactor.

**Finished when:** the single command runs the requested parameter sweep, performs labeled warm-up, saves every real translation attempt, scores those exact predictions, captures/validates the native inference, optionally publishes the same results, and returns a status supported by the saved evidence.
