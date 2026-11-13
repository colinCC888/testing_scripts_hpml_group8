# Translation evaluation and inference profiling

For portable machine paths/tools and W&B project/server selection, see [SETUP.md](SETUP.md). Use `--setup` to select a machine and `--wandb-url` to override the destination without changing experiment settings.

The `pipeline/` runner always profiles requests from the prepared translation datasets, and scores their saved predictions. Warm-up also uses prepared translation pairs and is labeled separately, excluded from scores. Optional `max_num_tokens` sweeps KV/context capacity on those same requests; `max_output_tokens` independently limits the generated translation. See [the local capacity sweep instructions](LOCAL_RUN.md#6-check-that-the-parameter-sweep-is-applied). Legacy fixed-token benchmark studies described below are not part of this profiling path.

> **New runner:** use `python -m pipeline` with [`configs/translation_local.json`](configs/translation_local.json) for a local macOS run. See [LOCAL_RUN.md](LOCAL_RUN.md) for setup and the checks to run yourself. Local mode writes client spans viewable in Perfetto; it does not capture native stacks or GPU events. Linux full mode manages perf and tracebox. The new runner has not been executed or tested after these changes, at the user's request. The remaining overview below describes the original `sweep/` workflow and independent studies.

This repository is a collection of LiteRT-LM experiments, primarily for Gemma on a Raspberry Pi 5. Its most integrated entry point is [`sweep/run_all.py`](sweep/run_all.py): it runs synthetic benchmarks, evaluates real translations with **chrF++**, collects device telemetry, and logs results to **Weights & Biases (W&B)**.

**The translation pipeline does not currently run `perf` or Perfetto.** CPU phase profiling and Mesa GPU tracing are separate workflows. The repository therefore has much of the necessary machinery, but does not yet provide one command that scores translations and traces the entire inference pipeline on those same requests.

This README describes the checked-in implementation and a proposed refactoring direction. The proposed components below do not exist yet.

## Repository map

| Location | Responsibility | Relationship to translation evaluation |
| --- | --- | --- |
| [`sweep/`](sweep/) | Dataset preparation, native synthetic benchmarks, HTTP translation evaluation, device monitoring, W&B orchestration | Main integration point |
| [`cpu-inference-profiling/`](cpu-inference-profiling/README.md) | Reproducible CPU study: native timings, phase-controlled PMU counters, stack samples, scheduling, reports | Separate synthetic workload; does not consume translation predictions or scores |
| [`cpu-profiling-wandb-logging/`](cpu-profiling-wandb-logging/README.md) | Illustrative post-hoc upload of existing CPU summary CSVs and a figure; includes a copy of collection code | Separate W&B example; not called by `run_all.py` |
| [`W&B_CPU_Profiling/`](W&B_CPU_Profiling/) | Archived CPU study data, tables, traces, and checksums | Stored evidence, not an executable pipeline |
| [`gpu_profiling/`](gpu_profiling/) | Mesa/tracebox wrapper, scheduling config, and a saved Perfetto trace | Can wrap a command, but no built-in chrF++ or W&B integration |
| [`quantization/`](quantization/README.md) | Export/quantize model variants; `quick_eval.py` reuses the translation evaluator | Small-subset quality evaluation by registered model alias; no integrated profiling or W&B upload |
| [`kv-cache-study/`](kv-cache-study/) | Native KV-cache capacity benchmark sweep, analysis, and reports | Separate synthetic study; no translation accuracy measurement |
| [`INSTALL.md`](INSTALL.md), [`requirements.txt`](requirements.txt) | Initial runtime setup notes and `litert-lm` dependency | Not a complete environment for every study; subfolders have additional requirements |

Within `sweep/`, start with these files:

- [`run_all.py`](sweep/run_all.py): experiment configuration, provenance, server lifecycle, result joins, W&B.
- [`prepare_datasets.py`](sweep/prepare_datasets.py): official datasets → normalized JSONL and checksummed manifest.
- [`sweep.py`](sweep/sweep.py): configuration grid → native `litert lm benchmark` processes → timing CSVs.
- [`evaluate_translations.py`](sweep/evaluate_translations.py): prompts → streamed HTTP requests → predictions → corpus scores.
- [`device_monitor.py`](sweep/device_monitor.py): background device/server telemetry during each evaluation pass.
- `sweep_orig.py`: alternate/older sweep implementation; `run_all.py` explicitly invokes `sweep.py`.
- `test_per_config.py`: tests for the per-configuration evaluation machinery.

## Current data flow

```mermaid
flowchart TD
    HF[Official dataset repositories] --> P[prepare_datasets.py]
    P --> D[Prepared JSONL + manifest with revisions and hashes]
    M[External .litertlm model] --> R[run_all.py]
    D --> R
    R --> B[sweep.py: native synthetic benchmark]
    B --> BC[benchmark/sweep_summary.csv]
    R --> S[Managed native server per configuration]
    D --> E[evaluate_translations.evaluate]
    E -->|prompt / HTTP SSE| S
    S -->|streamed translation + optional usage| E
    E --> PR[predictions.jsonl]
    PR --> Q[aggregate: corpus chrF++ + latency statistics]
    S -. server PID .-> T[DeviceMonitor]
    T --> TS[device_samples.csv + device_summary.json]
    Q --> J[Join by configuration / dataset / repetition]
    TS --> J
    BC --> J
    J --> C[Local quality CSVs]
    J --> W[W&B tables + scalar logs + summary]
    PR -. optional artifact upload .-> W
```

### 1. Prepare and identify inputs

`prepare()` downloads IWSLT2017 Chinese → English (test split by default) and WMT24++ English → Simplified Chinese. WMT rows flagged as bad sources are excluded by default; blank source/reference pairs are dropped. JSONL records carry `id`, `dataset`, `split`, `direction`, `source`, `reference`, and `domain`, plus available WMT metadata.

`manifest.json` records dataset revisions, source filenames, saved counts, output paths, and SHA-256 hashes. `run_all.py` verifies the prepared file hashes and hashes the model once. It writes `experiment_config.json` with model identity, dataset manifest, configuration grid, runtime information, and settings. Existing output settings are checked for conflicts before reuse.

### 2. Benchmark synthetic workloads

`build_configs()` creates grid or one-factor-at-a-time configurations. IDs look like `cpu_p128_d256_t4`: backend, synthetic prefill count, decode limit, and CPU threads. GPU kernel thread counts are not swept.

`sweep.py` invokes the native benchmark CLI for each configuration and repetition. It saves individual logs/results and configuration summaries, then emits `benchmark/sweep_summary.csv`.

These are **synthetic token workloads**. Their prefill/decode rates and engine timing are not measurements of the real translation sentences. Changing `prefill_tokens` does not truncate or change translation prompts; configurations differing only in synthetic prefill still repeat the same translation workload.

### 3. Run actual translation inference

For each successful benchmark configuration, `run_all.py` writes a private server config, starts `litert lm serve --config ...`, waits for `/v1/models`, selects a registered model ID, and performs excluded warm-up requests. It stops the server in a `finally` block after that configuration.

The server config declares backend, CPU threads, temperature zero, thinking off, and speculative decoding off. `profile.json` explicitly says `backend_verified_by_profiler: false`: requested settings alone do not prove which delegate executed.

For each dataset/repetition, `evaluate()`:

1. Loads the selected JSONL rows and checks evaluation settings for compatible reuse.
2. Builds a translation-only prompt with `make_prompt()`.
3. Calls `/v1/chat/completions` with streaming enabled and `max_tokens` equal to the configuration's decode limit.
4. Collects SSE text, first-text latency, total request duration, finish reason, and token usage when supplied.
5. Appends and flushes a success/error record to `predictions.jsonl`. Successful IDs are reused on subsequent calls; errors can be retried.
6. Computes the aggregate and writes `summary.json`.

Python orchestrates this path; the native server performs model inference. **The `--model` file is hashed and benchmarked, but is not passed as a file path to the server launch.** The served model comes from the native model registry. A trustworthy run must verify that the registered `--model-id` resolves to the same file being benchmarked; the current runner does not establish that mapping.

### 4. Calculate translation quality and performance

`chrf_score()` uses SacreBLEU `CHRF(char_order=6, word_order=2, beta=2)`, i.e. **chrF++**. It calculates a corpus score from predictions and references, plus complete-domain corpus scores. It does not currently save a score for each sentence.

`aggregate()` publishes `chrfpp` only when every selected example succeeds; otherwise it publishes `chrfpp_partial` for the successful subset. `--eval-limit` makes completeness refer to that selected subset, not the whole official dataset.

Important measurement boundaries:

- Client TTFT ends at the first nonempty SSE text chunk; it includes client/transport/server overhead and is not engine-only TTFT.
- Stream chunks are not guaranteed to equal tokens. True token-level inter-token latency is unavailable.
- Approximate time per output token depends on server-provided completion-token counts. Token throughput is only reported with complete usage coverage among successful requests.
- Request throughput uses summed successful request durations, rather than the entire experiment wall time. Optional latency-SLO goodput includes attempted error durations when every selected request was attempted; it has no translation-quality threshold.
- `run_all.py` passes `allow_truncation=True`. A response ending with `finish_reason=length` can be successful and contribute to a complete score. Inspect `truncated_outputs`; completeness does not guarantee adequate output limits or good quality. The standalone evaluator defaults to rejecting truncation.

### 5. Collect telemetry and join results

`DeviceMonitor` surrounds each dataset/repetition evaluation, after warm-up. It samples system CPU/RAM, temperature, frequency, server-process-tree RSS, and optional externally measured power. It writes `device_samples.csv` and `device_summary.json`; it does not collect call stacks, PMU counters, or GPU utilization. This interval also includes evaluator bookkeeping and final scoring, not just server compute.

`flatten_row()` joins telemetry and quality for a configuration/dataset/repetition. The runner later attaches synthetic benchmark metrics using the configuration ID and writes:

- `quality_per_configuration.csv`: one wide row per configuration/dataset/repetition.
- `quality_by_config_dataset.csv`: chrF++ mean, standard deviation, minimum, and maximum, defined only when all expected repetitions complete successfully.

Power and energy stay null without the configured meter. Sampled energy covers the monitor's recorded sample interval, not automatically every startup/request/shutdown operation.

## What gets sent to Weights & Biases

There are two independent logging paths. W&B stores results; it does not execute the inference itself.

### Integrated translation runner

`run_all.py` calls `wandb.init()` with project (default `hpml-gemma-translation`), optional entity, run name, provenance as `config`, output directory, and mode. The default is **offline**.

| W&B operation | Contents |
| --- | --- |
| Run configuration | Model hash/path, dataset manifest, grid, runtime/hardware details, declared inference settings |
| `run.log()` table `benchmark/sweep_all_configs` | Synthetic `sweep_summary.csv` rows, converted to typed values |
| `run.log()` scalars | `config/<config_id>/<dataset>/chrFpp_rep_<n>` and `evaluation/finished_evaluations` |
| Table `evaluation/per_configuration_scores` | Joined quality, telemetry, and synthetic metrics |
| Table `evaluation/config_dataset_quality_summary` | Quality aggregates across repetitions |
| `run.summary` | Expected and completed evaluation counts, and `all_complete` |
| Optional `run.log_artifact()` | Per-pass `translation-predictions` artifact containing `predictions.jsonl`, enabled by `--upload-predictions` |

Raw device samples, server logs, CPU `perf.data`, and Perfetto traces are **not explicitly uploaded as artifacts by this runner**. Local files remain the detailed audit trail. Prediction artifacts include source/reference text as well as generated translations.

`evaluate()` also supports a `wandb_run` argument for progress, dataset metrics, and domain scores. **`run_all.py` does not pass that argument**; its own logging calls provide the integrated run's metrics. Calling the standalone evaluator likewise does not initialize W&B.

- `--wandb-mode online`: SDK sends logs to the configured W&B service using the environment's authentication/settings.
- `--wandb-mode offline`: SDK records locally under the output's W&B directory; upload later with `wandb sync <offline-run-directory>`.
- `--wandb-mode disabled`: disables W&B logging; local experiment outputs are still written. The current script still imports the W&B package.

### Post-hoc CPU summary example

[`logging_example.py`](cpu-profiling-wandb-logging/logging_example.py) reads `example_data/timing_summary.csv`, `pmu_summary.csv`, and `thread_scaling.png`. Its default `--mode dry-run` only validates files. Offline/online modes initialize a separate run and log two tables, one image, selected numeric summary values, and a `dataset` artifact containing those three input files.

This is an illustrative importer of existing measurements, not proof of the original historical upload procedure. Online mode requires `WANDB_BASE_URL`; see its folder README for the target service. It does not launch the CPU collector or translation evaluation.

## How profiling currently connects—and where it stops

### CPU profiling

[`run_experiment.py`](cpu-inference-profiling/scripts/run_experiment.py) loads `configs/pi5.json`, records configuration/source identity, and dispatches to [`collector.py`](cpu-inference-profiling/src/collector.py). Collection requires Linux and external model/runtime/perf prerequisites.

The collector has two related workload paths: native CLI timing trials, and a Python LiteRT-LM/FFI worker exposing explicit synthetic prefill/decode calls. The worker emits `HPML_MARK` phase events. Controlled `perf stat` and `perf record` trials use FIFO enable/disable acknowledgements to measure selected phases after warm-up. Stack recording uses user-space cycles, DWARF call graphs, monotonic timestamps, and context-switch records.

[`analyze_cpu.py`](cpu-inference-profiling/src/analyze_cpu.py) reads those raw records and generates tables, figures, a flamegraph, and `CPU_Utilization_Trace.json` / `CPU_Scheduler_Trace.json`. These are Chrome trace-event JSON files viewable in Perfetto. They are derived from the CPU study's telemetry/markers/perf records, rather than a native Perfetto capture of the translation server.

There is **no call from the translation runner to this collector**, no shared request ID, and no chrF++ score in its records. Matching model/thread/token labels across studies does not mean they measured the same inference requests.

### GPU / Perfetto profiling

[`profile_mesa.sh`](gpu_profiling/profile_mesa.sh) generates its own trace config, starts tracebox with scheduler/frequency/process sources, optionally starts Mesa V3D counters, and executes the supplied command via `meson devenv` with `MESA_GPU_TRACES=perfetto`. It requires `TRACEBOX`, an instrumented `MESA_BUILD`, and sudo access. Its generated config is separate from the checked-in `scheduling.cfg`.

The default trace duration is 60 seconds with a 64 MiB DISCARD buffer. A longer workload can outlive the capture, and buffer exhaustion can discard later data. The script preserves the application exit status, but does not validate full trace coverage, expected GPU events, or trace loss. It runs no `perf record`, calculates no translation scores, and uploads nothing to W&B.

Wrapping the translation runner would be an integration experiment, not an existing guarantee of complete coverage: trace duration, server descendants, inherited Mesa/Vulkan settings, actual delegate use, and cleanup all need verification.

## Running the existing integrated path

From the repository root, install `sweep/requirements.txt` into your environment. The target device also needs the native `litert lm` runtime, a registered model, and a server build advertising `--config`. Match the registered alias to the model file yourself. These commands are examples for the target Linux environment, not a claim that inference has been validated on this checkout.

A small single-configuration run on the existing prepared/runtime setup:

```sh
python3 sweep/run_all.py --prepare --model /absolute/path/model.litertlm --model-id YOUR_REGISTERED_ALIAS --backend cpu --prefill-tokens 128 --decode-tokens 256 --cpu-thread-count 4 --runs 1 --eval-limit 10 --out results/translation-smoke --wandb-mode offline
```

This performs one synthetic configuration and a ten-example prefix of each dataset. It collects telemetry and scores, **without perf/Perfetto**. Use a new output directory for independent runs. For a full selected-dataset evaluation, set `--eval-limit 0`; increase benchmark/evaluation repetitions as needed. Changing quality-relevant settings requires a fresh output directory.

Preview the plan without loading a model, downloading datasets, or initializing W&B:

```sh
python3 sweep/run_all.py --dry-run --backend cpu --prefill-tokens 128 --decode-tokens 256 --cpu-thread-count 4 --runs 1 --eval-limit 10
```

Avoid starting with the defaults unintentionally: the default CPU grid has 6 prefill counts × 4 decode limits × 4 thread counts = 96 configurations, each evaluating both complete prepared datasets.

`--skip-sweep` still requires compatible benchmark summaries in the output folder; missing/failed benchmark configurations are not evaluated. `--resume` forwards reuse to the synthetic sweep; the evaluator independently reuses successful predictions whenever compatible files already exist.

Inspect `status.json`, per-pass `summary.json`, truncation counts, aggregate completeness, and raw files. The runner catches configuration errors and continues, so a zero process exit code or a configuration's `status=ok` does not prove every translation succeeded. W&B's `all_complete` is a completeness indicator, not a quality or trace-coverage guarantee.

## Proposed refactor toward one trustworthy command

Build around the real translation path in `sweep/run_all.py`, while retaining synthetic benchmarks as a distinct optional study. Move reusable logic into an importable package; `quantization/quick_eval.py` currently reaches into `sweep/` via `sys.path`, and the W&B example contains a second copy of the CPU collection code.

A possible package boundary:

```text
translation_bench/
  cli.py          # One configuration-driven entry point
  config.py       # Validated experiment schema and stable identities
  datasets.py     # Preparation, revisions, manifests, selected examples
  runtime.py      # Model identity, server lifecycle, streaming requests
  evaluation.py   # Predictions, sentence/corpus quality, completeness
  telemetry.py    # Device and process measurements
  profiling.py    # perf and Perfetto lifecycle, coverage and loss checks
  storage.py      # Event records, atomic summaries, resume rules
  reporting.py    # Local reports and W&B logging/artifacts
```

Priorities for making that command trustworthy:

1. **Establish one identity chain.** Carry `experiment_id`, `config_id`, dataset revision/hash, repetition, and `request_id` through requests, predictions, telemetry windows, trace markers, and W&B rows. Verify the served model alias against the model file/hash. Save source identity and tool versions with a schema version.
2. **Profile the scored inference.** Start profiling before server startup if loading is in scope; capture warm-up with explicit labels, then the actual requests, and stop only after the chosen inference/shutdown boundary. Capture the native server's workers/descendants as well as the client. Keep scoring and upload separately labeled so their costs can be distinguished from inference.
3. **Correlate quality with time.** Preserve predictions and references, add sentence-level chrF++ for diagnostic joins, and keep corpus chrF++ as its own metric: averaging sentence scores is not corpus scoring. Record request start/first text/end and common-clock synchronization. Engine-side prefill/decode instrumentation is needed for true phase attribution; client timing alone cannot supply it.
4. **Make profilers managed resources.** Provide separate `perf stat`, `perf record`, and Perfetto backends with readiness checks, reliable finalization on failures, trace loss/coverage checks, and verified symbols/backend activity. Plan sufficiently large buffers or streaming capture. Measure profiler overhead against an equivalent unprofiled run; use separate matched passes if simultaneous profilers interfere.
5. **Persist locally before publishing.** Produce a manifest linking predictions, events, raw telemetry, counter outputs, `perf.data`, Perfetto capture, and derived reports by checksum. Upload the same manifest and explicitly selected files as W&B artifacts. Keep optional network upload outside the measurement window.
6. **Enforce a final validation gate.** Fail with a nonzero exit status for missing requests, disallowed truncation, model mismatch, profiler failure, incomplete trace coverage, or missing required artifacts. Define quality thresholds explicitly if quality-based goodput or acceptance is wanted. Keep partial results with clear failure status.
7. **Make reuse measurable.** Reused predictions must reference their original trace, or trigger a fresh measured pass; a new trace around cached predictions is not a trace of those historical requests. Freeze all measurement-relevant settings and avoid duplicate uploads on resume.

The intended future interface could be `python -m translation_bench run --config configs/translation_profile.yaml`. That command and config are **a design target**, not implemented functionality. Its output should answer: which model generated each translation, how that translation scored, which native work occupied its request window, and whether the measurements are complete enough to trust.
