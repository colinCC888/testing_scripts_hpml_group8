# LiteRT-LM translation benchmark on Raspberry Pi 5

`python -m pipeline` runs Gemma (LiteRT-LM) on prepared zh↔en translation sets
(IWSLT 2017, WMT24++) for every model alias in a config and logs to W&B:

- **Quality vs. speed plots**: chrF++ against median TTFT, and chrF++ against
  estimated decode tokens/s, to compare models and backends.
- **TTFT and latency** per request, with p50/p90/p95/p99 per trial.
- **GPU profiling** (GPU aliases): a Perfetto trace of V3D compute jobs, DRM
  scheduler events and server CPU callstacks, plus GPU busy % per request,
  split into prefill (before first text) and decode.
- Pi telemetry: temperature, CPU %, server RSS, throttling.

CPU and GPU aliases are measured the same way, so they compare directly.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU tracing you also need Perfetto's `tracebox` and `trace_processor_shell`.
The configs point at `~/.local/share/perfetto/prebuilts/`. The pipeline also
looks there for `trace_processor_shell-*` when it is not on `PATH`.

Download a model (stored under `~/.litert-lm/models/<id>/model.litertlm`):

```bash
litert-lm import --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm \
  gemma-4-E2B-it.litertlm gemma-4-E2B-it.litertlm
```

## Run

```bash
source .venv/bin/activate
python -m pipeline --config configs/pi/pi-smoke.json --login        # once: W&B credentials

python -m pipeline --config configs/pi/pi-quantized-comparison.json --out runs/preview --dry-run

sudo -v    # GPU tracing runs tracebox through `sudo -n`; everything else runs as you
python -m pipeline --config configs/pi/pi-quantized-comparison.json --out runs/quant-$(date +%Y%m%d-%H%M%S)
```

| Config | What it runs |
| --- | --- |
| `configs/pi/pi-smoke.json` | 1 CPU alias, 1 IWSLT example. Checks setup and W&B. |
| `configs/pi/pi-gpu-profiling.example.json` | 1 baseline alias, 1 example per dataset. Its backend is `cpu`; change it to `gpu` for a GPU trace. |
| `configs/pi/pi-quantized-comparison.json` | 6 models × {cpu, gpu}, 4 examples per dataset. |

`--out` must be a new or empty directory. Datasets are downloaded and prepared
into `data/prepared/` on first use (`data.prepare_if_missing`).

## Config

Each entry under `models` is one trial (per repetition):

```json
"gpu-dyn-w8": {
  "id": "mine_gemma4_e2b_dyn_w8",
  "path": "~/.litert-lm/models/mine_gemma4_e2b_dyn_w8/model.litertlm",
  "backend": "gpu", "cpu_threads": 4,
  "max_num_tokens": 4096, "max_output_tokens": 256,
  "dtype_quantization": "optional label",
  "engine": {"command": ["../../.venv/bin/litert-lm", "serve", "--host", "127.0.0.1", "--port", "9379"]}
}
```

To sweep a setting (threads, `max_num_tokens`, model), add one alias per value.
Relative paths resolve against the config file's directory.

| Key | Meaning |
| --- | --- |
| `data.datasets`, `data.limit_per_dataset` | Which sets, and the first N examples of each (0 = all). |
| `repetitions`, `warmup_requests`, `trial_order_seed` | Trials per alias, unscored warm-ups, optional shuffled order. |
| `profiling.mode` | `trace` (default) or `full`: trace GPU aliases. `local` or `none`: no trace. |
| `profiling.tracebox`, `profiling.trace_processor` | Perfetto binaries. |
| `wandb.mode`, `wandb.url` | `online`, `offline` or `disabled`, and a W&B project URL. |

Older keys that no longer do anything are still accepted, so existing configs load
unchanged: `batch_size` (must be 1), `profiling.gpu_vendor`, `wandb.include_*` and
`wandb.upload_gpu_traces`.

## What you get

**W&B**: one run per trial, named `<alias>-r<repetition>`, plus one `sweep-overview`
run, all grouped by experiment.

- **`sweep-overview`**:
  - `quality` section: two labelled figures in the same style, one point per alias,
    shown side by side. `quality_vs_ttft` plots chrF++ against median TTFT, and
    `quality_vs_decode` plots chrF++ against estimated decode tokens/s. Both are also
    saved as PNGs in `runs/<name>/`.
  - `tables/trials`: alias, backend, chrF++, TTFT, decode tok/s and GPU busy % per trial.

  To compare across experiments, add a workspace scatter panel with y = `chrfpp` and
  x = `ttft_ms_median` or `estimated_decode_tok_s`. Every trial run has all three.

In each trial run:

- **Config**: alias, model, backend, threads, token limits, quantization label.
- **Per request** (x = `request/index`): `ttft_ms`, `latency_s`, `tpot_ms`,
  `completion_tokens`, `gpu_busy_pct`, `gpu_prefill_busy_pct`, `gpu_decode_busy_pct`, `gpu_jobs`.
- **Summary**:
  - `chrfpp`, `estimated_decode_tok_s` (and per dataset), `ttft_ms_p50`/`p95`/`p99`, `latency_s_*`.
  - `telemetry/*`, `gpu/*` (trace status, busy %, V3D job counts, attribution).
- **Artifact**: `perfetto-<alias>` holds the trace; open it at <https://ui.perfetto.dev>.

**Disk**: `runs/<name>/manifest.json`, and per trial `runs/<name>/trials/<trial_id>/`:

| File | Contents |
| --- | --- |
| `predictions.jsonl` | Every scored request: output, timings, tokens, status. |
| `summary.json` | `scores` (trial chrF++, per dataset, overall timing), `profiling` (trace checks, per-request GPU busy), `telemetry`. |
| `events.jsonl`, `server.log` | Trial event log and LiteRT-LM output. |
| `telemetry.csv` | Telemetry samples. |
| `trace.perfetto-trace`, `perfetto.cfg`, `profiler.log` | GPU trials only. |

## Reading the measurements

- **TTFT** is client-side: request start → first non-empty streamed text.
  `ttft_ms_median` (used in `quality_vs_ttft`) is the mean of the per-dataset
  medians. `ttft_ms_p50`/`p95`/`p99` pool all requests.
- **chrF++** (`chrfpp`) for a trial is the mean of the per-dataset corpus chrF++
  scores, so each translation direction counts equally. It is empty unless every
  selected translation succeeded, because a partial set is not comparable.
- **Estimated decode tok/s** is 1 / TPOT per request, with TPOT = (latency − TTFT) /
  (completion tokens − 1). Each dataset takes the median over its requests, each trial
  the mean over datasets.
- Both quality figures use only complete trials. Each alias's speed value is the
  median over its repetitions, and its chrF++ the mean.
- Requests run one at a time, so TTFT is measured with a single request in flight.
- **GPU busy %** is the share of a window during which a V3D compute job was in
  flight (`v3d_submit_csd` → `v3d_csd_irq`). That includes job setup, so it is
  an upper bound on shader time. `gpu/gpu_job_pairing` says whether jobs were
  paired by sequence number or by adjacent events.
- The **trace never fails a trial**. Check `gpu/trace_status`:
  - `complete`: the trace was captured and analysed.
  - `captured_unvalidated`: no `trace_processor_shell`, so the trace was not analysed.
  - `skipped`: tracing was unavailable; the reason is in the trial `warnings`.
  - `failed`: checks failed, for example no V3D jobs were seen. That usually
    means LiteRT-LM fell back to the CPU.
- GPU trials always run with `V3D_WEBGPU_OVERRIDE=1` and the Broadcom Vulkan
  driver, unless you set `VK_DRIVER_FILES`. Without them LiteRT-LM uses a
  software Vulkan path.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Root tracefs access unavailable` | Run `sudo -v` right before the run. |
| `Port 9379 already occupied` | Stop the other server: `pkill -f "litert-lm serve"`. |
| `gpu/trace_status = failed`, no V3D jobs | Check `server.log` for the backend actually used. |
| Trace without request markers (`clock_mapping = primary_trace_clock_monotonic`) | `/sys/kernel/tracing/trace_marker` is not writable by you. GPU busy % still uses the monotonic trace clock. |

## Tests

```bash
python -B -m unittest discover -s pipeline -t .
```
