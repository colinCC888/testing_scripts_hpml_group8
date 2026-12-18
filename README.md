# Translation evaluation and inference profiling

A practical guide from a fresh environment to scored translations, interpretable measurements, parameter sweeps, and Weights & Biases (W&B) results.

The current entry point is **`python -m pipeline`**, run from this repository's root. Python manages a native LiteRT-LM server, sends real translation requests, saves predictions, scores them with chrF++, collects telemetry, and optionally publishes results.

**Start with CPU, two examples per dataset, local profiling, and disabled W&B.** A smoke experiment with those settings completed in WSL2 on this checkout. This validates that environment's local inference/scoring path; it does not establish full native profiler coverage, GPU execution, or successful online publication.

**Final report reproduction on Raspberry Pi 5.** See the
[speculative decoding guide](speculative_decoding/README.md) for the official
baseline, Q3 comparison, XNNPACK build, five-arm ablation and offline checks.
The [paired translation context study](kv-cache-study/translation/README.md)
is separate from the synthetic capacity screen.

## Contents

- [1. Workflow and terminology](#1-workflow-and-terminology)
- [2. Install the environment](#2-install-the-environment)
- [3. Download and register a model](#3-download-and-register-a-model)
- [4. Configure the experiment](#4-configure-the-experiment)
- [5. Prepare and understand the data](#5-prepare-and-understand-the-data)
- [6. Preview and run](#6-preview-and-run)
- [7. Read the output folders](#7-read-the-output-folders)
- [8. Interpret measurements](#8-interpret-measurements)
- [9. W&B logging](#9-wb-logging)
- [10. Larger experiments and sweeps](#10-larger-experiments-and-sweeps)
- [11. Native profiling](#11-native-profiling)
- [12. Troubleshooting](#12-troubleshooting)
- [13. Repository map and tests](#13-repository-map-and-tests)

## 1. Workflow and terminology

```text
Model file + registered model ID + experiment configuration
                          +
Official datasets -> prepared JSONL + checksummed manifest
                          |
                          v
For each configuration and repetition:
  start capture/telemetry -> start server -> check model ID
  -> warm-up -> translate examples -> save predictions
  -> stop server/capture -> score predictions -> save summaries
                          |
                          v
Experiment summary -> optional W&B publication
```

| Term | Meaning |
| --- | --- |
| Experiment | One pipeline invocation and its output directory. |
| Configuration | A combination of backend, threads, output limit, and context capacity. |
| Trial | One configuration at one repetition, with its own server lifecycle. |
| Example | Source text and its reference translation. |
| Prediction | Generated translation, request status, identifiers, and measurements. |
| Warm-up | A separately labeled translation request excluded from scored predictions. |
| Manifest | Configuration, provenance, status, and checksums linking the evidence. |

The native server runs inference. W&B stores results; it does not execute the model.

## 2. Install the environment

### Choose the platform

| Platform | Use |
| --- | --- |
| Windows + WSL2/Ubuntu | Recommended Windows workflow; follow the Bash commands below. |
| Native Linux / Raspberry Pi | Same local workflow; use the actual target for hardware studies. |
| macOS | Local workflow with a compatible runtime; additional checks in [LOCAL_RUN.md](LOCAL_RUN.md). |
| Native Windows PowerShell | Previews and the archived W&B importer; use WSL for managed pipeline inference. |

LiteRT-LM itself supports Windows. This repository's server cleanup uses Unix process groups, which prevents the complete pipeline from running unchanged in native Windows. WSL measurements describe your WSL/host environment, not Pi performance.

If WSL is not installed, run in administrator PowerShell:

```powershell
wsl --install -d Ubuntu
```

Finish Ubuntu setup and restart Windows if requested. Open Ubuntu. All subsequent `bash` commands run inside that environment.

### Enter the repository and create a virtual environment

For the development workspace:

```bash
cd /mnt/c/Users/colin/Desktop/fa2026/hpml_proj/testing_scripts_hpml_group8
```

Use your checkout's path if different. Your current directory must contain `pipeline/`, `configs/`, and `requirements.txt`.

Python 3.12 was used in the successful WSL experiment. On Ubuntu with Python 3.12 available:

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv curl
python3.12 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use a supported Python version with compatible dependency wheels for your OS/architecture. Root requirements install the native CLI, preparation/scoring/telemetry dependencies, and W&B. Model weights and external Linux profiler executables are separate.

Verify:

```bash
python --version
command -v python
command -v litert-lm
litert-lm --help
litert-lm serve --help
```

The runtime must support `serve --config`, `/v1/models`, and streaming `/v1/chat/completions`. For the pip-installed CLI use **`litert-lm`**, not the older `litert lm` spelling.

Reactivate with `source .venv-wsl/bin/activate` in new terminals. An existing working WSL `.env` is fine too. Do not reuse a Windows virtual environment inside WSL: Windows and Linux installations are separate.

For orchestration only, `pipeline/requirements.txt` omits the native CLI and W&B. Use root requirements for this guide. Dependencies are not fully pinned; after a successful setup, save versions with `python -m pip freeze > environment-tested.txt`.

## 3. Download and register a model

### Download and import Gemma 4 E2B

```bash
litert-lm import \
  --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm \
  gemma-4-E2B-it.litertlm \
  gemma4-e2b
litert-lm list
```

This downloads weights and registers the explicit ID `gemma4-e2b`. If you already have the file, use the local import instead:

```bash
litert-lm import /absolute/path/to/gemma-4-E2B-it.litertlm gemma4-e2b
```

If that ID already exists, inspect and reuse the correct entry. Existing installations may use `gemma-4-E2B-it.litertlm` as the ID; either works when used consistently. See Google's [model management guide](https://developers.google.com/edge/litert-lm/cli/model_management).

### Test the model independently

```bash
litert-lm run gemma4-e2b --backend=cpu --prompt="Translate to English: ??????"
```

A generated translation confirms basic loading/inference. Alternatively, Google's [usage guide](https://developers.google.com/edge/litert-lm/cli/usage) documents automatic download on first run:

```bash
litert-lm run \
  --from-huggingface-repo=litert-community/gemma-4-E2B-it-litert-lm \
  gemma-4-E2B-it.litertlm --backend=cpu --prompt="Hello!"
```

Explicit import makes the server ID easier to control.

### Locate the weights and confirm the server ID

```bash
find "$HOME/.litert-lm" -name '*.litertlm' -print
```

A path seen in the working setup was:

```text
/home/colin/.litert-lm/cache/huggingface/litert-community/gemma-4-E2B-it-litert-lm/gemma-4-E2B-it.litertlm
```

Use the actual path on your machine. The pipeline hashes `model.path` but sends `model.id` to the server. Confirm the registered ID uses that same file; the two fields do not automatically establish a binding.

Start a temporary server in terminal A:

```bash
litert-lm serve --host 127.0.0.1 --port 9379
```

In terminal B:

```bash
curl -s http://127.0.0.1:9379/v1/models | python -m json.tool
```

Use the exact desired `data[].id`, including any filename extension. Stop the temporary server with Ctrl-C before running the pipeline, which starts its own server on that port.

## 4. Configure the experiment

Create a personal, Git-ignored copy:

```bash
cp configs/translation_local.json configs/local-wsl.json
```

Use this configuration, replacing `model.path` and confirming `model.id`. The example assumes the explicit alias imported above:

```json
{
  "model": {
    "path": "/home/YOUR_USER/.litert-lm/cache/huggingface/litert-community/gemma-4-E2B-it-litert-lm/gemma-4-E2B-it.litertlm",
    "id": "gemma4-e2b",
    "verify_loaded_file": false
  },
  "server_command": ["litert-lm", "serve", "--host", "127.0.0.1", "--port", "9379"],
  "server_url": "http://127.0.0.1:9379",
  "data": {
    "directory": "../data/prepared",
    "prepare_if_missing": true,
    "datasets": ["iwslt2017", "wmt24pp"],
    "limit_per_dataset": 2
  },
  "configurations": [
    {"backend": "cpu", "cpu_threads": 4, "max_output_tokens": 256, "max_num_tokens": 4096}
  ],
  "repetitions": 1,
  "warmup_requests": 1,
  "request_timeout_seconds": 300,
  "allow_truncation": false,
  "telemetry_interval_seconds": 1,
  "profiling": {"mode": "local"},
  "wandb": {"mode": "disabled", "project": "hpml-gemma-translation"}
}
```

JSON requires double-quoted keys, no `//` comments, and no trailing commas. Validate it:

```bash
python -m json.tool configs/local-wsl.json > /dev/null
```

| Setting | Meaning |
| --- | --- |
| `model.path` | Existing weights file, hashed for provenance. |
| `model.id` | Exact registered ID exposed by `/v1/models`. |
| `verify_loaded_file` | True requires evidence of that file in the server process tree's mappings/open files. False explicitly records unverified identity. |
| `server_command` / `server_url` | Managed command and matching local endpoint. The runner appends its private `--config`. |
| `limit_per_dataset` | First N prepared examples per dataset, deterministically selected; 0 means all. |
| `cpu_threads` | Requested native CPU threads. Generated config shows intent, not independent execution proof. |
| `max_output_tokens` | Translation output limit, sent as HTTP `max_tokens`. |
| `max_num_tokens` | Optional context capacity including formatted input and output. Omit/set null to retain runtime/default capacity. |
| `hardware.cpu_model` / `hardware.gpu_model` | Optional exact hardware names for comparison reports. Supply them in the experiment or machine setup. |
| `models.<alias>.dtype_quantization` | Optional model precision or quantization recipe to show for that alias. |
| `batch_size` | Defaults to 1. The translation pipeline sends one sequence per request and accepts only 1. |
| `repetitions` | Fresh-server trials per configuration. |
| `warmup_requests` | Separately labeled, excluded requests per trial. |
| `allow_truncation` | False marks responses ending with `finish_reason=length` as errors while retaining their text. |
| `profiling.mode` | `local`: client spans and telemetry. `trace`: optional Linux Perfetto capture. `full`: optional Linux Perfetto capture and perf stacks. `none`: telemetry only. Missing profiler tools or permissions automatically fall back to local capture and are recorded in the trial summary. |
| `wandb.mode` | `disabled`, `offline`, or `online`. |

JSON paths resolve relative to the file supplying them. `../data/prepared` above means repository-root `data/prepared`; `--out` resolves relative to your shell's current directory. Use Linux-visible paths in WSL.

The runner requests temperature zero, thinking disabled, and speculative decoding disabled. It reads existing native settings from `~/.litert-lm/config.json` (or `server_config`), applies trial overrides, and writes a private configuration without overwriting the global one. See [native CLI configuration](https://developers.google.com/edge/litert-lm/cli/configuration).

For machine overrides use `--setup`: nested objects merge, lists replace, and `--wandb-url` overrides the destination last. See [SETUP.md](SETUP.md). The Linux setup example selects full profiling and online W&B; it is not a minimal WSL setup. Some companion documents predate the successful WSL run; this README describes the current path.

## 5. Prepare and understand the data

| Dataset | Direction | Source/selection |
| --- | --- | --- |
| `IWSLT/iwslt2017` | Chinese -> English | Official ZIP, test split combining `tst2010` through `tst2015` XML files. |
| `google/wmt24pp` | English -> Simplified Chinese | `en-zh_CN.jsonl`, excluding flagged bad sources by default. |

[`pipeline/data.py`](pipeline/data.py) downloads, converts, filters blank pairs, and writes:

```text
data/prepared/
  iwslt2017_zh_en_test.jsonl
  wmt24pp_en_zh_CN.jsonl
  manifest.json
```

Each JSONL line is one complete record:

```json
{"id":"iwslt2017-test-000000","dataset":"iwslt2017","split":"test","direction":"zh-en","source":"Chinese source text","reference":"English reference translation","domain":"ted"}
```

`source` goes into the prompt; `reference` is used for scoring and is not supplied as the answer to the model. WMT retains additional document/bad-source metadata.

The ZIP reader parses XML directly from the archive, aligns by document/segment IDs, and rejects missing/duplicate IDs or mismatched segment sets. It supports test and validation; the pipeline prepares the default test split. It does not select training data.

The successfully prepared revisions contained:

- IWSLT `c18a4f81a47ae6fa079fe9d32db288ddde38451d`: **8,549** test pairs.
- WMT `fd7405c06494bc66a57b25f55d217a72f96e60dc`: **960** pairs after **38** bad-source exclusions.

Counts may change with upstream revisions. The manifest records repositories, revisions, filenames, ZIP members, counts, relative output paths, and SHA-256 hashes.

`prepare_if_missing: true` prepares automatically if the dataset manifest is absent. Preparation downloads both datasets even if later inference selects one. A limit of 2 affects inference, not download size.

To prepare separately, without running inference:

```bash
python - <<'PY'
from pipeline.data import prepare
prepare('data/prepared')
PY
```

The helper accepts `revision_iwslt` and `revision_wmt` keyword arguments for explicit source pins. Existing prepared inputs are reused and validated, not refreshed automatically. Do not hand-edit JSONL after preparation: checksum verification will fail. Use a new data directory for another version.

An unauthenticated Hugging Face warning did not prevent public downloads in the working run. Authenticate if rate limits/access require it; keep credentials out of JSON and Git.

## 6. Preview and run

### Preview

```bash
python -m pipeline --config configs/local-wsl.json --out runs/preview --dry-run
```

Check one CPU trial, four threads, output limit 256, local profiling, and disabled W&B. Prepared example counts should be 2 per dataset, or unresolved before preparation. Dry-run does not download data, hash/load the model, start servers/profilers, authenticate, or initialize W&B. Trial IDs are provisional until the real run hashes the model.

### Run

```bash
python -m pipeline --config configs/local-wsl.json --out runs/cpu-smoke-01
echo $?
```

Check the exit status immediately: 0 means all trials completed and publication did not fail. Nonzero means inspect errors. Use a new or empty output directory; the runner has no resume flag and does not silently reuse predictions.

Expected order:

1. Validate configuration, model file, prepared data, and dependencies.
2. Prepare datasets if needed, hash weights, and create experiment metadata.
3. Start capture/telemetry and the server; confirm the registered ID.
4. Send one excluded warm-up translation from the prepared examples.
5. Send two IWSLT and two WMT translations, sequentially.
6. Append and flush each completed result to `predictions.jsonl`.
7. Stop server/capture, score saved predictions, and save summaries.
8. Optionally publish W&B results and save publication status.

Expect `warmup_result`, four `prediction_saved` events with `status: ok`, and `trial_end` with `status: complete`. Console output is progress/events; generated text lives in the prediction file.

## 7. Read the output folders

```text
runs/cpu-smoke-01/
  manifest.json                 # Experiment configuration/status/publication
  summary.json                  # Trial/dataset rows and repetition aggregates
  trials/<config_hash>-r1/
    manifest.json               # Trial identity, evidence, errors, checksums
    native_server_config.json   # Requested native runtime settings
    predictions.jsonl           # Generated text and request measurements
    events.jsonl                # Execution timeline
    summary.json                # Scores, profiling validation, telemetry
    telemetry.csv               # Raw device/process samples
    telemetry_summary.json      # Sample aggregates and scope
    trace.json                  # Local client spans
    server.log                  # Native runtime messages
    profiler.log                # May be empty in local mode
    wandb/                      # SDK files when enabled
```

You choose the top-level folder name. `experiment_id` identifies the invocation. A trial ID like `1ee9a43ad4b3-r1` contains a configuration hash and repetition number. The hash includes model/settings identity, not a quality score. Matching configurations can have matching trial IDs in different experiments; retain the experiment ID too.

Read root `manifest.json` first for status/errors/publication, root `summary.json` for comparisons, then trial predictions for actual text. Trial summaries provide detail; events and server logs explain failures.

```bash
python -m json.tool runs/cpu-smoke-01/manifest.json
python -m json.tool runs/cpu-smoke-01/summary.json
python - <<'PY'
import json
from pathlib import Path
root = Path('runs/cpu-smoke-01')
m = json.loads((root/'manifest.json').read_text())
print('Experiment:', m['status'], 'Publication:', m['publication']['status'])
for trial in m['trials']:
    print('\nTrial:', trial['trial_id'], trial['status'], trial['errors'])
    path = root/'trials'/trial['trial_id']/'predictions.jsonl'
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        print('\nDataset:', row['dataset'], 'Status:', row['status'])
        print('Source:', row['source'])
        print('Reference:', row['reference'])
        print('Prediction:', row['prediction'])
        print('Latency:', row['latency_seconds'], 'TTFT:', row['ttft_client_seconds'])
        if row.get('error'):
            print('Error:', row['error'])
PY
```

Prediction rows also carry request/example/config/trial/experiment IDs, finish reason, limits, monotonic timestamps, stream statistics, and available token usage. The request ID connects a row to events and trace spans. Warm-up is excluded from these scored rows.

### Events and traces

| Event | Meaning |
| --- | --- |
| `trial_start` | Resolved trial inference settings. |
| `span_start` / `span_end` | Lifecycle/startup/warm-up/request/shutdown boundaries. |
| `server_launched` | Process started; does not alone prove model loading. |
| `first_text` | First nonempty streamed text observed by the client. |
| `warmup_result` | Excluded request status/timing. |
| `prediction_saved` | Completed attempt saved; check its status. |
| `capture_finalized` | Capture ended; inspect capture/validation errors. |
| `trial_error` | Trial-level failure message. |
| `scoring_start` | Finalization/scoring begins, including after failed inference. |
| `trial_end` | Final trial status. |

A span's duration in seconds is `(end_monotonic_ns - start_monotonic_ns) / 1e9`. Wall timestamps locate calendar time; monotonic timestamps measure intervals. Use prediction timing fields for request metrics.

Open `trace.json` in [Perfetto UI](https://ui.perfetto.dev). Find `pipeline:request:<request_id>` and `first_text:<request_id>`, then match the prediction ID. Local spans describe client-visible timing, not native engine phases.

Failure artifacts are intentional. Startup failure can leave empty predictions and a short trace. An existing file or `scoring_start` event alone does not establish successful inference.

## 8. Interpret measurements

| Field | Meaning |
| --- | --- |
| `complete` | Every selected example succeeded, not necessarily every official example. |
| `chrfpp` | Complete selected-set corpus chrF++, using SacreBLEU `CHRF(char_order=6, word_order=2, beta=2)`. Higher reference overlap; not percent accuracy. |
| `chrfpp_partial` | Score on successes when some selected examples failed. |
| `latency_seconds` | Client request duration, including transport/server overhead. |
| `ttft_client_seconds` | Time to first nonempty text chunk; includes client/transport/server overhead. |
| `completion_tokens` | Server-reported count, or null. |
| `approximate_tpot_seconds` | Approximation from token counts and request timing, not direct token-interval measurement. |
| `stream_chunk_interval_seconds` | Chunk timing; chunks need not be individual tokens. |
| `completion_tokens_per_second` | Requires counts for all successful requests. |
| `request_throughput_per_second` | Successes divided by their summed durations, excluding startup/warm-up and other experiment time. |
| `goodput_requests_per_second` | Optional latency-SLO goodput with `slo_latency_seconds`; includes attempted error durations and has no quality threshold. |
| `truncated_outputs` | Attempts ending with `finish_reason=length`. |

Null means unavailable/not applicable, not zero. The working server did not supply completion-token counts, so token throughput was null. True token-level inter-token latency is not measured.

Scores are per-dataset corpus scores, not averages of sentence scores. Root `by_config_dataset` averages complete per-repetition corpus scores. One repetition's standard deviation of 0 does not establish repeatability.

The saved WSL smoke run reported:

| Dataset | Successes | chrF++ | Median latency | Median client TTFT |
| --- | --- | --- | --- | --- |
| IWSLT | 2/2 | 47.0905 | 2.61016 s | 0.96951 s |
| WMT24++ | 2/2 | 36.0693 | 2.78230 s | 0.96508 s |

These illustrate one environment/run, not expected scores or performance targets. Two examples verify function, not representative quality or stable tail latency.

Telemetry includes system CPU/RAM, server-process-tree RSS/CPU, and available temperature/frequency. RSS may double-count shared mappings. Local capture includes startup, warm-up, requests, and shutdown, not only steady-state generation. WSL may not expose temperature/frequency. GPU utilization, memory, power, and energy are sampled only on NVIDIA through NVML (`profiling.gpu_vendor: "nvidia"`); see [NVIDIA GPU](#nvidia-gpu). Power/energy remain null without a calibrated external `power_command`; integration covers the sampled interval.

`verify_loaded_file: false` explicitly leaves alias-to-file identity unverified. Generated settings alone do not prove delegate execution or actual KV allocation size.

## 9. W&B logging

### Modes and timing

| Mode | Behavior |
| --- | --- |
| `disabled` | Local results only; publisher does not import or initialize W&B. |
| `offline` | SDK records locally for later synchronization. |
| `online` | Publishes benchmark metrics, tables, and charts to the configured service. |

[`pipeline/wandb_benchmark.py`](pipeline/wandb_benchmark.py) publishes after capture and scoring. Single-model sweeps create one run per recorded trial. Model comparison sweeps create one `sweep-overview` run. All runs from one invocation share the experiment ID as their W&B group. Each `comparison_table` row shows chrF++, median TTFT, and estimated decode tokens/s alongside the alias's backend, hardware, dtype or quantization, CPU threads, token limits, batch size, warm-ups per trial, and planned and completed repetitions. The report takes hardware and dtype labels from the config. The GPU model appears on GPU rows. W&B receives this as a native table, while the full CSV export stays in the local output directory as `comparison_table.csv`.

### Test offline first

Change `wandb.mode` in your personal experiment JSON to `offline`, then run into a fresh folder:

```bash
python -m pipeline --config configs/local-wsl.json --out runs/cpu-offline-01
```

Root `manifest.json` should report `publication.status: offline`. SDK files are under each trial's `wandb/` directory and under the output root's `wandb/` directory for the sweep overview.

To upload later, authenticate to the intended service and use the actual SDK directory:

```bash
wandb sync runs/cpu-offline-01/trials/TRIAL_ID/wandb/offline-run-TIMESTAMP-ID
```

Replace both placeholders using the directories created. A later SDK sync does not automatically rewrite the experiment manifest's original offline publication status. Ensure the SDK is configured for the intended W&B host when syncing.

### Configure online logging

Create `configs/setups/local-wandb.json`. Example for the team's CoreWeave service (choose a project you can write to):

```json
{
  "wandb": {
    "mode": "online",
    "url": "https://forge.coreweave.com/wandb/hpml-group-8/hpml-translation-local-test",
    "include_temperature": false
  }
}
```

For public W&B use `https://wandb.ai/YOUR_ENTITY/YOUR_PROJECT` instead. Browser project roots resolve to API endpoints:

| Browser project URL | API server |
| --- | --- |
| `https://wandb.ai/ENTITY/PROJECT` | `https://api.wandb.ai` |
| `https://forge.coreweave.com/wandb/ENTITY/PROJECT` | `https://api.forge.coreweave.com` |

Use a project root, not a run/artifact/workspace URL. Alternatively set `base_url` (the API endpoint), `entity`, and `project` explicitly. An explicit endpoint wins over `WANDB_BASE_URL`; otherwise environment/SDK settings apply. Put credentials in the SDK login or `WANDB_API_KEY` environment, never in JSON or Git.

Authenticate without model inference:

```bash
python -m pipeline --config configs/local-wsl.json --setup configs/setups/local-wandb.json --login
```

Preview the destination, then run:

```bash
python -m pipeline --config configs/local-wsl.json --setup configs/setups/local-wandb.json --out runs/online-preview --dry-run
python -m pipeline --config configs/local-wsl.json --setup configs/setups/local-wandb.json --out runs/cpu-online-01
```

For one invocation, override the destination with `--wandb-url "https://wandb.ai/ENTITY/PROJECT"`; use the same override for login and run. A URL override does **not** change upload mode. The setup above explicitly selects online mode.

### Exactly what gets logged

| W&B item | Contents |
| --- | --- |
| Trial configuration | Model ID, config ID, requested backend, CPU threads, total and output token limits, repetition, and measurement status in the run summary. |
| `benchmark_summary` | One row per dataset with median and p95 client TTFT in ms, chrF++ for complete selections, attempted/succeeded/truncated counts, and median rates and sample counts for available prefill, decode, and estimated decode measurements. Available metrics and request coverage also appear as dataset-prefixed scalars. |
| `benchmark_requests` and charts | Dataset, request order, status, TTFT and available rates. Charts show one series per dataset. |
| Optional CPU temperature | Set `wandb.include_temperature: true` for the trial peak and elapsed-time chart when readings exist. |
| `sweep_summary` and comparison charts | One row per configuration and dataset, with planned/completed repetitions, request counts, median trial timing and rate statistics, mean trial chrF++, and sample standard deviations where at least two completed trials contributed. A single varying numeric setting becomes the chart x-axis. Otherwise the chart uses configuration numbers from the table. |

Current translation measurements leave native prefill and decode rates blank. Estimated decode uses the reciprocal of the saved approximate time per output token. It requires a reported completion-token count and positive time after first text. Detailed diagnostics, telemetry, and translations stay in the local output directory. Older `upload_predictions` and `upload_traces` config keys are accepted for compatibility and ignored.

### Verify publication

Check root `manifest.json`:

- `publication.status: published`: online publication completed.
- `publication.runs`: trial run IDs, URLs, server, entity, and project.
- `publication.sweep_overview_run` contains the overview run reference when generated.
- `publication.status: failed`: inspect `publication.error`. Local measurements may be complete even when upload failed and the command returns nonzero.

In a W&B trial run, compare a request TTFT and dataset chrF++ against the local predictions and summary. Check `measurement_status` for trial completion.

The successful local `wsl-third` experiment had W&B disabled, so it uploaded nothing. Changing config affects future invocations; it does not retroactively publish existing outputs. There is no dedicated publish-only CLI flag. A fresh online run makes new measurements; `wandb sync` works for an existing SDK offline run.

## 10. Larger experiments and sweeps

Copy your personal JSON for each experiment and use separate output directories. Start by changing one factor at a time.

### More examples

Increase `data.limit_per_dataset` from 2 to 10 for an intermediate check. Set it to 0 for all prepared examples. At the recorded revisions this is **9,509 scored requests per trial** (8,549 + 960). A full CPU run may take many hours; estimate duration from a smaller subset first.

### Thread sweep

Replace the value of `configurations` with:

```json
[
  {"backend":"cpu","cpu_threads":1,"max_output_tokens":256,"max_num_tokens":4096},
  {"backend":"cpu","cpu_threads":4,"max_output_tokens":256,"max_num_tokens":4096}
]
```

With two datasets limited to 2 and one repetition, expect two trials, eight scored requests total, and one warm-up per trial. Inspect each generated native config to confirm requested threads.

### Context/KV capacity sweep

Hold threads, examples, output budget, and warm-up fixed:

```json
[
  {"backend":"cpu","cpu_threads":4,"max_output_tokens":256,"max_num_tokens":1024},
  {"backend":"cpu","cpu_threads":4,"max_output_tokens":256,"max_num_tokens":4096}
]
```

Both capacities run the same real translation requests. Capacity is not synthetic prefill length or measured allocated KV bytes. Allow room for the formatted prompt and output. The runner rejects capacity <= output limit, never truncates sources to fit, and records runtime/counted-token violations when available. Missing token usage means actual occupancy remains unknown.

### Repetitions and total work

Set `repetitions: 3` for three fresh-server trials per configuration. Trial count is `len(configurations) * repetitions`. Scored requests are that count times the selected examples across datasets. Warm-ups are additional. The configuration list is explicit, not automatically expanded into a Cartesian product.

Keep `allow_truncation: false` for strict quality runs. Increase output limit and capacity as needed rather than accepting incomplete translations accidentally. Compare root `by_config_dataset` aggregates only when complete. One repetition does not establish stable performance; use repeated matched experiments on the intended hardware.

## 11. Native profiling

Local mode gives translation quality, client timings, telemetry, and client spans. It does not expose native engine prefill/decode timing, CPU call stacks, kernel scheduling, GPU events, or true token-level inter-token latency.

Full mode wraps the server in Linux `perf record` and manages tracebox/Perfetto. Outputs include `perf.data`, `trace.perfetto-trace`, `perfetto.cfg`, and `perf_report.txt`. Validation checks markers, native scheduling, usable stack samples, and trace-loss diagnostics.

For native profiling when the tools are available, provide:

- Linux on the intended target, with `tracebox`; `trace_processor_shell` is optional for raw capture but required for SQL validation, and `perf` is required for full mode.
- Profiler permissions; writable tracefs `trace_marker` is needed for request spans, but raw kernel tracing can proceed without it.
- `model.verify_loaded_file: true` and observable loaded-file evidence.
- For the implemented GPU path, instrumented Mesa/V3D tooling and `profiling.mesa_build`, with optional GPU ICD setting. This Pi-specific path (`gpu_vendor: "v3d"`, the default) is not an NVIDIA profiler; with `gpu_vendor: "nvidia"`, full mode captures CPU-side perf/Perfetto only and GPU data comes from NVML telemetry.

Customize [configs/setups/linux.example.json](configs/setups/linux.example.json), including its paths and online W&B destination. Full capture has not been established by the local WSL smoke run. WSL reporting Linux does not establish PMU or Pi GPU tracing availability. Measure profiler overhead with matched unprofiled runs.

The existing `configs/translation_sweep.json` requests full profiling and includes placeholder paths, including an older tracebox location. Edit it before use.

### Raspberry Pi smoke test

The Pi smoke test requires the registered LiteRT-LM baseline model and W&B credentials. Run it from the repository root on the Pi. [Pi configs](configs/pi/)

The Pi configs use Raspberry Pi 5 hardware labels and the published Gemma 4 E2B baseline quantization. [Raspberry Pi 5 specifications](https://www.raspberrypi.com/products/raspberry-pi-5/#specification) · [Gemma 4 E2B LiteRT-LM model card](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)

```sh
.venv/bin/python -m pipeline --config configs/pi/pi-smoke.json --out runs/pi-smoke
```

The smoke test runs one CPU trial with one warm-up and one scored IWSLT translation. It uses local profiling and publishes a `sweep-overview` run with a one-row comparison table to the team's W&B `Test` project. Check for `status: "complete"` and `publication.status: "published"` in the output manifest, and follow `publication.sweep_overview_run.url` to the W&B run.

The Pi GPU and quantized comparison configs use `profiling.mode: "trace"`. Capture starts after server readiness and includes warmup plus scored inference. Perfetto CPU callstacks are sampled at 49 Hz for the managed LiteRT-LM process tree; system scheduler, DRM scheduler, and V3D CSD/reset events remain system-wide and are filtered by process/request in SQL. Client-side prefill/decode intervals are estimates, not engine phase timings. These events correlate dispatches to request spans, not LiteRT operator names. `trace_processor_shell` is optional for capture; without it, raw traces are retained and can be uploaded as unvalidated, but SQL validation and derived summaries are skipped. Missing tracebox or permission to access kernel trace sources can prevent capture; missing `trace_marker` access only removes request spans and their correlation. Verify the trial summary before interpreting GPU data. [Pi GPU config](configs/pi/pi-gpu-profiling.example.json) · [Quantized comparison config](configs/pi/pi-quantized-comparison.json) · [V3D dispatch/operator profiling notes](PI_GPU_OPERATOR_PROFILING.md)

### NVIDIA GPU

LiteRT-LM has no CUDA backend; on Linux its GPU backend uses Vulkan. The pipeline still sends `backend: "gpu"` to the native server, and `profiling.gpu_vendor: "nvidia"` adds NVML telemetry instead of the Pi V3D tracing.

```bash
# In a container (e.g. Docker): NVIDIA_DRIVER_CAPABILITIES must be "all" (or include graphics),
# otherwise Vulkan is missing and LiteRT-LM cannot reach the GPU.
apt-get install -y vulkan-tools libvulkan1
vulkaninfo --summary | grep -i DISCRETE_GPU     # must list the NVIDIA GPU
python -m pip install -r requirements.txt 'nvidia-ml-py>=12'
python -m pipeline --config configs/translation_local.json \
  --setup configs/setups/nvidia.example.json --out runs/nvidia-smoke
```

Edit [configs/setups/nvidia.example.json](configs/setups/nvidia.example.json) first; its `configurations` list replaces the experiment's. Add a `"backend": "cpu"` entry to compare both on the same machine.

| Telemetry field | Meaning |
| --- | --- |
| `gpu_util_percent`, `gpu_memory_used_mb`, `gpu_power_watts`, `gpu_temp_c`, `gpu_sm_clock_mhz` | Device-wide NVML samples in `telemetry.csv`, with max/mean in `telemetry_summary.json`. |
| `process_tree_gpu_memory_mb` | GPU memory held by the server process tree. Often null in containers, where NVML reports host PIDs. |
| `gpu_memory_increase_mb_max` | Peak device memory above the first sample, taken before the server starts. |
| `gpu_energy_joules` | NVML board energy counter over the sampled interval (GPU only, not system power). |

A GPU trial fails if NVML sees under 256 MB of GPU memory in use, since that usually means LiteRT-LM fell back to CPU. Otherwise `backend_verification` in W&B states the NVML evidence. That shows the engine placed the model on the GPU, not that every operation ran there. Use `profiling.mode: "local"` in containers or on shared/cloud GPU hosts: they often do not allow `perf` or writable tracefs.

## 12. Troubleshooting

| Symptom | Cause / action |
| --- | --- |
| `Expecting property name enclosed in double quotes` | Invalid JSON, often `//` comments. Remove comments/trailing commas and validate with `python -m json.tool`. |
| No executable named `litert` | Set `server_command` to `["litert-lm", "serve", "--host", "127.0.0.1", "--port", "9379"]`. |
| `litert-lm` not found | Activate the WSL environment and install root requirements there; Windows pip installs do not apply to WSL. |
| Missing model | Set an existing Linux-visible `model.path`; locate it with `find`. |
| Model ID missing from `/v1/models` | Use the exact registered ID, including any `.litertlm` suffix, or import with an explicit alias. |
| Port 9379 occupied | Stop your manually started or previous server before the pipeline starts its owned one. |
| Server exits / startup times out | Read trial `server.log` and generated server config; inspect installed CLI help. Large cold loads may need `server_startup_timeout_seconds` increased. |
| `No IWSLT test parquet files` | Older preparation code. Current `pipeline/data.py` reads official ZIP/XML; confirm checkout and environment. |
| Hugging Face unauthenticated warning | Public downloads may still work; authenticate if access/rate limits require it. |
| Dataset hash mismatch | Prepared bytes changed. Restore matching files or prepare into a fresh directory. |
| Empty predictions | Startup/warm-up may have failed before scored requests. Inspect trial errors/events/server log. |
| Translation truncated | Raise output limit and capacity as needed. Strict mode preserves text but marks the request failed. |
| Null tokens/temperature/power | Optional fields are unavailable, not automatically an inference error; do not substitute zero. |
| Output directory rejected | Use a fresh or empty `--out`; no automatic resume. |
| Folder ending in `~` | `runs/wsl-first~` includes a literal tilde. Omit that suffix if unintended. |
| No run on W&B website | Check saved publication status: disabled creates no SDK run, offline requires sync, online requires correct credentials/destination. |
| Nonzero exit despite translations | Check completeness, profiling/telemetry errors, and publication failure separately. |
| Ctrl-C during inference | Runner attempts cleanup and saves partial evidence. Inspect manifests and confirm the port is free before another run. |

Development examples: `wsl-first~` failed to find `litert`; `wsl-second~` used the wrong model ID; `wsl-third` completed four scored translations. All had W&B disabled. These local output folders are Git-ignored and may not exist in a fresh checkout.

## 13. Repository map and tests

| Location | Role |
| --- | --- |
| [`pipeline/__main__.py`](pipeline/__main__.py) | Config resolution, trial orchestration, finalization. |
| [`pipeline/data.py`](pipeline/data.py) | Dataset download, ZIP/XML conversion, JSONL/manifest validation. |
| [`pipeline/inference.py`](pipeline/inference.py) | Prompts, SSE requests, server lifecycle, prediction records. |
| [`pipeline/metrics.py`](pipeline/metrics.py) | Scoring saved predictions and timing/completeness statistics. |
| [`pipeline/profiling.py`](pipeline/profiling.py) | Telemetry, client spans, optional native capture/validation. |
| [`pipeline/reporting.py`](pipeline/reporting.py) | Summaries and W&B publication. |
| [`configs/`](configs/) | Experiment and machine setup examples. |
| [`SETUP.md`](SETUP.md), [`LOCAL_RUN.md`](LOCAL_RUN.md) | Additional setup layering and manual checks. |
| [`sweep_2bearchived/`](sweep_2bearchived/) | Older synthetic benchmark/evaluation workflow, not called by the pipeline. |
| [`kv-cache-study/`](kv-cache-study/) | Independent synthetic capacity study. |
| [`quantization/`](quantization/) | Separate export/quantization work; older scripts may reference previous paths. |
| [`archive/cpu-inference-profiling/`](archive/cpu-inference-profiling/) | Historical CPU collection/analysis and GPU tracing. |
| [`archive/cpu-inference-profiling/cpu-profiling-wandb-logging/`](archive/cpu-inference-profiling/cpu-profiling-wandb-logging/) | Separate importer for historical CPU CSVs/figure, not translation collection. |

The archived `logging_example.py` defaults to validating existing CSV/image inputs. Offline/online modes log historical results using its own settings. It is independent of the pipeline publisher.

Run focused ZIP-reader regression checks from repository root:

```bash
python -B -m unittest pipeline.test_data
```

These cover alignment, XML text, missing/duplicate IDs, empty documents, split separation, and training rejection. They do not run the LLM or publish to W&B.

For each experiment, inspect exit status, root/trial status, selected/successful counts, errors/truncation, actual translations, model evidence, profiling scope, and publication status. Keep manifests and artifacts together so every score remains traceable to its model, data, settings, requests, and environment.
