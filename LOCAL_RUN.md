# Run and verify the pipeline on your Mac

For an easy per-machine model path and W&B destination, follow [SETUP.md](SETUP.md). It adds `--setup`, project URL ingestion, and a login-only command; the inference checks below also apply when you supply a setup file.

No tests or inference runs were executed after the current changes, as requested. This is the manual verification procedure for the new runner; it is not a report of passing checks.

## What you can verify locally

`profiling.mode: "local"` supports native-server translation requests, warm-up, chrF++, client TTFT/latency, process/device telemetry, and a request/lifecycle trace you can open in Perfetto. The trace is generated from measured client spans, not from a Linux kernel capture.

Linux `perf` and Perfetto's Linux scheduler/Mesa sources cannot run natively on macOS. Local mode does not capture native CPU stacks, engine prefill/decode events, GPU events, or kernel scheduling. Use macOS Instruments on the native server for native Mac bottleneck investigation; that is not integrated into this runner. Linux full mode remains a separate manual validation task.

## 1. Set up Python and the native runtime

From the repository root, use a Python version supported by the dependency wheels; Python 3.12 is a suitable starting environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The root requirements install the native LiteRT-LM CLI, Python pipeline dependencies, and W&B. They do not download model weights or install Linux profiling tools. You still need a compatible `.litertlm` model and its registered model alias. Inspect your runtime's help for installation-specific model registration and server command syntax:

```sh
litert-lm --help
litert-lm serve --help
```

Set `server_command` to match your executable: the pip installation and machine templates use `litert-lm`; older experiment configs use `litert lm`. The server must accept `--config` and expose `/v1/models` and streamed `/v1/chat/completions`. CLI availability/version compatibility has not been checked on your Mac.

## 2. Edit the local configuration

Open [`configs/translation_local.json`](configs/translation_local.json):

- Set `model.path` to your actual model file and `model.id` to its registered alias.
- Confirm that the alias resolves to that same file in the native runtime. Local config explicitly sets `verify_loaded_file: false`: the manifest records unverified identity rather than pretending the alias proves a file binding. You can turn verification on if the process exposes the loaded file through accessible mappings/open files; lack of that evidence will fail the trial.
- Adjust `server_command` for your CLI. Stop any other server on port 9379; this command starts and stops its own server for each trial.
- Keep one CPU configuration, one warm-up, and two selected examples per dataset for the first run.
- The local example explicitly requests `max_num_tokens: 4096` (total context/KV capacity) and `max_output_tokens: 256` (output limit). Capacity is optional: omit it or set it to null to retain the existing native configuration/runtime value. It is not a synthetic prompt length or a measurement of allocated KV bytes.
- Keep `profiling.mode: "local"` and `wandb.mode: "disabled"` initially.
- `prepare_if_missing: true` prepares the official datasets on first run. This downloads the source data even though inference uses only two examples per dataset. Use `false` to require already prepared files.

Paths inside the config resolve relative to its directory. `--out` resolves relative to your shell's current directory. Always choose a new output directory.

## 3. Check the plan without running inference

```sh
python -m pipeline --config configs/translation_local.json --out runs/local-preview --dry-run
```

**Check:** one trial, CPU backend, four threads, 256 output-token limit, local profiling, and disabled W&B. Prepared data counts should be two per dataset; before preparation, counts are explicitly unresolved. Dry-run does not download data, load the model, or start profilers. Trial IDs are provisional until the model is hashed during the real run.

## 4. Run the smallest real experiment

```sh
python -m pipeline --config configs/translation_local.json --out runs/local-first
```

**Check:** readable JSON events show startup → warm-up → dataset/request spans → shutdown → capture finalization → scoring → trial completion. Expect four scored request records total (two per dataset), plus one separately labeled warm-up. W&B upload and corpus scoring occur after inference capture finishes.

A successful command returns exit status 0. After a failure, inspect `manifest.json`, trial errors, `events.jsonl`, and `server.log` before rerunning with a new output directory.

## 5. Verify outputs and traceability

```text
runs/local-first/
  manifest.json
  summary.json
  trials/<trial_id>/
    manifest.json
    events.jsonl
    native_server_config.json
    predictions.jsonl
    telemetry.csv
    telemetry_summary.json
    trace.json
    summary.json
    server.log
    profiler.log
```

Run this inspection yourself after the experiment:

```sh
python - <<'PY'
import hashlib
import json
from pathlib import Path
from sacrebleu.metrics import CHRF

root = Path('runs/local-first')
manifest = json.loads((root/'manifest.json').read_text())
assert manifest['status'] == 'complete', manifest
for trial in manifest['trials']:
    folder = root/'trials'/trial['trial_id']
    rows = [json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
    summary = json.loads((folder/'summary.json').read_text())
    trace = json.loads((folder/'trace.json').read_text())
    spans = {event['name'] for event in trace['traceEvents']}
    assert len(rows) == 4
    assert len({row['request_id'] for row in rows}) == len(rows)
    for row in rows:
        assert row['status'] == 'ok', row
        assert row['start_monotonic_ns'] <= row['first_text_monotonic_ns'] <= row['end_monotonic_ns']
        assert 0 <= row['ttft_client_seconds'] <= row['latency_seconds']
        assert f"pipeline:request:{row['request_id']}" in spans
        assert f"first_text:{row['request_id']}" in spans
    for dataset, result in summary['datasets'].items():
        subset = [row for row in rows if row['dataset'] == dataset]
        score = CHRF(char_order=6, word_order=2, beta=2).corpus_score(
            [row['prediction'] for row in subset], [[row['reference'] for row in subset]]).score
        assert result['complete'] and round(score, 4) == result['chrfpp']
        print(dataset, 'chrF++:', result['chrfpp'], 'requests:', len(subset))
    for filename, expected in trial['files'].items():
        with (folder/filename).open('rb') as stream:
            observed = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert observed == expected, filename
print('Local predictions, scores, trace IDs, and artifact hashes agree.')
PY
```

Additional manual checks:

- Read source/reference/prediction in a few rows; translations should follow the requested direction and contain no unexpected explanation.
- Confirm warm-up does not appear in `predictions.jsonl` or the scored counts. Find it in the trace/events instead. Warm-up reuses a prepared translation pair; `warmup_result` identifies its dataset/example ID.
- Open `trace.json` in [Perfetto UI](https://ui.perfetto.dev). Find a `pipeline:request:<request_id>` span and its `first_text:<request_id>` event. Match the ID to its saved row. Loading, warm-up, requests, and shutdown should have distinct spans.
- Confirm telemetry has samples and the server PID/process tree was tracked. Missing macOS temperature/frequency/power fields can legitimately be null; local telemetry does not measure GPU activity.
- Check `model_evidence` in the trial manifest. With the example's verification disabled it must say unverified. This is a local functional check, not proof of model-file binding or native backend execution.

## 6. Check that the parameter sweep is applied

Add a second configuration to the JSON:

```json
{"backend": "cpu", "cpu_threads": 1, "max_output_tokens": 256, "max_num_tokens": 4096}
```

Run with `--out runs/local-sweep`. Expect two trial folders, separate server lifecycles/warm-up, and four scored requests per trial. Check the generated `native_server_config.json` in each folder: CPU thread count must match the requested setting. The root summary should keep scores/timings separated by config ID and dataset. Native logs or platform profiling are needed to independently confirm delegate/thread execution; generated settings alone show intent.

To compare KV/context capacities instead, keep threads, output limit, dataset selection, and warm-up count fixed:

```json
"configurations": [
  {"backend": "cpu", "cpu_threads": 4, "max_output_tokens": 256, "max_num_tokens": 1024},
  {"backend": "cpu", "cpu_threads": 4, "max_output_tokens": 256, "max_num_tokens": 4096}
]
```

Use the local config's `profiling.mode: "local"` on your Mac. Each capacity runs and scores the same prepared translations. Check `max_num_tokens` in the generated server config, trial manifest's `capacity` entry, saved prediction rows, and W&B request/quality tables if enabled. Root summary rows include all configuration settings.

The field is part of [LiteRT-LM's server configuration schema](https://github.com/google-ai-edge/LiteRT-LM/blob/main/python/litert_lm_cli/config_schema.json). Writing the setting is not independent proof of the runtime's actual KV allocation; the manifest labels its evidence as configuration only. Account for the full formatted input and output when choosing capacity. The runner never truncates the source to make it fit. It rejects capacities with no room beyond the requested output budget, records runtime context errors, and checks reported prompt/completion usage for capacity violations when available. Without token usage, actual occupancy remains unknown.

All pipeline model requests, including warm-up, come from prepared translation pairs. The old `kv-cache-study/benchmark_sweep.py` uses a fixed-token workload and is retained only for historical reproduction; it is not called by the pipeline.

## 7. Check failure behavior

Use separate output directories for each check:

| Change/action | Expected outcome |
| --- | --- |
| Set a nonexistent model path | Fail before starting the server. |
| Use an unknown registered alias | Trial fails; saved server/events explain the failure. |
| Set output-token limit to 1 with `allow_truncation: false` | If the server reports `finish_reason=length`, retain the generated text and truncation reason, mark those requests failed, and return nonzero with incomplete scores. |
| Press Ctrl-C during a dataset request | Stop the owned server, write partial predictions and local trace, and mark the experiment failed/interrupted. Confirm port 9379 is reusable afterward. |
| Edit a prepared JSONL without updating its manifest | Fail dataset checksum validation before inference. |
| Set `profiling.mode: "full"` on macOS | Fail explicitly because full capture requires Linux; never silently call it a native profile. |

## 8. Verify W&B separately

The root installation already includes W&B. If you chose the minimal `pipeline/requirements.txt` installation, add it with:

```sh
python -m pip install 'wandb>=0.17,<1'
```

Change `wandb.mode` to `offline`, run into a fresh directory, and inspect local W&B runs under the trial directory. Expect `benchmark_summary`, `benchmark_requests`, and charts for available timings. Scores and timings should match the local files. Traces, predictions, and full telemetry stay local. For a multi-trial sweep, check the overview run under the output root.

For online verification, configure your W&B account/service, select `online`, and repeat with a new output directory. Compare one request ID/latency and one dataset chrF++ against local records. A publication failure is recorded separately and returns nonzero without changing a successful local measurement into a failed inference measurement.

Passing these checks establishes the local translation/scoring/timing data flow. Native bottleneck attribution still requires a platform profiler: Instruments on macOS or the full Linux perf/Perfetto mode.
