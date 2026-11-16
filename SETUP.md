# Portable machine setups and W&B destinations

Keep translation choices in the experiment JSON. Put machine paths, native commands, profiler tools, and W&B destinations in a small setup JSON. Select the machine with `--setup`; the pipeline records both source files and the resolved configuration in `manifest.json`.

These changes have not been executed or tested, at your request. Commands below are for you to run.

## Set up your Mac once

From the repository root, activate your Python environment and install the complete dependency list:

```sh
python -m pip install -r requirements.txt
```

This includes the native LiteRT-LM CLI, preparation/scoring/telemetry dependencies, and W&B. Model weights and Linux profiler executables are separate prerequisites. Then create your machine setup:

```sh
cp configs/setups/macos.example.json configs/setups/local-mac.json
```

Edit `configs/setups/local-mac.json`:

- Set `model.path` to your imported `.litertlm` file and `model.id` to its registered alias.
- Paste your clean browser project link into `wandb.url`, for example `https://forge.coreweave.com/wandb/hpml-group-8/hpml-translation-local-test`.
- Keep `wandb.mode: "online"` to publish, or choose `offline`/`disabled`.
- Adjust `server_command` if your runtime uses a different executable. The templates use the pip-installed `litert-lm` CLI.

Personal `configs/setups/local*.json` files are Git-ignored. Templates contain placeholders; do not run them before editing the model path/alias.

Authenticate to the server selected by that setup:

```sh
python -m pipeline --config configs/translation_local.json --setup configs/setups/local-mac.json --login
```

`--login` uses W&B's credential prompt and verification, then exits. It does not load the model, prepare datasets, start capture, or create a profiling run. It can be used before enabling online mode and does not require `--out`. W&B manages the saved credentials; API keys are not accepted in the JSON. For noninteractive execution, supply `WANDB_API_KEY` through your machine's environment/secret manager.

Run the experiment:

```sh
python -m pipeline --config configs/translation_local.json --setup configs/setups/local-mac.json --out runs/mac-test
```

The Mac setup selects client spans/telemetry (`local` mode), not Linux native perf capture. The experiment still runs real prepared translation requests and scores their saved predictions.

## Paste a different W&B URL for one run

```sh
python -m pipeline --config configs/translation_local.json --setup configs/setups/local-mac.json --wandb-url "https://forge.coreweave.com/wandb/hpml-group-8/another-test-project" --out runs/another-test
```

A project link sets API server, entity, and project together. Supported public browser formats are:

| Browser project URL | Resolved API server |
| --- | --- |
| `https://wandb.ai/ENTITY/PROJECT` | `https://api.wandb.ai` |
| `https://forge.coreweave.com/wandb/ENTITY/PROJECT` | `https://api.forge.coreweave.com` |

Paste the project root, without run/artifact/workspace suffixes, query parameters, or fragments. A root API URL such as `https://api.forge.coreweave.com` is also accepted by `--wandb-url`; it keeps the configured entity/project. Switching server may require authenticating again with `--login` and the same URL override.

Selecting a URL does **not** change upload mode: `online` publishes, `offline` records locally, and `disabled` does not import W&B. This prevents an endpoint override from silently enabling uploads.

## Configure a custom server explicitly

Use these fields in the machine setup instead of `url` when the service has its own API/UI arrangement:

```json
{
  "wandb": {
    "mode": "online",
    "base_url": "https://your-wandb-server.example.com",
    "entity": "your-team",
    "project": "translation-test",
    "upload_predictions": false,
    "upload_traces": true
  }
}
```

`base_url` accepts the API endpoint, including a custom deployment path if required; `url` is the convenience input for supported project links or a root server address. Do not put API keys, usernames/passwords, or signed query parameters in either URL.

The pipeline passes the resolved API address directly to `wandb.Settings(base_url=...)`. No `WANDB_BASE_URL` export is required. If no URL is configured, it falls back to `WANDB_BASE_URL` when set, otherwise W&B's saved/default SDK settings. Actual run URL, API server, entity, and project are recorded with publication results. The experiment manifest is included with the W&B artifact.

## Move to another machine

```sh
cp configs/setups/linux.example.json configs/setups/local-linux.json
```

Edit that machine's model path/alias, dataset directory, tool paths, and W&B destination. Install/authenticate the native runtime and W&B there. The Linux example requires perf, tracebox, trace processor, and existing tracefs permissions. GPU profiling also needs the instrumented Mesa setup described in the pipeline plan.

Use the same experiment with the new setup:

```sh
python -m pipeline --config configs/translation_local.json --setup configs/setups/local-linux.json --out runs/linux-test
```

The setup changes paths/tools/destination; it does not change the experiment's configuration list unless you explicitly include `configurations` in the setup. Models and datasets are not copied between machines automatically.

## Configuration precedence and traceability

1. Read the experiment JSON supplied by `--config`.
2. Merge the machine JSON supplied by `--setup`, if present.
3. Apply `--wandb-url`, if supplied.
4. Fill defaults and validate the resolved configuration before inference.

Nested objects merge; lists such as `configurations` and `server_command` are replaced as a whole. Relative model/data/profiler paths resolve against the JSON file that supplies each value. For example, `../../data/prepared` in `configs/setups/local-mac.json` points to the repository's `data/prepared`. Executable names without a slash are looked up on `PATH`; use absolute executable paths in commands when needed. Runtime overrides win over the W&B host environment variable.

Preview the effective setup yourself:

```sh
python -m pipeline --config configs/translation_local.json --setup configs/setups/local-mac.json --out runs/preview --dry-run
```

Inspect `configuration_sources`, resolved paths/profiling mode, and `wandb_destination`. Dry-run does not authenticate or contact W&B. Then confirm the same values in a real run's root `manifest.json`, and compare `publication.runs` with the project where the runs appeared. Existing translation, score, and trace checks remain in [LOCAL_RUN.md](LOCAL_RUN.md).
