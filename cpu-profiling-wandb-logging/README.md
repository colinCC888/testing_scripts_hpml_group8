# CPU Profiling and W&B Logging

Raspberry Pi 5 CPU inference profiling code, sample results, and a W&B logging example.

## Contents

```text
logging_example.py   W&B logging example
requirements.txt     W&B SDK version
example_data/        Results tables and figure
collection_code/     Collection and analysis code and configuration
```

## Logging

The example reads existing results and uses `wandb.init()` for run configuration, `run.log()` for tables and images, `run.summary` for summary metrics, and `run.log_artifact()` for files. `wandb.Api().artifact(...).download()` retrieves an existing artifact and is not required for logging local results.

The example is a simplified script written after the historical upload, not the original upload script. It does not recreate all historical runs or telemetry. It uses the October 21 summary tables and one figure; table values remain text, and the example scalar is a precomputed median of three runs.

## Run the example

From this directory, validate the inputs without connecting to W&B:

```powershell
python logging_example.py
```

To use W&B offline:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python logging_example.py --mode offline
```

Online mode creates a new run and artifact in the specified project:

```powershell
$env:WANDB_BASE_URL = 'https://api.forge.coreweave.com'
.\.venv\Scripts\wandb login
.\.venv\Scripts\python logging_example.py --mode online --entity hpml-group-8 --project YOUR_TEST_PROJECT
```

Keep API keys out of source code and Git. Input validation has been tested; offline and online modes have not.

## Results

- [W&B project](https://forge.coreweave.com/wandb/hpml-group-8/brian-cpu-profiling-20261031)
- [Figures and comparison table](https://forge.coreweave.com/wandb/hpml-group-8/brian-cpu-profiling-20261031/runs/7c8c6949dcba13bf)
- [October 14 measurements](https://forge.coreweave.com/wandb/hpml-group-8/brian-cpu-profiling-20261031/artifacts/dataset/brian-cpu-measurements-2026-10-14/v0)
- [October 21 measurements](https://forge.coreweave.com/wandb/hpml-group-8/brian-cpu-profiling-20261031/artifacts/dataset/brian-cpu-measurements-2026-10-21/v0)

The October 21 timing table summarizes repeated runs; PMU measurements were collected in separate profiling runs. The workload uses synthetic tokens and does not measure translation quality or energy. Historical W&B run creation dates reflect the import date; measurement dates are recorded separately.

`collection_code/` is copied from the adjacent `cpu-inference-profiling/` project. See its `docs/REPRODUCING.md` for the full setup and reproduction instructions.
