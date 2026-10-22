# Reproduction guide

## A. Rebuild the recorded study on any computer

Use Python 3.12 or newer. The verified analysis environment is Python 3.12.14, NumPy 2.4.2 and Matplotlib 3.10.8. A separate virtual environment is recommended.

```sh
python -m venv .venv-analysis
```

On Windows PowerShell:

```powershell
.\.venv-analysis\Scripts\Activate.ps1
python -m pip install -r requirements-analysis.txt
python scripts/reproduce_results.py
```

On Linux/macOS:

```sh
source .venv-analysis/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/reproduce_results.py
```

The runner checks SHA256, extracts the archive with Python's data filter, rebuilds 8 PNGs / 9 SVGs and 2 trace JSON files, compares all analysis metrics with a numerical tolerance of 1e-9 relative / 1e-10 absolute, and compares both CSV tables. Reference figures stay in `results/reference-2026-10-21/`; regenerated output is in `results/reproduced/`.

Figure pixels and SVG metadata may differ across operating systems/fonts even when every scientific metric agrees. `reproduction_check.json` records the numerical comparison. The original image files and measurement bytes are preserved.

## B. Rerun collection on the shared Raspberry Pi

### Required environment

| Component | Reference |
|---|---|
| Hardware | Raspberry Pi 5, 4 Cortex-A76 CPU cores, approximately 8 GB RAM |
| OS/kernel | 64-bit Linux, 6.18.50+rpt-rpi-2712 |
| Python | 3.13.5 on the shared Pi |
| Native package | litert-lm 0.17.1, litert-lm-api 0.17.1, litert-lm-builder 0.17.1 |
| perf | 6.18.50, compatible with the running kernel |
| Compiler | GCC with AArch64 and OpenMP support; `readelf`, `lscpu`, `vcgencmd` |
| Permissions | Own-process user-mode PMU events, user call chains, inherited switch events; access to firmware flags |
| Model | Gemma-4-E2B `.litertlm` file, 2588147712 bytes |

Model SHA256:

```text
181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c
```

Native `liblitert-lm.so` SHA256:

```text
6c075c8eeb65255347a19edcbe9d7e73a586bb76fb3f2719328d6017067d10c5
```

Use the existing shared Pi environment for the closest rerun. The model is the native `.litertlm` asset; an Ollama model with a similar display name is not a substitute. The model and runtime binaries are not included in Git. On another Pi, first obtain the same authorized model artifact from the team and install the matching packages into a dedicated Python environment:

```sh
python3.13 -m venv .venv-pi
source .venv-pi/bin/activate
python -m pip install -r requirements-pi.txt
```

An installation alone is insufficient: the collector checks the actual model and library hashes. Copy `configs/pi5.json` to `configs/local.json` if paths differ; that local file is ignored by Git. Use `--config configs/local.json` for every command in that run.

### perf selection and permissions

With `perf_binary` set to `auto`, the collector first searches one directory below `project_root` for an executable `perf-user` wrapper and then checks system `perf`. It selects an executable whose version contains the running kernel's numeric version. This reuses the working private perf installation on the shared Pi without copying binary dependencies into Git.

For an explicit path:

```sh
export PERF_BIN=/absolute/path/to/perf-user
"$PERF_BIN" --version
"$PERF_BIN" stat -e cycles:u,instructions:u -- true
```

If no executable is found, provide a perf build compatible with the current kernel and its required libraries. A private wrapper must retain its accompanying library directory. The kernel exposes Cortex-A76 event aliases under `/sys/bus/event_source/devices/armv8_cortex_a76/events/`. A different architecture/event layout needs a separate protocol rather than silently substituting counters.

The reference ran with `perf_event_paranoid=2`; no new sudo or global sysctl change was needed. If a permission probe fails elsewhere, retain its error message and ask the machine owner for own-process user-mode PMU access. `vcgencmd get_throttled` must also work. The collection code never changes these permissions itself.

### Smoke check

From the repository directory in the Pi's Linux shell:

```sh
source "$HOME/hpml-gemma/.venv/bin/activate"
python scripts/run_experiment.py --out results/runs/smoke --stage smoke
```

This checks the actual model, library/version hashes and tools, then performs two 128-prefill / 64-decode, 4-thread runs: pipeline counters and cycle sampling with call stacks/switch records. It validates exact token counts, perf enable/disable acknowledgements, successful counters and zero lost samples. It creates `smoke_results.json`, per-run CSVs/perf data, `environment.json` and `preservation.json`. Allow a few minutes for hash checks, inference and cooldown.

### Full study

```sh
python scripts/run_experiment.py --out results/runs/full --stage all
python src/analyze_cpu.py --raw-root results/runs/full --out results/runs/full/analysis
```

The runner uses isolated output paths. It snapshots existing baseline scripts if present, verifies their hashes again at the end, and checks the model and library are unchanged. It preserves the current governor and other processes. On a shared machine, note other load when comparing new rates; measurements are not expected to repeat bit-for-bit.

Collection needs approximately 0.6–1 GB of free space for records and the final compressed archive. Offline analysis needs roughly 1 GB for extraction, figures and traces. The model/environment require additional space.

### Stages and interrupted runs

Stages: `audit`, `pilot`, `timing`, `phases`, `confirm`, `bandwidth`, `package`, `smoke`, `all`. Stages write their own records; a full analysis requires all timing, phase, confirmation and bandwidth stages.

```sh
python scripts/run_experiment.py --out results/runs/full --stage all --resume
```

Resume requires the same configuration and source checksums. Validated trial files are reused; failed partial directories are not overwritten. Inspect the failed trial's `collector.log` and `monitor.json`. Preserve or rename that specific partial trial directory and its matching control/ack FIFOs before retrying, or choose a completely new run directory. Do not merge different configurations into one output folder. A rerun of the standalone bandwidth stage repeats that diagnostic.

To analyze a different completed run, call `src/analyze_cpu.py` with its `--raw-root` and a new `--out`. `scripts/reproduce_results.py` is specifically for the checked-in reference archive and deliberately compares against its fixed results.

## Git preparation

```sh
python scripts/verify_repository.py
git status --short
```

The repository is ready to be added to a team Git checkout. No remote URL, account credential or machine-control helper is required for reproduction. Raw measurement commands retain their original Linux paths inside the archive as provenance; current runnable scripts use configurable/home-relative paths.
