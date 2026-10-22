# CPU inference profiling

CPU utilization, phase counters, call-stack samples and thread scheduling for Gemma-4-E2B on a Raspberry Pi 5 using LiteRT-LM 0.17.1.

The repository contains the collection code, experiment configuration, raw measurements, English figures and the commands needed to rerun the study. Reference measurements were collected on 2026-10-21.

- [Results and interpretation](docs/RESULTS.md)
- [Offline visual report](results/reference-2026-10-21/index.html) — download the folder and open locally
- [Reproduction instructions](docs/REPRODUCING.md)
- [Experiment protocol](docs/EXPERIMENT.md)
- [Verification record](docs/VALIDATION.md)
- [中文说明](README.zh-CN.md)

## Directory layout

```text
configs/                    Model, tool paths, expected hashes and fixed settings
src/                        Collection, telemetry, memory diagnostic and analysis
scripts/                    Run experiments, rebuild results and verify artifacts
docs/                       Methods, reproduction steps and interpretation
docs/assembly/              Assembly evidence for the sampled address windows
data/reference-2026-10-21/   Compressed raw records and per-file checksums
results/reference-2026-10-21/
  figures/                  8 English PNG/SVG figures and a stack flamegraph
  tables/                   Timing and hardware-counter CSVs
  traces/                   CPU utilization and native thread scheduling JSON
  index.html                Local visual report
```

## Rebuild the existing results

Python 3.12 or newer; works on Windows, macOS and Linux. No Pi, model or perf installation is needed for this step.

```sh
python -m pip install -r requirements-analysis.txt
python scripts/reproduce_results.py
```

Outputs go to `results/reproduced/`. The script verifies the raw archive and every extracted file, rebuilds all figures and traces, and checks every analysis metric and both CSV tables against the reference. It preserves the checked-in reference results. Check `results/reproduced/reproduction_check.json` for the outcome.

## Collect fresh measurements on the shared Pi

Run these commands in the Pi's Linux shell from this repository directory. Use the team's existing Python environment and model:

```sh
source "$HOME/hpml-gemma/.venv/bin/activate"
python scripts/run_experiment.py --out results/runs/smoke --stage smoke
python scripts/run_experiment.py --out results/runs/full --stage all
python src/analyze_cpu.py --raw-root results/runs/full --out results/runs/full/analysis
```

`smoke` performs two short real model runs: PMU counters and perf stack/scheduler sampling. `all` runs 4 pilots, 24 timing trials, 30 phase trials, 6 thread-confirmation trials and the standalone bandwidth diagnostic. Allow about 40–60 minutes for the complete study, including cooldown and export; duration depends on device load and temperature.

Use a new output directory for each independent experiment. To continue a compatible interrupted run, add `--resume`; completed trials are reused only when the recorded configuration and source checksums match. Partial failed trial directories are not silently overwritten; see [reproduction instructions](docs/REPRODUCING.md).

`configs/pi5.json` uses home-relative paths. The existing matching private `perf-user` wrapper is discovered under the configured project directory. To select another executable, set `PERF_BIN` or edit `perf_binary` in a local config. The runner never changes system permissions, governors or the shared model/runtime.

## Inspect the results

- [CPU, per-core activity, RAM, temperature and frequency](results/reference-2026-10-21/figures/cpu_utilization.png)
- [Prefill/decode hardware diagnostics](results/reference-2026-10-21/figures/phase_diagnostics.png)
- [Decode hotspots](results/reference-2026-10-21/figures/phase_hotspots.png)
- [Thread latency tradeoff](results/reference-2026-10-21/figures/thread_latency_confirmation.png)
- [Raw measurement description](data/reference-2026-10-21/README.md)

The model, Python environment and perf executable are external prerequisites, not repository files. Expected model/library hashes are checked before collection. Full setup, version details and tool troubleshooting are in [REPRODUCING.md](docs/REPRODUCING.md).

## Git usage

The raw records are stored as one compressed archive; individual tracked files are below 50 MiB. Generated runs, extracted raw data, virtual environments and model files are ignored. Run the following before committing:

```sh
python scripts/verify_repository.py
git status --short
```

Commit this directory to the team repository using its existing branch/review workflow. Keep `data/reference-2026-10-21/raw.tar.gz` and `checksums.json` together; removing the archive prevents offline result reproduction.
