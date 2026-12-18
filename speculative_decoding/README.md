# Speculative decoding on Raspberry Pi 5

We evaluated the team's post-training quantization (PTQ) exports, enabled
multi-token prediction (MTP) on Q3, then optimized XNNPACK dispatch on Google's
official Gemma 4 E2B package. The final speedup uses **official weights**, not Q3.
Run the commands below from the repository root.

## Recompute the published results without a Pi

Use Python 3.11+ and NumPy. No network, weights or W&B account are needed after
installing NumPy. Use a fresh virtual environment if needed.

```bash
python -m pip install 'numpy>=1.26,<3'
python kv-cache-study/translation/analyze.py
python -m speculative_decoding.benchmarks.analyze q3
python -m speculative_decoding.benchmarks.analyze final
python speculative_decoding/kernel_optimization/check_compatibility.py
python -m unittest speculative_decoding.benchmarks.test_results
```

The analysis uses per-request measurements, frozen IDs and SHA-256 digests of
visible output. It rejects incomplete, duplicated or mismatched MTP comparisons.
Hashes let us check equality without publishing translations. They cannot be used
to recompute chrF++. Fresh hardware runs score decoded text against references.
The [Q3 summary](results/q3_summary.csv) and [official summary](results/final_summary.csv)
include the originally measured corpus scores.

| Paper | Evidence and implementation |
|---|---|
| §3.3.1, §4.7 | [Context capacity](../kv-cache-study/translation/README.md), 200 matched inputs with MTP disabled |
| §3.3.2, Table 7 | [Existing PTQ screen](../quantization/results/pi5-interim-n100/README.md), first 100 inputs per direction. Q2 ran out of memory. Only Q0 enforced the cap. |
| §3.3.7, §4.5, Table 8 | [Q3 re-export](q3_export/README.md), [four-way timings](results/q3.csv) and [drafter replay](drafter_adaptation/README.md) |
| §4.6.3 | [Backend compatibility and XNNPACK changes](kernel_optimization/README.md) |
| §4.7, Tables 4 and 9 | [Five-arm measurements](results/final.csv) and [analysis](benchmarks/analyze.py) |

### Main result

Mean seconds from native submission to stream completion, after warmup.
Each arm translated the same 100 Chinese and 100 English inputs.

| Arm | Runtime and setting | ZH to EN | EN to ZH |
|---|---|---:|---:|
| O | Installed, MTP off | 3.147 | 3.278 |
| M | Installed, native MTP | 2.331 | 2.908 |
| R | Custom build, original dispatch | 2.337 | 2.913 |
| U | Custom build, expansion only | 2.283 | 2.835 |
| D | Custom build, expansion and down projections | 2.235 | 2.776 |

M to D reduced latency by 4.10% and 4.57%. O to D includes MTP itself and saved
28.97% and 15.32%. Within the same binary, R to D saved 4.34% and 4.71%.
The analysis resamples paired requests 4,000 times within block and length strata.
The intervals reflect input variation, not variability across devices. All five
arms produced identical text. Compared with O, D delivered first text about
59 ms later. Peak RSS increased by 164/158 MiB from M to D but changed by less
than 0.5 MiB from R to D. These are process high-water marks.

## Collect new timings

Use an idle 8 GB Raspberry Pi 5 running 64-bit Linux, Python 3.13 and an isolated
environment. The runner uses the Python native API to select a library before
engine creation. The team's server benchmark measures a different boundary.
The default `python -m pipeline` entry point remains unchanged.

```bash
python3.13 -m venv .venv-mtp
source .venv-mtp/bin/activate
python -m pip install -r speculative_decoding/requirements.txt
export OPENBLAS_NUM_THREADS=1
export MODEL="$HOME/.litert-lm/models/gemma-4-E2B-it.litertlm/model.litertlm"
export TED="$(python -c "from huggingface_hub import hf_hub_download as get; print(get('IWSLT/iwslt2017','data/2017-01-trnted/texts/zh/en/zh-en.zip',repo_type='dataset',revision='c18a4f81a47ae6fa079fe9d32db288ddde38451d'))")"
sha256sum "$MODEL" "$TED"
```

Obtain the [official model](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm)
under its license, following the [root setup](../README.md). Set MODEL to the
actual bundle file. Reference model SHA-256:
`181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c`.
The runner verifies the ZIP hash and both sides of each selected pair.
[The manifest](results/ted_ids.csv) fixes one sentence per document from the
IWSLT2017 training archive, held out from our experiments. English to Chinese
reverses bilingual pairs. The sample is not an official test split. The frozen
order uses 30 long, 40 medium and 30 short English strings per direction
(cutoffs 140 and 60 characters). Keep this order for the paired bootstrap.

1. Run the [context experiment](../kv-cache-study/translation/README.md) independently.
2. Follow the [build instructions](kernel_optimization/README.md) to set BUILD
   and LD_LIBRARY_PATH and produce dispatch.so. Keep the installed wheel intact.
3. Run the five conditions below. Each job uses a fresh directory under ignored
   runs/. Never publish that directory. It contains private local text and caches.

```bash
python -m speculative_decoding.benchmarks.benchmark final --model "$MODEL" \
  --library "$BUILD/artifacts/dispatch.so" --data "$TED" --output runs/mtp-final
python -m speculative_decoding.benchmarks.analyze final runs/mtp-final/requests.csv
```

Each condition runs in a fresh process with two directional warmups. M and D
first run eight additional residency requests each, excluded from analysis.
The five blocks rotate condition order. Use four CPU threads, batch one,
greedy decoding, thinking disabled, 1,024 context and a 256-token cap. YNNPACK
is disabled for the final and context runs. TTFT overlaps prefill and decode.
The portable runner omits the original board-specific thermal and workload
monitors. Check for other workloads and throttling when interpreting new timings.

### Q3 comparison

Prepare the [Q3 package](q3_export/README.md) separately. Set Q3 to its path
on the Pi. Both Q3 arms use that exact re-export. Original timed Q3 SHA-256:
`356978359a38c5771a748e678df881fb0af0a6f13ba0e16aa58ce5eb08e53e22`.
The target uses the team's block-32 recipe and the assistant is FP32.
The official package has a quantized assistant. This comparison cannot isolate
weight bit width alone.

```bash
python -c "from pathlib import Path; from pipeline.data import prepare; prepare(Path('runs/mtp-data'))"
python -m speculative_decoding.benchmarks.benchmark q3 --model "$MODEL" \
  --q3 "$Q3" --data runs/mtp-data --output runs/mtp-q3
python -m speculative_decoding.benchmarks.analyze q3 runs/mtp-q3/requests.csv
```

This uses the team's prompt, IWSLT2017 test and WMT24++ preparation, and the
[frozen selection](results/q3_ids.csv) from seed 20261201. Eight blocks each
contain 25 inputs per direction. The saved CSV also contains per-request totals
from the original instrumented runs. Divide total draft/verify nanoseconds by
total verification rounds to compare stage costs. The portable runner does
not install the build-specific probes. New runs report package timings only.
See [drafter adaptation](drafter_adaptation/README.md) for a separate offline check.

For Table 7 the historical evaluator moved into sweep_2bearchived. To inspect
the team's legacy CLI without renaming folders, use
`PYTHONPATH="$PWD/sweep_2bearchived" python quantization/quick_eval.py --help`.
Use the [original screen](../quantization/results/pi5-interim-n100/) for its
exact cap caveat. The later matched experiment deliberately controls the cap.
