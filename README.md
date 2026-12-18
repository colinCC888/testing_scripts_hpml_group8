# HPML Final Project: Optimizing On-Device Language Models for Real-Time Text Translation

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
>
> **Semester:** Fall 2026
>
> **Instructor:** Dr. Kaoutar El Maghraoui

## Team Information

- **Team ID:** 8
- **Project Name:** Optimizing On-Device Language Models for Real-Time Text Translation
- **Members:**
  - Supanart Barnsongkit (sb5426, GitHub: supmine): Model quantization, parameter sweeps, and knowledge distillation.
  - Colin Lam (chl2168, GitHub: @colinCC888, ColinCoderUmich): Raspberry Pi setup and shared testing infrastructure.
  - Shreya Joshi (svj2115, GitHub: @shreya513): W&B integration, chrF++ evaluation, dataset preparation, and GPU profiling.
  - Brian Huang (yh3875, GitHub: @BrianH0317): CPU benchmarking, performance profiling, and bottleneck analysis.
  - Yutong Qin (yq2467, GitHub: @leoq77777): Post-training quantization evaluation, multi-token prediction integration, and INT2 kernel dispatch optimization.

### Contribution Statements

- **Colin Lam:** I configured the Raspberry Pi 5 as a shared experimental platform for the team and established the GitHub-based testing infrastructure. I set up the environment for running and evaluating translation models on the target hardware, enabling reproducible experiments across team members. 

- **Shreya Joshi:** I established the Weights & Biases experiment-tracking infrastructure, prepared the translation evaluation datasets, and implemented chrF++ quality evaluation. I also performed GPU profiling to investigate inference bottlenecks on the Raspberry Pi 5. 

- **Brian Huang:** I conducted CPU inference benchmarking and performance profiling, including measurements of temperature, time to first token, and decoding throughput. I analyzed CPU performance characteristics to identify bottlenecks during prefill and decode.

- **Supanart Barnsongkit:** I investigated alternative model quantization configurations and conducted parameter sweeps using the IWSLT 2017 and WMT24++ datasets. I also worked on knowledge distillation to recover translation quality lost through quantization. 

- **Yutong Qin:** I evaluated post-training quantization configurations and integrated multi-token prediction to reduce autoregressive decoding latency. I also optimized INT2 kernel dispatch and evaluated the resulting performance improvements and output consistency.

### Contribution DISCLOSURE

-Many of the commits are made from the team8 Github account. This is because we were sharing one unified Raspberry Pi5 device. In reality, the commits were: 


b21fcde and 911813b -Brian 

a0c7a8d, 911813b, 4c9d5d9 - Shreya



## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | [testing_scripts_hpml_group8](https://github.com/colinCC888/testing_scripts_hpml_group8) |
| Experiment-tracking dashboard | [Team 8 on CoreWeave W&B](https://forge.coreweave.com/wandb/hpml-group-8) |
| Final report | [Final report (PDF)](deliverables/Optimizing_On_Device_Language_Models_for_Real_Time_Text_Translation%20%281%29.pdf) |
| Final presentation | [Final presentation (PDF)](deliverables/Optimizing%20On-Device%20Language%20Models%20for%20Real-Time%20Text%20Translation.pptx.pdf) |

The report and presentation in `deliverables/` are the final project deliverables.

## 1. Problem Statement

We optimize inference for offline Chinese–English text translation using Gemma 4 E2B on an 8 GB Raspberry Pi 5, a proxy for a resource-constrained wearable translation device. Long prefill and autoregressive decoding latency make conversational translation impractical. Our goal is to achieve time to first token (TTFT) of at most 7.8 seconds and decode throughput of at least 8 tokens/s while preserving translation quality (chrF++), matching Google's published benchmark on a 16 GB Pi 5. We investigate CPU and GPU execution, memory traffic during decoding, and ways to reduce the number and cost of sequential decoding passes.

## 2. Model and Setup

- **Model:** Gemma 4 E2B IT, with 2.3 billion effective parameters (5.1 billion including embeddings). Google's [official LiteRT-LM package](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) uses mixed INT2/INT4/INT8 weights.
- **Framework:** Google LiteRT-LM with CPU (XNNPACK) and GPU (Vulkan/Mesa V3DV) backends. Native CPU profiling used LiteRT-LM 0.17.1 and the MTP evaluation used 0.18.1. Distillation used Unsloth/LoRA and vLLM, with LiteRT Torch 0.10.0 and LiteRT Quantizer 0.12.0 for export and quantization.
- **Hardware:** Raspberry Pi 5, 8 GB RAM, quad-core Arm Cortex-A76 CPU (2.4 GHz), Broadcom VideoCore VII integrated GPU, 64-bit Linux. Distillation and quantization-aware training (QAT) used one NVIDIA A100 40 GB GPU.
- **Inference configuration:** Batch size 1, greedy decoding, four CPU threads, a 256-token output budget and a 4,096-token initial context capacity, reduced to 1,024 tokens for final MTP experiments.
- **Changes from upstream:** Custom post-training quantization (PTQ) recipes, sequence-level distillation from Gemma 4 12B IT, QAT, KV-cache capacity tuning, MTP integration for the blockwise INT4 model, and optimized INT2 kernel dispatch in XNNPACK.

| Dataset | Role and size used in the project | Source / license |
| --- | --- | --- |
| IWSLT 2017 TED | Official test split for translation evaluation. The final kernel experiment used a dedicated holdout of 100 sentences per direction from the training archive. Dev2010 (200 pairs per direction) was used for tuning. | [IWSLT 2017](https://huggingface.co/datasets/IWSLT/iwslt2017), CC BY-NC-ND 4.0 |
| WMT24++ | English → Simplified Chinese test data from a multilingual benchmark covering 55 languages and dialects. The PTQ screen used the first 100 inputs. | [WMT24++](https://huggingface.co/datasets/google/wmt24pp), Apache 2.0 |
| IWSLT 2017 train + News-Commentary v18.1 | 20,000 sampled training pairs across both directions and corpora. Exact overlaps with development and test sets were removed. Gemma 4 12B IT generated the distillation targets. | [IWSLT 2017](https://huggingface.co/datasets/IWSLT/iwslt2017), [News-Commentary v18.1](https://data.statmt.org/news-commentary/v18.1/training/) |

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** On the Pi 5 CPU, the official model with four threads, MTP disabled, 128 input tokens and 64 output tokens achieved median TTFT of 1.195 s and decode throughput of 8.61 tokens/s. Prefill averaged 1.10 s and decode averaged 7.48 s, or 87.2% of total inference time.
- **CPU bottleneck:** During decode, IPC fell from 1.48 to 0.86, backend stalls increased from 58.6% to 71.2%, and the last-level cache read-miss rate increased from 51.0% to 90.8%. Three weight-unpacking and dot-product loops accounted for 61.2% of sampled decode cycles. This evidence points to memory traffic and kernel efficiency as the main optimization targets.
- **GPU bottleneck:** Perfetto revealed sustained V3D GPU execution, including jobs lasting roughly 480 ms in the baseline and 600 ms after quantization/distillation. The GPU was slower than the CPU in translation sweeps. The traces establish sustained GPU-side work but cannot resolve the underlying arithmetic, bandwidth or operator-level bottlenecks.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Lower-bit weights reduce data traffic during decode. | Compare channelwise INT4, dynamic INT8, blockwise-32 INT4 and Hadamard INT4. | Faster decode with a potential quality trade-off. | Blockwise-32 improved chrF++ by about 1 point over the official model in the configuration sweep, at 28% lower decode throughput. |
| Distillation can recover quality lost through INT4 quantization. | Distill Gemma 4 12B into E2B, then apply QAT to fully connected weights. | Increase chrF++ while retaining a compact model. | QAT recovered 2.77 chrF++ points over PTQ at the same 2.60 GB size. |
| Verifying multiple proposed tokens in one target-model pass reduces sequential decode work. | Enable MTP using Google's assistant model. | Reduce translation latency while preserving greedy outputs. | MTP reduced mean completion time for both the official and Q3 models, with identical translations. |
| Four verification rows trigger redundant work in the eight-row INT2 microkernel. | Dispatch eligible XNNPACK MLP projections with 2–4 rows to the existing four-row kernel. | Reduce verification compute without changing numerical outputs. | Additional mean latency reductions of 4.10% (ZH → EN) and 4.57% (EN → ZH) over native MTP. |

## 4. Results Summary

### Final CPU optimization (official Gemma 4 E2B)

The headline experiment uses 100 held-out TED sentences per direction, the XNNPACK CPU backend and a fixed 1,024-token context for the MTP and dispatch ablation.

| Metric | Baseline | Optimized | Change |
| --- | ---: | ---: | ---: |
| ZH → EN mean latency (MTP + optimized dispatch) | 3.147 s | 2.235 s | −28.97% |
| EN → ZH mean latency (MTP + optimized dispatch) | 3.278 s | 2.776 s | −15.32% |
| ZH → EN mean latency (native MTP → optimized dispatch) | 2.331 s | 2.235 s | −4.10% |
| EN → ZH mean latency (native MTP → optimized dispatch) | 2.908 s | 2.776 s | −4.57% |
| Mean latency (4,096 → 1,024 context) | 4.508 s | 3.368 s | −25.28% |
| Decode throughput (4,096 → 1,024 context) | Reference | 1.292× reference | +29.19% |
| Exact translation matches (MTP + dispatch) | 200 reference outputs | 200/200 identical outputs | 100% match |

### MTP comparison on the official model and Q3

Mean completion time across 200 matched inputs per direction, with MTP disabled and enabled on the same model export.

| Model / direction | MTP off | MTP on | chrF++ (both settings) |
| --- | ---: | ---: | ---: |
| Official / ZH → EN | 2.75 s | 2.18 s | 43.84 |
| Q3 / ZH → EN | 4.42 s | 3.18 s | 44.27 |
| Official / EN → ZH | 4.76 s | 4.51 s | 31.58 |
| Q3 / EN → ZH | 8.08 s | 7.19 s | 31.35 |

### Quantization and quality

| Metric | Baseline | Optimized | Change |
| --- | ---: | ---: | ---: |
| IWSLT ZH → EN chrF++ (official → Q3 blockwise INT4) | 40.64 | 40.93 | +0.29 |
| IWSLT ZH → EN median latency (official → Q3) | 4.11 s | 3.71 s | −0.40 s |
| WMT24++ EN → ZH chrF++ (official → Q3) | 31.65 | 32.08 | +0.43 |
| WMT24++ EN → ZH median latency (official → Q3) | 9.76 s | 12.16 s | +2.40 s |
| Mean dev2010 chrF++ (distilled PTQ → distilled QAT) | 24.67 | 27.44 | +2.77 |
| Model file size (distilled INT8 → distilled QAT INT4) | 5.07 GB | 2.60 GB | −49% |

**Measurement method**

- CPU profiling used three native benchmark repetitions and three separate prefill/decode timing runs, excluding initialization and warm-up.
- The PTQ screen used 100 matched inputs per direction, four CPU threads, batch size 1, one measured pass and MTP disabled. Only Q0 enforced the 256-token cap in the historical comparison. Q2 failed during warm-up.
- The MTP screen used 200 matched inputs per direction with the same export for each on/off comparison. The final dispatch experiment used 100 held-out TED inputs per direction at a fixed context capacity. The preceding KV-cache experiment alternated execution order across ten paired blocks.
- Distillation and QAT development metrics used 200 IWSLT dev2010 pairs per direction on the training VM. The INT4 PTQ/QAT values above are from exported LiteRT-LM models evaluated on its CPU.
- The pipeline measures wall-clock latency and client TTFT using a monotonic clock, excludes warm-up requests from chrF++ and records native token timing when the engine supplies it. Client TTFT measures time to first streamed text.

**Headline result:** On the 8 GB Raspberry Pi 5, MTP plus optimized INT2 kernel dispatch reduced mean translation latency by 28.97% for Chinese → English and 15.32% for English → Chinese, preserving all 200 greedy translations.

## 5. Repository Structure

```text
.
├── README.md
├── requirements.txt                  # Python, LiteRT-LM and W&B dependencies
├── SETUP.md                         # Machine-specific paths and W&B setup
├── PI_GPU_OPERATOR_PROFILING.md      # Pi V3D / Perfetto profiling guide
├── configs/
│   ├── pi/                          # Pi smoke, GPU and quantization comparisons
│   ├── setups/                      # Machine and model comparison templates
│   └── translation_*.json           # Translation and sweep workloads
├── pipeline/
│   ├── __main__.py                   # Main experiment runner
│   ├── experiment_config.py         # Configuration and trial expansion
│   ├── data.py                      # Dataset download, normalization and checks
│   ├── inference.py                 # Native server lifecycle and streaming
│   ├── metrics.py                   # chrF++ and timing statistics
│   ├── profiling.py                 # GPU capture and telemetry
│   ├── cpu_profiling_main.py        # CPU profiling and telemetry
│   └── wandb_benchmark.py           # W&B logging and comparison tables
├── quantization/                    # Export, PTQ recipes, downloads and evaluation
│   └── results/pi5-interim-n100/    # Recorded PTQ CSV and figures
├── distillation/                     # Teacher generation, student training and QAT
├── kv-cache-study/                  # Fixed-token context-capacity experiments
│   ├── reports/                     # Historical sweep summary
│   └── translation/                # Paired real-translation context study
├── speculative_decoding/            # Q3 re-export, MTP benchmarks and INT2 kernels
│   └── results/                     # Recorded Q3 and final five-arm measurements
├── archive/
│   └── cpu-inference-profiling/      # Raw CPU data, analysis, figures and traces
├── sweep_2bearchived/                # Earlier translation/sweep pipeline
└── deliverables/                    # Final report and presentation PDFs
```

The main entry point is `python -m pipeline`. It expands a JSON configuration into trials, launches a native LiteRT-LM server per trial, runs prepared translation prompts, saves predictions and telemetry, scores the outputs, creates comparison reports and optionally logs to W&B.

## 6. How to Reproduce

### 6.1 Environment

Run from the root of a checkout on 64-bit Linux (preferably the Raspberry Pi 5 for the reported measurements). Use Python 3.12 or another version with compatible dependency wheels. The archived native CPU profiling environment used Python 3.13.5 and LiteRT-LM 0.17.1.

```bash
git clone https://github.com/colinCC888/testing_scripts_hpml_group8.git
cd testing_scripts_hpml_group8
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

litert-lm import \
  --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm \
  gemma-4-E2B-it.litertlm gemma-4-E2B-it.litertlm
litert-lm list
```

Confirm that the registered model ID and actual model path match the chosen JSON configuration. Use a separate setup file to override paths or settings for your machine. See [SETUP.md](SETUP.md) for local CPU runs, including macOS and WSL. Linux `perf`, Perfetto's `tracebox` and `trace_processor_shell` are additional system dependencies for native profiling.

### 6.2 Data

```bash
python -c "from pathlib import Path; from pipeline.data import prepare; prepare(Path('data/prepared'))"
```

This downloads the official IWSLT zh→en test split and WMT24++ en→zh_CN segments, excludes blank pairs and WMT bad-source rows, and saves JSONL plus a manifest containing dataset revisions, counts and checksums. Set `limit_per_dataset` in the experiment JSON to choose a fixed subset. The pipeline also prepares the data automatically when `prepare_if_missing` is true.

### 6.3 Baseline and Optimized Runs

Start with the Pi CPU smoke test, using a local setup override to disable W&B while validating inference.

```bash
cat > configs/setups/local-pi.json <<'JSON'
{"wandb": {"mode": "disabled"}}
JSON
python -m pipeline --config configs/pi/pi-smoke.json \
  --setup configs/setups/local-pi.json --out runs/smoke --dry-run
python -m pipeline --config configs/pi/pi-smoke.json \
  --setup configs/setups/local-pi.json --out runs/smoke
```

Adjust `models.cpu-baseline.path` and `models.cpu-baseline.id` to match your registered model. The smoke test uses one IWSLT example, one warm-up request, four CPU threads, and local profiling. For published experiments, select online W&B mode in the setup and authenticate as described in Section 7.

| Experiment | Configuration / instructions |
| --- | --- |
| CPU/GPU and quantized-model comparison | [configs/pi/pi-quantized-comparison.json](configs/pi/pi-quantized-comparison.json). Import the required quantized models, update paths/aliases and set the sample count. |
| Build/download PTQ variants | [quantization/README.md](quantization/README.md) covers float export, quantization recipes, downloads and model registration. |
| KV-cache capacity | [configs/translation_sweep.json](configs/translation_sweep.json) compares 1,024 and 4,096 tokens. Use local profiling and a machine-specific setup. For the final report's paired real-translation results, see the [context study](kv-cache-study/translation/README.md). |
| Distillation and QAT | Follow the [distillation guide](distillation/README.md) for teacher generation, student training, export and QAT. |
| MTP and custom runtime | Follow the [speculative decoding guide](speculative_decoding/README.md) for the Q3 verification re-export, optimized XNNPACK build and five-arm latency ablation. |

The repository includes the implementation and reproduction steps for distillation, the Q3 verification re-export, the XNNPACK dispatch modifications and the final translation latency experiments. See the guides above for the model artifacts, runtime build and hardware prerequisites.

### 6.4 Evaluation

The main pipeline computes corpus-level chrF++ (SacreBLEU, character order 6, word order 2, β = 2) over saved predictions, with scores from 0 to 100. Use identical input IDs, the same reference translations and the same generation settings for each configuration. Incomplete runs retain failed requests and partial scores separately. Confirm the runtime enforces the requested output budget and reports its available token counts.

For each run, inspect these generated files:

| Output in `runs/<experiment>/` | Contents |
| --- | --- |
| `manifest.json` | Resolved configuration, model and dataset identity, trial status and artifact hashes |
| `summary.json` | Metrics across trials and datasets |
| `trials/<trial-id>/predictions.jsonl` | Source, reference, generated translation, timings and request status |
| `trials/<trial-id>/summary.json` | Per-dataset chrF++, latency, throughput, profiling and telemetry |
| `trials/<trial-id>/telemetry.csv` | CPU/RAM and available device telemetry |
| `comparison_summary.json`, `comparison_bars.png` | Comparison results when using the multi-model schema |

### 6.5 Profiling

For CPU profiling, reproduce the checked-in reference report locally using its packaged measurements:

```bash
cd archive/cpu-inference-profiling
python -m pip install -r requirements-analysis.txt
python scripts/reproduce_results.py
cd ../..
```

For fresh CPU measurements, follow [the CPU reproduction guide](archive/cpu-inference-profiling/docs/REPRODUCING.md). For native GPU profiling on the Raspberry Pi, configure Perfetto and the V3D Vulkan driver as described in [PI_GPU_OPERATOR_PROFILING.md](PI_GPU_OPERATOR_PROFILING.md).

```bash
python -m pipeline --config configs/pi/pi-gpu-baseline.json \
  --setup configs/setups/local-pi.json --out runs/pi-gpu-profile
```

Open `trace.perfetto-trace` in [Perfetto UI](https://ui.perfetto.dev/) and inspect the V3D dispatch events, CPU scheduling and translation request spans. Validate GPU attribution and trace coverage before interpreting results.

### 6.6 Quickstart: Recompute the Final Report Results

Recompute the published paired translation measurements from the saved results on a local machine:

```bash
python -m pip install 'numpy>=1.26,<3'
python kv-cache-study/translation/analyze.py
python -m speculative_decoding.benchmarks.analyze q3
python -m speculative_decoding.benchmarks.analyze final
```

For fresh measurements on a Raspberry Pi, follow the [speculative decoding reproduction guide](speculative_decoding/README.md).

#### Run a Context and MTP Comparison Through the Shared Pipeline

On the Pi, after Sections 6.1–6.2, generate a configuration with three aliases of the same registered official model. The resulting smoke-level comparison can be expanded to 100 inputs per dataset. Use a runtime and model package that support speculative decoding.

```bash
python - <<'PYCODE'
import json
from copy import deepcopy
from pathlib import Path

config = json.loads(Path("configs/pi/pi-smoke.json").read_text())
baseline = config["models"]["cpu-baseline"]
baseline["engine"]["command"][0] = "litert-lm"

config["models"] = {}
for alias, capacity, mtp in [
    ("cpu-baseline", 4096, False),
    ("cpu-small-kv", 1024, False),
    ("cpu-mtp", 1024, True),
]:
    entry = deepcopy(baseline)
    entry["max_num_tokens"] = capacity
    entry["engine"]["speculative_decoding"] = mtp
    config["models"][alias] = entry

config["data"].update(directory="../data/prepared",
                      datasets=["iwslt2017", "wmt24pp"], limit_per_dataset=2)
config["wandb"] = {"mode": "disabled"}
Path("configs/local-mtp.json").write_text(json.dumps(config, indent=2))
PYCODE

python -m pipeline --config configs/local-mtp.json --out runs/context-mtp --dry-run
python -m pipeline --config configs/local-mtp.json --out runs/context-mtp
```

Inspect the trial manifests for speculative-decoding runtime evidence and compare the predictions across aliases. To test the optimized INT2 dispatch, add another 1,024-token MTP-enabled alias pointing to the modified XNNPACK runtime. The quickstart uses IWSLT ZH → EN and WMT24++ EN → ZH; the headline latency ablation uses the dedicated bidirectional TED holdout from the report.

**Checkpoints:** [Google's official Gemma 4 E2B LiteRT-LM model](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) and the team's [PTQ variants](https://huggingface.co/supmine/gemma4-e2b-quant-variants) (access may be required).

## 7. Experiment Tracking

- **Platform:** Weights & Biases on CoreWeave Forge.
- **Dashboard:** [HPML Group 8](https://forge.coreweave.com/wandb/hpml-group-8).
- **Configured project views:** [Test](https://forge.coreweave.com/wandb/hpml-group-8/Test) and [GPU profiling](https://forge.coreweave.com/wandb/hpml-group-8/gpu-profiling).
- **Run identification:** Compare model aliases, model IDs/hashes, engine settings, backend, context capacity and CPU thread count. Runs are grouped by experiment ID; multi-model configurations publish a sweep overview with comparison tables and plots.
- **Authentication:** Configure the project URL and `wandb.mode: "online"` in a local setup, then authenticate with `python -m pipeline --config configs/pi/pi-smoke.json --setup configs/setups/local-pi.json --login`. See [SETUP.md](SETUP.md). Use `offline` or `disabled` for local-only experiments.

Reference results are also available as [CPU profiling tables, figures and traces](archive/cpu-inference-profiling/results/reference-2026-10-21/) and the [PTQ comparison](quantization/results/pi5-interim-n100/). Dashboard visibility and access depend on the team's W&B project settings.

## 8. Correctness, Trade-offs and Observations

**Correctness and quality checks:** Evaluate matched input/reference pairs with corpus chrF++ and compare greedy output strings directly for performance-only changes. The smaller KV cache preserved all 200 translations in the capacity experiment. MTP on/off produced identical translations for all 400 inputs for each tested package (1,600 requests total). The final optimized dispatch likewise preserved all 200 held-out outputs. [Final report, Sections 4.5–4.7 and Appendix B](deliverables/Optimizing_On_Device_Language_Models_for_Real_Time_Text_Translation%20%281%29.pdf).

- **CPU vs. GPU:** GPU traces showed sustained execution, while translation sweeps favored the Pi CPU. CPU counters and weight-unpacking hotspots motivated memory-traffic reductions and MTP.
- **Context and MTP:** A smaller context reduced overhead, and speculative decoding plus four-row INT2 dispatch cut mean completion time. The final optimization increased first-text latency by about 59 ms in both directions.
- **PTQ:** Blockwise INT4 recovered quality relative to channelwise INT4. The official model remained the fastest in the quantization sweep at 8.56 decode tokens/s. Blockwise-32 achieved 38.29 chrF++ versus the official model's 37.28 in that sweep. Hadamard rotation increased computational cost, and Q2 ran out of memory during warm-up.
- **Distillation/QAT:** Distillation alone gained 0.19 mean chrF++ points on dev2010 over base E2B. QAT recovered 2.77 of the 3.22 points lost to channelwise INT4 quantization while retaining a 2.60 GB model. The A100's memory capacity limited QAT to fully connected weights.
- **Kernel trade-offs:** A narrower single-row INT4 kernel gave no consistent gain on Gemma's shapes. YNNPACK with XNNPACK fallback lowered latency in a small trial but changed outputs and reduced chrF++. The targeted INT2 dispatch optimization used XNNPACK alone.


## 9. AI Use Disclosure

*To be completed by the team per the HPML AI Use Policy on CourseWorks.*

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [ X] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |

Colin- Used Claude to assist me in automatically generating  the configs and logging to wandb code, as well as code for the testing harness.

Shreya- Used AI for testing/validation code for benchmarking and profiling pipeline

Yutong- •⁠  ⁠Analyzing low-level LiteRT-LM and XNNPACK implementations to identify MTP kernel optimization opportunities.
• ⁠Designing model re-exports for MTP support, integrating Google’s drafter, and exploring drafter distillation.
•⁠  ⁠rganizing experimental scripts and managing Git commits and repository updates.

Supanart - Used AI for creating the training script for distillation and qat and let it running the experiment and plotting the result



By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

## 10. License and Citation


```bibtex
@misc{team8_2026_hpml,
  title  = {Optimizing On-Device Language Models for Real-Time Text Translation},
  author = {Barnsongkit, Supanart and Huang, Brian and Joshi, Shreya and Lam, Colin and Qin, Yutong},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/colinCC888/testing_scripts_hpml_group8}
}
```

**Contact:** Open a [GitHub issue](https://github.com/colinCC888/testing_scripts_hpml_group8/issues).
