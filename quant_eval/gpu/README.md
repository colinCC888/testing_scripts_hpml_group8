# quant_eval/gpu — chrF++ sweep on a rented NVIDIA GPU (vast.ai, RTX 5090)

`run_chrf.py` is a single file. One command prepares the data, downloads Google's official
`.litertlm` plus our quantized variants, translates every sentence with LiteRT-LM (GPU if it
works, otherwise CPU), and writes the chrF++ table. It needs no other repo files.

## What gets evaluated

| Dataset | Direction | Sentences used | Full size |
|---|---|---|---|
| IWSLT2017 test (TED talks) | zh → en | first **1,000** | 8,549 |
| WMT24++ `en-zh_CN` | en → zh | all **960** | 998 rows − 38 flagged `is_bad_source` |

Per model that is **1,960 translations**.
- Output limit is 256 tokens, the same as the Pi and Colab runs. Reference lengths measured with
  the Gemma 4 tokenizer:

  | | n | p50 | p90 | p99 | max | > 240 |
  |---|---|---|---|---|---|---|
  | WMT24++ zh references | 960 | 30 | 101 | 160 | 234 | 0 |
  | IWSLT en references, first 1,000 | 1,000 | 18 | 40 | 74 | 100 | 0 |
  | IWSLT en references, all test | 8,549 | 18 | 42 | 78 | 110 | 0 |

  The first-1,000 IWSLT subset has the same length distribution as the full test set. Any output
  that still hits the limit is flagged `truncated`.
- Official + 8 variants = **17,640** translations.
- With `--float` (FP32 export added) = **19,600** translations.

Rows and ids are identical to `sweep/prepare_datasets.py`. The prompt (`make_prompt`) and chrF++
settings (`char_order=6, word_order=2, beta=2`) are copied verbatim from
`sweep/evaluate_translations.py`. Decoding is greedy (top_k=1) with thinking off, and each sentence
starts a fresh conversation.

Models: `official` (`litert-community/gemma-4-E2B-it-litert-lm`) is the baseline, followed by `g_mixed48 dyn_w8 wo_w4
g_mixed48_b32 g_mixed48_hr dyn_w4_all wo_fp16 dyn_w2_b32` from `supmine/gemma4-e2b-quant-variants`.
With `--float`, the FP32 export is added too.

## 1 · Rent the machine (vast.ai)

- **GPU:** 1× RTX 5090. The NVIDIA driver must be 570 or newer (Blackwell).
- **Environment variable:** `NVIDIA_DRIVER_CAPABILITIES=all`. This is required. Without it the
  container has no Vulkan, so LiteRT-LM cannot use the GPU and the run falls back to CPU. LiteRT-LM
  has no CUDA backend; its GPU path on Linux is Vulkan.
- **Disk:** at least 80 GB. The variants take about 25 GB, plus ~10 GB for FP32 and the HF cache.
- **CPU and RAM:** at least 16 cores and 32 GB RAM, so the CPU fallback is not slow.
- **Image:** any Ubuntu 22.04/24.04 image with Python 3.10+, such as the PyTorch or CUDA templates.

## 2 · API keys (do this yourself, before starting Claude Code)

The keys are only read from environment variables. Don't paste them into chat, a file, or a git
commit.

```bash
export HF_TOKEN=hf_xxx            # https://huggingface.co/settings/tokens -> fine-grained, READ only
export WANDB_API_KEY=xxxx         # https://wandb.ai/authorize   (only needed with --wandb)
claude                            # start Claude Code from this same shell so it inherits them
```

- `HF_TOKEN` is only needed if `supmine/gemma4-e2b-quant-variants` is private. The datasets and the
  official model are public.
- You can also put both keys in the vast.ai template's environment variables. Anyone with access to
  the host can see them, so use a read-only token and revoke it when the rental ends.
- To check a key exists without printing it: `python -c "import os;print(bool(os.getenv('HF_TOKEN')))"`.

## 3 · Run

```bash
apt-get update && apt-get install -y vulkan-tools libvulkan1 tmux
pip install litert-lm-api sacrebleu huggingface_hub pyarrow nvidia-ml-py psutil wandb

python run_chrf.py --check                       # 1 min: is the GPU usable through Vulkan?
python run_chrf.py --float --calibrate           # ~5 min: ETA + GPU-vs-CPU agreement on 20 sentences
tmux new -d -s chrf 'python run_chrf.py --float --wandb 2>&1 | tee -a chrf_run.log'
tail -f chrf_run.log                             # progress; Ctrl-C only stops tail, not the run
```

The sweep is **resumable**. After a crash or disconnect, run the same command again and it skips
the sentences already in `chrf_out/`.

Reading the `--calibrate` output:
- **GPU vs CPU identical ≥ 18/20:** GPU numerics match the CPU well; use the GPU.
- **Fewer than that:** run calibrate again with `--gpu-activation float32`. If they still differ a
  lot, either use `--backend cpu`, or keep the GPU and state in the report that the scores come from
  GPU inference.

## 4 · What is recorded

| Where | What |
|---|---|
| `chrf_out/chrf_summary.csv` | **Main result.** Per model × dataset: chrF++, Δ vs official, 95% CI, paired-bootstrap p-value (1,000 samples), empty outputs, backend |
| `chrf_out/<model>/<dataset>.jsonl` | Every sentence: source, reference, prediction, latency, **TTFT**, **prefill/decode tokens and tok/s** (LiteRT-LM's own benchmark counters), output tokens, truncated flag, **GPU energy (J)** |
| `chrf_out/perf_summary.csv` | Per model × dataset: latency p50/p95, TTFT p50, prefill/decode tok/s p50, truncations, **J/sentence and J/token**, engine load time, **peak VRAM**, mean GPU util/power, peak process RAM |
| `chrf_out/<model>/session_stats.jsonl` | Per run session: load time, peak VRAM, GPU util/power/temp, process RAM/CPU |
| `chrf_out/machine.json`, `run_config.json` | GPU, driver, CPU, `litert-lm-api` version, all flags, dataset manifest (HF revisions + sha256) |
| W&B (`--wandb`) | `hpml-group-8/gemma4-e2b-quantization`, group `gpu-chrf-sweep`: one run per model (per-sentence latency/TTFT/tok/s/energy, GPU and RAM time series, running chrF++), plus a `chrf_summary` run with the tables |

**Adding models evaluated elsewhere.** `quant_eval/colab/colab_hf_bf16_baseline.ipynb` produces the
unquantized bf16 Hugging Face baseline in the same format. Copy its folder to `chrf_out/hf_bf16/`, then
run `python run_chrf.py --summarize-only`. This needs no downloads and no GPU. It scores every folder in
`chrf_out/` on the same sentences against `official`.

Speed and energy measured here are **RTX 5090 numbers, not Pi numbers**. In the report, use them
only to compare variants on this GPU. Pi speed comes from `quant_eval/pi/`.

When the run ends, get the whole `chrf_out/` folder off the instance **before destroying it**. See
step 8 below: either scp it to the Mac, or have Claude Code upload it to a private HF dataset repo.
Then make the plots from it.

---

## Instructions for Claude Code

You are running this evaluation for the user. Follow these steps in order:

1. **Secrets.** Never print, echo, `cat`, or log `HF_TOKEN` or `WANDB_API_KEY`, and never write them
   to a file. Check that they exist with `bool(os.getenv(...))` only. If `HF_TOKEN` is missing and
   the variant download fails with 401/403, stop and ask the user to export it in the shell. Don't
   ask them to paste it into chat.
2. **Setup.** Install the packages from section 3. Run `python run_chrf.py --check`.
   - If it does not say `GPU via Vulkan: OK`, report the output and the value of
     `NVIDIA_DRIVER_CAPABILITIES`.
   - Ask whether to continue on CPU or recreate the instance with `NVIDIA_DRIVER_CAPABILITIES=all`.
     Don't try to repair the driver.
3. **Calibrate.** Run `python run_chrf.py --float --calibrate` and report three things: s/sentence
   per dataset, the ETA, and GPU-vs-CPU identical count. If identical < 18/20, rerun with
   `--gpu-activation float32` and report both.
   - If the user is not there to answer, pick the setting with the higher agreement and say which
     you chose.
4. **Run** the full sweep inside tmux, exactly as in section 3. Add `--gpu-activation float32` if
   step 3 chose it. Don't change `--limit-iwslt`, `--limit-wmt`, or the scoring code. Leave
   `--max-tokens` at its default of 256 (same as the Pi and Colab runs).
5. **Watch** `chrf_run.log` every ~15 minutes. On a crash, rerun the same command; it resumes. If a
   model fails to load on GPU, it falls back to CPU automatically. That is expected for some
   variants, e.g. int2 `dyn_w2_b32`.
6. **Report** when done, by pasting `chrf_out/chrf_summary.csv` and `chrf_out/perf_summary.csv`
   and noting:
   - which models ran on CPU instead of GPU (`backend` column)
   - any model with many `truncated` or `empty` outputs
   - total wall time
7. Don't delete `chrf_out/`. Archive it: `tar czf chrf_out.tgz chrf_out chrf_run.log`.
8. **Deliver the results.** You cannot reach the user's computer from this instance. Do whichever
   the user asks for:
   - **(a) The user pulls them from their Mac (default).** Print the exact command for them to run,
     filling in this instance's SSH port and IP from `vastai`/the user:
     `scp -P <PORT> root@<IP>:$(pwd)/chrf_out.tgz ~/Documents/Columbia/hpml/testing_scripts_hpml_group8/quant_eval/gpu/`
   - **(b) Through Hugging Face.** This only works if the user exported a token with **write**
     access as `HF_TOKEN`. Upload to a private dataset repo:
     `hf repo create supmine/gemma4-e2b-chrf-results --repo-type dataset --private -y` (skip if it
     already exists), then
     `hf upload supmine/gemma4-e2b-chrf-results chrf_out.tgz vast_5090/chrf_out.tgz --repo-type dataset`.
     On the Mac they then run
     `hf download supmine/gemma4-e2b-chrf-results vast_5090/chrf_out.tgz --repo-type dataset --local-dir quant_eval/gpu/`.
   - Before telling the user it is safe to destroy the instance, check one thing: the file has
     reached its destination (they confirm the scp, or `hf` lists the uploaded file).
