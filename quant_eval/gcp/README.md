# quant_eval/gcp: chrF++ of all variants on a GCP CPU VM

This folder runs the LiteRT-LM accuracy sweep **on CPU**, the same kind of backend as the Raspberry Pi,
on a Google Cloud VM. It covers Google's official `.litertlm` and our 8 quantized variants, on the
full evaluation set. A CPU backend computes like the Pi. In particular, the `dyn_*` variants really
quantize activations to int8 at runtime, which the GPU backend may not do.

The unquantized bf16 baseline is not run here. It runs on a Colab L4:
`quant_eval/colab/colab_hf_bf16_baseline.ipynb`. GCP free-trial accounts cannot use GPUs.

| Dataset | Direction | Sentences |
|---|---|---|
| IWSLT2017 test | zh → en | first 1,000 (of 8,549) |
| WMT24++ `en-zh_CN` | en → zh | all 960 (998 − 38 `is_bad_source`) |

That is 1,960 sentences × 9 models = **17,640 translations**. The prompt, data rows and chrF++ settings
are identical to `sweep/` (copied verbatim into `run_chrf.py`). Decoding is greedy with thinking
off, the output limit is 256 tokens, and every sentence starts a fresh conversation.

## Files

| File | Runs on | Purpose |
|---|---|---|
| `config.env` | – | VM name, zone, machine type, folders. **Edit first.** |
| `vm.sh` | Mac | `create`, `push`, `setup`, `ssh`, `status`, `stop`, `delete` |
| `run_chrf.py` | VM | The evaluation (same file as `quant_eval/gpu/run_chrf.py`) |
| `remote_setup.sh` | VM | Installs tmux and a Python venv with the packages |
| `launch_cpu.sh` | VM | Starts the 3 parallel CPU jobs in tmux (`cpu1`–`cpu3`), with automatic retries |
| `status.sh` | VM | Progress of each job (`./vm.sh status` calls it) |
| `fetch_results.sh` | Mac | Builds the combined table on the VM, copies everything to `results/` here |

## Cost and time

- **Machine:** `c2d-highcpu-32` (32 vCPU, 64 GB), on-demand, roughly $1.5/h. The price shown at
  creation is the real one.
- **Speed:** on a 64-thread EPYC, one process took 2.4 s/sentence (IWSLT) and 7.2 s/sentence (WMT),
  about 2.6 h per model. With 3 jobs in parallel, expect roughly **10–14 h** in total, which is
  **$20–30** out of the $290 credit. Step 4 measures the real speed before you commit.
- Stop or delete the VM as soon as the results are on the Mac. A running VM costs money every hour,
  even when idle.

## How to run

Run all commands from this folder on your Mac (`cd quant_eval/gcp`).

**1. One-time gcloud setup (you, not Claude: it needs a browser).**
```bash
brew install --cask gcloud-cli          # or: brew install --cask google-cloud-sdk
gcloud init                             # log in, pick the project that has the credit
gcloud services enable compute.googleapis.com
gcloud compute regions describe us-east1 --flatten=quotas \
  --format="table(quotas.metric,quotas.limit,quotas.usage)" | grep -E "^CPUS |C2D_CPUS"
```
Both quota limits must be ≥ 32. If they are lower, set `MACHINE="c2d-highcpu-16"` in `config.env`.

**2. Create the VM and install.**
```bash
./vm.sh create
./vm.sh push
./vm.sh setup
```

**3. Hugging Face token (only if `supmine/gemma4-e2b-quant-variants` is private).**
Open `./vm.sh ssh` and type `export HF_TOKEN=hf_...` yourself, in that shell only. Use a read-only
token. Never put the token in a file or send it in a chat. Then do step 4 **in the same shell**.

**4. Download everything and measure the speed (~10 min).**
```bash
cd ~/chrf && . .venv/bin/activate
python run_chrf.py --backend cpu --calibrate
```
This downloads the data and all 9 models into `chrf_work/`, times 10 sentences per dataset with the
official model, and prints an ETA for a single process. With 3 parallel jobs the total is about
40% of that ETA. After this step the token is no longer needed: the jobs run offline.

**5. Start the three jobs.**
```bash
bash ~/chrf/launch_cpu.sh            # on the VM
```
| Job | Models |
|---|---|
| `cpu1` | official, wo_fp16, dyn_w2_b32 |
| `cpu2` | dyn_w8, g_mixed48, g_mixed48_hr |
| `cpu3` | wo_w4, g_mixed48_b32, dyn_w4_all |

Each job gets `nproc/3` threads. Override that with `THREADS=10 bash launch_cpu.sh`. The two slow
models (wo_fp16, dyn_w2_b32) are grouped with official so the three jobs finish at about the same
time. All three write to the same `chrf_out_cpu/`, with one folder per model.

**6. Watch it.** Run `./vm.sh status` from the Mac. It shows the last progress line of each job and
`DONE`, `running` or `STOPPED`. A job that crashes retries itself up to 5 times. If one shows
`STOPPED` without `DONE`, run `bash ~/chrf/launch_cpu.sh` again on the VM. It only restarts
stopped jobs, and those resume where they left off.

**7. Get the results (when all three say `DONE`).**
```bash
./fetch_results.sh
```
This runs `run_chrf.py --summarize-only` on the VM, which builds the combined table with Δ vs official
and p-values. It then copies everything to `quant_eval/gcp/results/` and prints `chrf_summary.csv`.

**8. Delete the VM** once you have checked `results/`: `./vm.sh delete`.

## Results

`results/chrf_out_cpu/`:

| File | Contents |
|---|---|
| `chrf_summary.csv` | **Main table.** Per model × dataset: chrF++, Δ vs official, 95% CI, paired-bootstrap p-value, empty outputs, backend |
| `perf_summary.csv` | Latency p50/p95, TTFT, prefill/decode tok/s, truncations, engine load time, peak RAM. These are VM CPU numbers, **not Pi speed** |
| `<model>/iwslt2017.jsonl`, `<model>/wmt24pp.jsonl` | Every sentence: source, reference, prediction, latency, TTFT, token counts, truncated flag |
| `<model>/session_stats.jsonl` | Per run session: load time, RAM, CPU |
| `machine.json`, `run_config.json` | CPU model, `litert-lm-api` version, flags, dataset manifest (HF revisions + sha256) |

**Adding the bf16 baseline.** Download `hpml_chrf_sweep/hf_bf16/` from Google Drive into
`results/chrf_out_cpu/hf_bf16/`. Then run
`python run_chrf.py --summarize-only --out results/chrf_out_cpu --work results/chrf_work`
on the Mac. This needs no downloads apart from the small datasets. It adds `hf_bf16` to the same
table, scored on the same sentences.

`results/` is git-ignored. Commit only the two summary CSVs and the plots.

---

## Instructions for Claude Code (running on the user's Mac)

You manage the VM from the Mac with `./vm.sh` and `gcloud compute ssh/scp`. Follow these steps in order.

1. **Secrets.**
   - Never print, echo or store `HF_TOKEN` or any other key, and never write one into a file or a
     command line.
   - If a download fails with 401/403, stop and ask the user to do step 3 themselves.
   - Step 1 (gcloud login) is also the user's.
2. **Check before creating.** Run `gcloud config list`, then the quota command from step 1. If the
   quota is < 32, set `MACHINE="c2d-highcpu-16"` in `config.env` and tell the user.
   - Before `./vm.sh create`, tell the user the machine type and that it costs money while it runs.
3. **Steps 2–5.**
   - Step 4 needs the token only if the repo is private. If the user has not done step 3, try step 4
     without it first.
   - After step 4, report:
     - s/sentence for each dataset
     - the single-process ETA, and your estimate for 3 jobs (~40% of it)
4. **Leave the run settings alone.** Don't change `--limit-iwslt`, `--limit-wmt`, `--max-tokens`, the
   model groups or the scoring code.
5. **Watch.** Run `./vm.sh status` about every 30 minutes. If a job is `STOPPED` without `DONE`, rerun
   `launch_cpu.sh` on the VM. If the same model fails to load 5 times, report the error from the
   job's log.
6. **Finish.**
   - When all three are `DONE`, run `./fetch_results.sh`.
   - Show the user `chrf_summary.csv` and point out:
     - any model with many `empty` or truncated outputs
     - the total wall time
   - Run `./vm.sh delete` only after the user confirms the results are fine. Remind them if the VM
     is still running.
