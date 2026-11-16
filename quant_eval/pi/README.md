# quant_eval/pi — evaluate the quantized Gemma 4 E2B variants on the Raspberry Pi 5

Runs on the Pi, from the repo root. Uses the team's existing pipeline unchanged
(`sweep/run_all.py`, `sweep/evaluate_translations.py`, `quantization/quick_eval.py`), with one
fixed config for every model so the model file is the only variable. Settings: `config.env`.

| Step | Script | What it does | Time |
|---|---|---|---|
| 0 | `00_prepare_data.sh` | IWSLT2017 zh→en test + WMT24++ en→zh into `sweep/data/prepared` (once) | minutes |
| 1 | `01_fetch_variants.sh` | download variants + `manifest.json` from HF, check sha256 | depends on network (~2.6–5 GB each) |
| 2 | `02_register_models.sh` | `litert lm import` each file as `gemma4_e2b_<name>`; writes `models.tsv` | minutes |
| 3 | `03_quick_eval.sh` | first 50 sentences per dataset, all models, chrF++ Δ vs official | ~10–20 min per model |
| 4 | `04_full_eval.sh [names…]` | benchmark (5 runs) + chrF++ on first 200 sentences per dataset + telemetry; then `summarize.py` | ~1.5–2 h per model |

```bash
hf auth login                       # read token for the private variants repo
quant_eval/pi/00_prepare_data.sh
quant_eval/pi/01_fetch_variants.sh
quant_eval/pi/02_register_models.sh       # check the printed `litert lm list`
quant_eval/pi/03_quick_eval.sh            # drop variants that are clearly broken
quant_eval/pi/04_full_eval.sh             # long; run inside tmux so SSH drops don't kill it
```

Outputs (git-ignored): `results/quick_eval/summary.csv`, `results/full/<model>/…`,
`results/pi_summary.csv`, `results/pareto_iwslt2017.png`, `results/pareto_wmt24pp.png`.
W&B runs go to `hpml-group-8/gemma4-e2b-quantization` (offline by default on the Pi;
`wandb sync sweep/wandb/offline-run-*` to upload, or `WANDB_MODE=online quant_eval/pi/04_full_eval.sh`).

## Before the first run
- `OFFICIAL_ID` / `OFFICIAL_PATH` in `config.env` must match how the official model is registered
  (`litert lm list`). Defaults follow `sweep/run_all.py`.
- Free disk: the downloaded variants (~25 GB for 8) and `litert lm import` may copy each file again.
  Check `df -h` after step 1.
- Time estimates assume ~5–8 decode tok/s on the Pi 5 CPU; `wo_fp16` will be slower and may not fit
  in RAM on an 8 GB Pi.
