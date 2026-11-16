# quant_eval/colab — chrF++ sweep of the variants on Colab (accuracy only)

`colab_chrf_sweep.ipynb` + `chrf_sweep.py` translate the same sentences with the official model and
every variant, and score chrF++ on IWSLT2017 test (zh→en) and WMT24++ (en→zh). Prompt, data rows and
chrF++ settings are imported from `sweep/evaluate_translations.py` and `sweep/prepare_datasets.py`,
so scores match the Pi pipeline's definitions. Speed measured on Colab is not reported.

- Upload the notebook to Colab, T4 runtime, secrets `HF_TOKEN` + `WANDB_API_KEY`.
- Cell 4 asks for `chrf_sweep.py`, `sweep/evaluate_translations.py`, `sweep/prepare_datasets.py`.
- Cell 7 times 10 sentences and prints the finish time for the chosen limits (and GPU-vs-CPU agreement).
- Predictions are written to Google Drive per sentence; re-running resumes.
- Output: `chrf_summary.csv` (chrF++, Δ vs official, 95% CI, paired-bootstrap p-value) on Drive and in W&B
  (`hpml-group-8/gemma4-e2b-quantization`, group `colab-chrf-sweep`, one run per model).

Subset = the first N sentences of each set (same convention as `--eval-limit` on the Pi), so Colab and
Pi scores on the same N are directly comparable. Note the first IWSLT sentences come from a few TED talks.
