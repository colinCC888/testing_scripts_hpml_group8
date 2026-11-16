# quant_eval — evaluating the quantized Gemma 4 E2B variants

The models are built in `../quantization/` and uploaded to Hugging Face
(`supmine/gemma4-e2b-quant-variants`). Everything that *evaluates* them lives here, one folder per
place it runs. All three use the team's prompt, data rows and chrF++ settings
(`sweep/evaluate_translations.py`, `sweep/prepare_datasets.py`), so the scores are comparable.

| Folder | Runs on | Measures | Entry point |
|---|---|---|---|
| `pi/` | Raspberry Pi 5 (CPU, 4 threads) | **speed** (prefill/decode tok/s, TTFT, RAM) + chrF++ | `pi/00_prepare_data.sh` … `pi/04_full_eval.sh` |
| `gpu/` | any Linux box with an NVIDIA GPU (vast.ai, lab machine, Insomnia) | chrF++ only | `python gpu/run_chrf.py` (one file, no other repo files needed) |
| `colab/` | Google Colab | chrF++ only | `colab/colab_chrf_sweep.ipynb` |

Only `pi/` speed numbers are reported as speed; `gpu/` and `colab/` are for accuracy.

Default data: first 1,000 IWSLT2017 test sentences (zh→en) + all 960 WMT24++ en→zh_CN sentences.
Every runner writes `chrf_summary.csv` with chrF++, Δ vs Google's official `.litertlm`, a 95% CI and a
paired-bootstrap p-value.
