# Quantization — build Gemma 4 E2B variants

This folder only **builds** quantized `.litertlm` models. Evaluating them (speed, memory,
translation quality on IWSLT2017 zh→en and WMT24++ en→zh) is done in a separate folder.

## Steps

Run both on an x86 Linux machine with plenty of RAM and disk, not on the Pi.

```bash
pip install litert-torch-nightly litert-quantizer      # litert-quantizer = old ai-edge-quantizer

# 1. Export Gemma 4 E2B once, unquantized  ->  quantization/out/float/*.litertlm
./quantization/export_float.sh

# 2. Build the variants from that file      ->  quantization/out/variants/gemma4_e2b_<name>.litertlm
python3 quantization/quantize_variants.py --list
python3 quantization/quantize_variants.py --src quantization/out/float/<file>.litertlm
python3 quantization/quantize_variants.py --src ... --only g_mixed48 dyn_w8   # a subset
```

`.litertlm` files are git-ignored (root `.gitignore`), so `out/` never enters the repo.
Exporting once and quantizing many times is much faster than re-running the export per recipe.

On Colab, `colab_quantize.ipynb` does both steps (High-RAM runtime; `HF_TOKEN` and optionally
`WANDB_API_KEY` as Colab secrets). It records CPU, RAM, disk and network for each stage with
`track_resources.py` and uploads every finished file to a private Hugging Face repo, so a
disconnect never loses finished work.

## Variants (16)

| Axis | Variants | Question |
|---|---|---|
| Bit width | `wo_fp16`, `dyn_w8`, `g_mixed48`, `dyn_w2_b32` | 16 → 8 → 4 → 2 bits: where does quality break? |
| Compute mode | `wo_w8`, `wo_w4` vs `dyn_*` | integer matmul vs. dequantize-to-float |
| Granularity | `g_mixed48` (channel), `g_mixed48_b32`, `_b64`, `mixed48_b128`, `_b256` | smaller blocks: quality gain vs. speed cost |
| Algorithm | `g_mixed48` (min-max), `g_mixed48_hr`, `mixed48_octav`, `mixed48_mse` | same int4 layout, different scale/clipping |
| Mixed placement | `dyn_w4_all`, `emb8_b32`, `attn8_mlp4` | which parts must stay at 8 bits |

`g_*` are the Gemma 4 recipes shipped inside the quantizer (int4, with the per-layer-embedding
projections kept at int8). Suggested first batch: `g_mixed48 dyn_w8 wo_w8 g_mixed48_b32 g_mixed48_hr`.

## Handoff to evaluation

- Files: `quantization/out/variants/gemma4_e2b_<name>.litertlm`, one per variant.
- Baseline to compare against: Google's official
  `litert-community/gemma-4-E2B-it-litert-lm` file.
- Use the same eval config for every file (backend, threads, sentences, output limit), so the
  model is the only thing that changes.
- `quantize_variants.py` prints each file's size and build time; keep that log for the report.

## Run the variants through the pipeline

`run_variants.sh` downloads the variants from
[supmine/gemma4-e2b-quant-variants](https://huggingface.co/supmine/gemma4-e2b-quant-variants)
plus the official baseline, imports each into `litert-lm`, and runs `python -m pipeline` once
per model with the same config. Run it from any directory; it needs `hf`, `litert-lm`, and the
pipeline's Python requirements.

```bash
./quantization/run_variants.sh                              # official, then all 8 variants
./quantization/run_variants.sh official dyn_w8 g_mixed48    # a subset; keep official in it
SETUP=configs/setups/linux.example.json CONFIG=configs/translation_sweep.json \
  ./quantization/run_variants.sh
```

| Name | Model file | Registered ID |
| --- | --- | --- |
| `official` | `litert-community/gemma-4-E2B-it-litert-lm` / `gemma-4-E2B-it.litertlm` | `gemma4-e2b-official` |
| `<variant>` | `variants/gemma4_e2b_<variant>.litertlm` | `gemma4-e2b-<variant>` |

- `CONFIG` sets the workload (datasets, `limit_per_dataset`, `configurations`, repetitions);
  `SETUP` sets the machine (default `configs/setups/nvidia.example.json`). The script only
  overrides `model.path`, `model.id`, and sets `model.verify_loaded_file: true`, since the IDs are
  similar enough that a wrong alias would go unnoticed (Linux only).
- Results land in `runs/quant-<timestamp>/<name>/`. A failed model does not stop the rest; its
  name goes to `failed.txt` and the script exits 1. `dyn_w2_b32` is expected to fail.
- Each model is a separate pipeline experiment, so in W&B compare runs by `model_id` (and
  `model_sha256`), not by group.
- The default baseline is the same official file the main pipeline README uses.
  `BASELINE_FILE=gemma-4-E2B-it-gpu.litertlm` selects Google's GPU-specific build from the same
  repo instead; say which one a report compares against.

## Checks

- **Float export**: `--quantization_recipe=''` should disable the default int8 recipe. If the
  "float" file is only a few GB, it is still quantized.
- **`attn8_mlp4`**: its attention regex is a guess. Read real op names in Model Explorer and fix
  `ATTN_RE` in `quantize_variants.py` first.
- **`dyn_w2_b32`** is expected to break; it is there as a lower bound.
- **`wo_fp16`** may be expanded to fp32 at load time, so peak RAM can approach the fp32 model
  size; check it fits on the Pi before a long run.
