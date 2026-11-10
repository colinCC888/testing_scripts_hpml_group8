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

## Checks

- **Float export**: `--quantization_recipe=''` should disable the default int8 recipe. If the
  "float" file is only a few GB, it is still quantized.
- **`attn8_mlp4`**: its attention regex is a guess. Read real op names in Model Explorer and fix
  `ATTN_RE` in `quantize_variants.py` first.
- **`dyn_w2_b32`** is expected to break; it is there as a lower bound.
- **`wo_fp16`** may be expanded to fp32 at load time, so peak RAM can approach the fp32 model
  size; check it fits on the Pi before a long run.
