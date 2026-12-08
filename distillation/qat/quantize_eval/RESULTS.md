# Quantizing one group of layers at a time (2026-12-08)

This check ran before QAT, to decide which layers QAT should train. The QAT rows below were added after QAT finished.

**Hardware:** one Google Cloud spot VM, `a2-highgpu-1g`.
- GPU: 1 × NVIDIA A100 40 GB, used by vLLM for the bf16 and fake-quantized rows.
- CPU: 12 vCPUs, Intel Xeon Cascade Lake (the A2 platform). litert-lm used all 12 threads for the `.litertlm` rows.
- RAM: 85 GB.

The CPU times below are from this x86 VM and do not predict speed on the Raspberry Pi.

`run.sh` on the v3 distilled model. IWSLT dev2010, 200 pairs per direction, chrF++ (`CHRF(word_order=2)`), greedy decoding, thinking off. en→zh scores are low in absolute terms because chrF++ word n-grams split on whitespace, so compare rows rather than read the absolute values. Differences under about 0.5 are within noise for 400 sentences. These are dev-set checks; the final scores come from the Raspberry Pi on the test sets.

## Which group hurts (fake quantization, vLLM in bf16)

| Quantized | zh→en | en→zh | Mean | vs bf16 |
|---|---|---|---|---|
| Nothing (v3 bf16) | 41.38 | 14.41 | 27.89 | – |
| Per-layer embedding only, int4 | 41.40 | 14.32 | 27.86 | −0.03 |
| `embed_tokens` only, int4 | 41.17 | 13.96 | 27.56 | −0.33 |
| FCs only (int4, PLE FCs int8) | 39.12 | 12.65 | 25.88 | −2.01 |
| All of g_mixed48 | 38.40 | 11.93 | 25.16 | −2.73 |

The int4 transformer FCs cause almost all of the loss.

Each row quantizes one group in all 35 layers at once. We did not test single layers (0–34) or attention against MLP FCs.

**How this shaped QAT** (`qat/train_qat.py`):
- QAT trains only the transformer FCs: 205 tensors, 1.84B parameters, fake-quantized to int4 in every forward pass.
- The embeddings (int4) and the PLE FCs (int8) are quantized once and frozen.
- Leaving the embeddings out also keeps training on one A100 40 GB. The two tables hold about 2.75B parameters, and training them in fp32 with Adam would not fit.

After QAT, the remaining gap to bf16 (−0.45) may come mostly from the frozen `embed_tokens` (−0.33 above). This was not measured separately.

## Real .litertlm files (litert-lm 0.20.0, CPU)

| System | Size | zh→en | en→zh | Mean | CPU time, 400 sentences |
|---|---|---|---|---|---|
| Default `dynamic_wi8_afp32`, ctx4096 | 5.07 GB | 41.21 | 14.29 | 27.75 | 678 s |
| `dyn_w8` | 5.08 GB | 41.21 | 14.29 | 27.75 | 441 s |
| `g_mixed48_b32` | 2.86 GB | 41.10 | 14.50 | 27.80 | 309 s |
| `g_mixed48_hr` | 2.68 GB | 40.78 | 14.42 | 27.60 | 629 s |
| `g_mixed48` | 2.60 GB | 36.22 | 13.12 | 24.67 | 291 s |
| `dyn_w4_all` (12 wrong-language outputs) | 2.57 GB | 38.13 | 9.57 | 23.85 | 343 s |
| **QAT `g_mixed48`** | **2.60 GB** | **41.23** | **13.65** | **27.44** | 289 s |

All variants are ctx1024 unless noted. The QAT model simulated with vLLM scored 27.31. A second QAT run at lr 3e-5 scored 27.08 in simulation.

## bf16 references (vLLM)

| Model | zh→en | en→zh | Mean |
|---|---|---|---|
| Teacher Gemma 4 12B IT | 41.85 | 15.28 | 28.57 |
| v3 reference student (human targets) | 42.68 | 13.94 | 28.31 |
| v3 distilled student | 41.38 | 14.41 | 27.89 |
| Base Gemma 4 E2B IT | 41.37 | 14.03 | 27.70 |
