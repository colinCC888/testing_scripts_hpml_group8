# Q3 with a four-position verifier

Report §3.3.7. The team's standalone Q3 lacks a verifier and assistant. Re-export
the target, apply the existing block-32 recipe to the complete target bundle, then
append the FP32 assistant. Use this same output for both Q3 conditions in Table 8.

Run from the repository root on x86-64 Linux, in a separate Python 3.13 environment.
The reference export used a 64 GB VM, about 50 GiB peak RAM and ~19 GiB for
the float bundle alone. Allow additional space for weights, temporary graphs and
quantized outputs. Accept Google's Gemma terms and log in to Hugging Face locally.
The exporters pin model revisions in their source. Do not commit downloaded weights.

```bash
python -m pip install 'torch==2.14.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install litert-torch==0.10.0 transformers==5.24.1 tensorflow-cpu==2.22.0 \
  jax==0.8.3 ai-edge-litert==2.3.0 litert-converter==0.5.0 \
  litert-lm-builder==0.18.1 ai-edge-quantizer==0.10.1 litert-quantizer==0.11.0
E=speculative_decoding/q3_export
mkdir -p runs/q3/float runs/q3/quantized
python "$E/export_target.py" --output runs/q3/float
python "$E/export_drafter.py" runs/q3/draft.tflite
python quantization/quantize_variants.py --src runs/q3/float/model.litertlm \
  --out-dir runs/q3/quantized --only g_mixed48_b32
python "$E/bundle_mtp.py" runs/q3/quantized/gemma4_e2b_g_mixed48_b32.litertlm \
  runs/q3/draft.tflite runs/q3/q3-mtp.litertlm
python "$E/audit_bundle.py" runs/q3/q3-mtp.litertlm
```

Check for decode, verify and the drafter section before transferring the final bundle
to the Pi. Re-exporting can change outputs relative to the original Q3 screen.
