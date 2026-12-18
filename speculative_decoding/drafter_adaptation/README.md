# Rank-8 draft reranking experiment

Report §4.5. Run this offline check from the repository root with Python 3.11+:

    A=speculative_decoding/drafter_adaptation
    mkdir -p runs
    python "$A/compare.py" "$A/base.jsonl" "$A/adapted.jsonl" runs/comparison.json

The paired replay records keep output-token hashes and only the round fields used
by the analysis. All 40 greedy sequences matched. Calls including terminal rounds
changed from 124 to 121 in Chinese to English and 608 to 611 in English to Chinese.
This small held-out test did not show a consistent reduction. It is separate from
the timed Pi runs. No trained adapter is needed for the final benchmark.

## Optional training on new data

Use the [export environment](../q3_export/README.md). The following historical code
requires local graph metadata and an evaluation split. It is not a download of the
original training corpus. From the repository root, use a fresh working directory
with the repository root on PYTHONPATH. Set A to the absolute path of this folder.
Place tokenizer.json, tokenizer_config.json, chat_template.jinja and llm_metadata.pb
from the target export under q3-verify-legacy/. Provide drafter-distill/eval.jsonl
with id, direction, source and reference. Keep this split separate from training.
Set TARGET to the quantized target and DRAFT to the unmodified assistant TFLite.

```bash
mkdir -p q3-verify-quantized
python "$A/../q3_export/audit_bundle.py" "$TARGET" --extract q3-verify-quantized/extracted
python "$A/prepare_opus.py"
python "$A/export_ranker.py" diagnostic.tflite --diagnostic
python "$A/replay_ranker.py" drafter-distill/opus.jsonl train.jsonl --drafter diagnostic.tflite --training drafter-distill/examples.npz
python -m speculative_decoding.drafter_adaptation.fit_ranker
python "$A/export_ranker.py" adapted.tflite --adapter drafter-distill/adapter.npy
python "$A/replay_ranker.py" drafter-distill/eval.jsonl original.jsonl --drafter "$DRAFT"
python "$A/replay_ranker.py" drafter-distill/eval.jsonl ranked.jsonl --drafter adapted.tflite
python "$A/compare.py" original.jsonl ranked.jsonl comparison.json
```
