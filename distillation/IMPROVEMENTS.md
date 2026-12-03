# Improvements

Open work for distilling Gemma 4 12B IT into Gemma 4 E2B IT and evaluating on IWSLT 2017 and WMT24++. Already in the code: the Gemma 4 models, IWSLT 2017 and News-Commentary training data with exact-match removal of evaluation text, bfloat16 LoRA at `2e-4`, dev2010 validation with best-checkpoint selection, chrF++ evaluation, speed metrics, the baseline and control runs, and W&B logging and comparison.

The items are grouped by priority. **Must do** is needed for any valid result. **Should do** makes the result stronger and the report credible. **If time allows** lists extensions, not gaps.

## Must do

- [x] **Smoke-test the pinned packages.** Passed on an A100 PCIe 40 GB on 2026-12-03: `teacher.py`, both `train.py` targets, `eval.py` for all four roles, and the new training metrics.
- [x] **Confirm the exporter supports Gemma 4.** `export_litertlm.sh` exported the smoke checkpoint to a 5.1 GB bundle, and `run_litertlm.sh` translated in both directions on the CPU. It needed `tensorflow-cpu` and `litert-lm-builder==0.18.1`, which the script now pins.
- [ ] **Run the full comparison.** Evaluate the four roles (`teacher`, `student-base`, `student-reference`, `student-distilled`) on the same GPU and settings, then run `compare.py`, following README step 5. Without these runs, a chrF++ number for the distilled student cannot show that distillation helped.

## Should do

### State these in the report

- [ ] **IWSLT test definition.** `data.py` uses tst2010–tst2015 (8,549 segments), matching the Hub's `IWSLT/iwslt2017` test split. The official IWSLT 2017 evaluation set (tst2017) is not in this release. Say which sets you used, and consider reporting chrF++ per year.
- [ ] **Model selection.** `train.py` keeps the checkpoint with the lowest dev2010 validation loss. Use dev2010 chrF++ for hyperparameter choices as well, for example by running `eval.py` logic on `load_iwslt("validation")`. Never tune on the IWSLT or WMT24++ test sets.
- [ ] **chrF++ on Chinese.** chrF++ adds word bigrams split on whitespace. Chinese text has no spaces, so for English → Chinese the score comes almost entirely from character n-grams. This is consistent across models, but note it when comparing English → Chinese with Chinese → English scores.
- [ ] **Subtitle-style IWSLT Chinese references.** IWSLT's Chinese references are TED subtitles: spaces instead of punctuation, short chunks, and loose paraphrase. In the smoke run the teacher scored 15.7 chrF++ on IWSLT en→zh against 16.9 for the untrained student, while its English → Chinese translations were fluent and correct. A student trained on IWSLT references can gain chrF++ there by copying the subtitle style. Report WMT24++ next to IWSLT en→zh, and do not read an IWSLT en→zh gain alone as better translation.
- [ ] **WMT24++ references.** `data.py` uses the post-edited `target` and drops `is_bad_source` rows. State both choices.

### Training

- [ ] **Learning-rate sweep.** All profiles use `2e-4` with LoRA rank 8 and alpha 16, raised from 8 after Unsloth warned during the smoke run that `lora_alpha = r` gives a small update scale. Compare `1e-4`, `2e-4`, and `5e-4` on IWSLT dev2010 if the full run underperforms.
- [ ] **Data size.** Start with 5,000 examples. If they do not beat the untrained student, run `full-20k` with `--continue-from artifacts/en-zh/full`, which trains on only the 15,000 new rows, and plot chrF++ against data size in W&B.
- [x] **Fail softly in `teacher.py`.** It raises an error on the first blank or truncated reply and discards the whole generation. Drop that row from both `teacher.jsonl` and `reference.jsonl`, log it, and continue.

### Performance metrics

- [ ] **INT8 bundle in the comparison.** `eval.py` scores 16-bit checkpoints in vLLM. Score `model.litertlm` through LiteRT-LM on the same segments, log it under the same metric keys with a new role such as `student-distilled-int8`, and add that role to `ROLES` in `data.py` so `compare.py` includes it. That bundle is what ships.
- [ ] **GPU memory at inference.** vLLM reserves memory up front (`gpu_memory_utilization`), so `eval.py` reports checkpoint size instead of peak memory. Measure peak memory with Hugging Face `generate` and `torch.cuda.max_memory_allocated()`, or sample `nvidia-smi` during a run.

### Reproducibility

- [x] **Pin Hub revisions.** Pass `revision=` for the models and the IWSLT and WMT24++ files instead of only recording the revisions afterward.
- [x] **Record runs.** Keep the W&B run IDs with each run's artifacts, next to the package lists and checksums described in the README.

## If time allows

### Match the training data to WMT24++

IWSLT 2017 matches the IWSLT test sets, and News-Commentary covers formal news text. WMT24++ still differs in these ways.

- [ ] **Direction.** WMT24++ en-zh_CN is English → Chinese only. Half of the training data is Chinese → English, which only helps IWSLT. Consider weighting English → Chinese more heavily.
- [ ] **Domain.** WMT24++ en-zh_CN has 494 social, 206 literary, 149 news, and 111 speech segments. Half of it is informal social-media text, and none of the training data looks like it. Add English social and literary source text. Only the source side is needed, because the teacher writes the targets.
- [ ] **Length.** WMT24++ sources are paragraphs: the median is 122 characters, the 95th percentile is 532, and the longest is 967. Both training corpora are single sentences (News-Commentary’s median is 132 characters), and `teacher.py` drops anything over 512 characters. Include multi-sentence inputs, for example by joining consecutive lines from the same talk or article, and raise the 512-character cap.
- [ ] **Near-duplicate contamination.** `teacher.py` drops training pairs whose English or Chinese side exactly matches a sentence in the IWSLT test or validation sets or in WMT24++. That removes 1,803 IWSLT pairs, mostly stock phrases such as "Thank you.", and 52 News-Commentary pairs. Near duplicates that differ in punctuation or a few words still get through. Add normalized or n-gram overlap matching, and apply it to any corpus you add.

### Training and data quality

- [ ] **LoRA rank.** Try ranks 16 and 32, or full fine-tuning, after the learning-rate sweep. Lower the learning rate for full fine-tuning, to around `1e-5`.
- [ ] **Filter outputs.** Check that the output is in the target language, reject extreme source/target length ratios, and strip preambles such as "Here is the translation". Filtering the human references in the same way would also remove loosely aligned corpus pairs.
- [ ] **Quality-estimation reranking.** Sample several candidates per source and keep the best one by CometKiwi score or by MBR. This is a known improvement for sequence-level distillation.

### Distillation methods

Sequence-level distillation fine-tunes on the teacher's text. For an ablation:

- [ ] **Logit distillation.** Add a KL-divergence loss between the teacher's and the student's token distributions. First confirm that Gemma 4 12B and E2B use the same tokenizer and vocabulary.
- [ ] **On-policy distillation.** TRL's `GKDTrainer` trains on the student's own outputs scored by the teacher.
- [ ] Compare sequence-level, logit, and on-policy distillation on the same data and number of steps.
