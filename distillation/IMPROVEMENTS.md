# Improvements

Open work for distilling Gemma 4 12B IT into Gemma 4 E2B IT. This repo produces the distilled student and its `.litertlm` bundle; evaluation on the test sets runs on a Raspberry Pi.

## Must do

- [ ] **Run the full pipeline.** Run `bash run_pipeline.sh smoke` first, because `run_pipeline.sh`, `--resume`, `--continue-from`, and `--push-to-hub` have not run on a GPU yet. Then run `bash run_pipeline.sh full`.

## Should do

- [ ] **Match the contamination filter to the Pi test sets.** `teacher.py` removes training sentences that appear in IWSLT tst2010–tst2015, IWSLT dev2010, and WMT24++ en-zh_CN. If the Pi evaluation uses other sets, such as IWSLT tst2017, add them to the filter.
- [ ] **Data size.** Start with 5,000 examples. If they do not beat the untrained student on the Pi, run `full-20k` with `--continue-from artifacts/en-zh/full`, which trains on only the 15,000 new rows.
- [ ] **Learning rate.** All profiles use `2e-4` with LoRA rank 16 and alpha 32. If the full run underperforms, compare `1e-4`, `2e-4`, and `5e-4` by dev2010 validation loss.

## If time allows

### Training data

- [ ] **Direction.** WMT24++ en-zh_CN is English → Chinese only, but half of the training data is Chinese → English. Consider weighting English → Chinese more heavily.
- [ ] **Domain.** Half of WMT24++ en-zh_CN is informal social-media text, which neither IWSLT (talks) nor News-Commentary (news) covers. Add English social and literary source text; the teacher writes the targets.
- [ ] **Length.** WMT24++ sources are paragraphs (up to 967 characters), while the training data is single sentences capped at 512 characters. Join consecutive lines from the same talk or article and raise the cap.
- [ ] **Near-duplicate contamination.** The filter matches exact sentences only. Add normalized or n-gram overlap matching.
- [ ] **Filter teacher outputs.** Reject outputs in the wrong language or with extreme source/target length ratios, and strip preambles such as "Here is the translation".
- [ ] **Quality-estimation reranking.** Sample several candidates per source and keep the best by CometKiwi score or MBR.

### Training

- [ ] **LoRA rank.** Try rank 32 with alpha 64, or full fine-tuning at around `1e-5`.
- [ ] **Other distillation methods.** Logit distillation (KL loss on the teacher's token distributions; confirm the 12B and E2B tokenizers match first) or on-policy distillation with TRL's `GKDTrainer`.
