"""chrF++ per direction for each qat/quantize_eval/out/*.jsonl against the dev2010 human references."""
import glob, json, os
from pathlib import Path
HERE = Path(__file__).resolve().parent  # dev.jsonl and out/ live here
from sacrebleu.metrics import CHRF
rows = [json.loads(l) for l in open(HERE / "dev.jsonl")]
chrf = CHRF(word_order=2)
print(f"{'system':34s} {'zh-en':>7s} {'en-zh':>7s} {'mean':>7s}  n")
for path in sorted(glob.glob(str(HERE / "out" / "*.jsonl"))):
    hyps = [json.loads(l)["hyp"] for l in open(path)]
    if len(hyps) != len(rows):
        print(f"{os.path.basename(path)[:-6]:34s} incomplete ({len(hyps)}/{len(rows)})"); continue
    s = {d: chrf.corpus_score([h for h, r in zip(hyps, rows) if r["direction"] == d],
                              [[r["reference"] for r in rows if r["direction"] == d]]).score
         for d in ("zh-en", "en-zh")}
    print(f"{os.path.basename(path)[:-6]:34s} {s['zh-en']:7.2f} {s['en-zh']:7.2f} {(s['zh-en'] + s['en-zh']) / 2:7.2f}  {len(hyps)}")
