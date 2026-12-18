# Context capacity on real translations

Report §§3.3.1 and 4.7. The [older fixed-length screen](../reports/analysis.md)
includes the failed 512-token setting. This second experiment used the official
model with MTP off, four CPU threads and 200 TED inputs. The order of the two
capacities alternated across ten blocks. We measured warm request completion
including prefill and decode. First text overlaps these phases.

From the repository root, Python 3.11+ with no additional dependencies:

    python3 kv-cache-study/translation/analyze.py

The CSV contains timings and SHA-256 hashes of visible output. The script checks
paired equality before reporting 4.508 → 3.368 seconds (25.28% lower), 30.89%
lower time to first text and 29.19% higher visible decode throughput. The longest
sequence used 263 tokens. These results do not establish long-context performance.

To run on hardware, follow the [shared setup](../../speculative_decoding/README.md)
to set MODEL and TED and install dependencies. Use a new output directory.

    python -m speculative_decoding.benchmarks.benchmark kv --model "$MODEL" --data "$TED" --output runs/context
    python kv-cache-study/translation/analyze.py runs/context/requests.csv

The separate MTP comparison holds context fixed at 1024. Do not add the effects.
