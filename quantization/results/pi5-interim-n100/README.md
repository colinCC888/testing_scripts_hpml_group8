# Raspberry Pi 5 quantization comparison

The table uses the first 100 examples per direction from the existing 200-example runs. Input IDs, source text and references match across models that reached evaluation. Runs used LiteRT-LM on the Pi 5 CPU with four threads and one measured pass per model. quantize_0 comes from the rerun with an enforced 256-token output cap. The other runs used the legacy request field, which the server ignored. The output cap therefore differs across these runs.

| Model | Dataset | Successful / planned | chrF++ | TTFT p50 (ms) | Latency p50 (s) | Latency p95 (s) |
|---|---|---:|---:|---:|---:|---:|
| official | iwslt2017 | 100/100 | 40.64 | 2576 | 4.11 | 6.82 |
| quantize_0 | iwslt2017 | 100/100 | 37.57 | 1181 | 3.01 | 5.45 |
| quantize_1 | iwslt2017 | 100/100 | 41.43 | 1368 | 4.64 | 9.19 |
| quantize_2 | iwslt2017 | 0/100 | — | — | — | — |
| quantize_3 | iwslt2017 | 100/100 | 40.93 | 1408 | 3.71 | 6.72 |
| quantize_4 | iwslt2017 | 100/100 | 40.70 | 2811 | 7.74 | 14.17 |
| official | wmt24pp | 100/100 | 31.65 | 2479 | 9.76 | 17.65 |
| quantize_0 | wmt24pp | 100/100 | 24.12 | 1188 | 9.51 | 19.37 |
| quantize_1 | wmt24pp | 100/100 | 33.05 | 1385 | 16.14 | 30.40 |
| quantize_2 | wmt24pp | 0/100 | — | — | — | — |
| quantize_3 | wmt24pp | 100/100 | 32.08 | 1405 | 12.16 | 23.87 |
| quantize_4 | wmt24pp | 100/100 | 31.19 | 2839 | 25.68 | 50.73 |

In the legacy run, quantize_0 completed 67 of the first 100 WMT24++ requests. After the parameter correction, it completed all 200 requests per direction. The rerun reproduced the same corpus chrF++ on the matched 200 IWSLT2017 and 67 WMT24++ examples.

quantize_2 hit a kernel OOM during warmup and attempted zero evaluation requests. Decode tok/s is unavailable because the server did not report reliable output token counts. Reported truncations use the server finish reason. The server also returned stop when the enforced cap ended a diagnostic request, so the truncation count cannot establish how often the cap was reached.

The evaluation used the team’s `quantization/quick_eval.py` and `sweep/evaluate_translations.py` from `e143655`. The quantize_0 rerun sent the output cap as `max_completion_tokens`.

- [Comparison CSV](comparison_table.csv)
- [Quality, client TTFT, and median latency by direction](comparison_bars.png)
- [Translation quality versus mean request latency](quality_vs_latency.png)
