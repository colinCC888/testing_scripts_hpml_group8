# Week 5: Gemma 4 KV-cache capacity investigation

## Research question

Does increasing LiteRT-LM `--max-num-tokens` affect TTFT or token throughput when prefill length, decode length, CPU threads, backend, batch size and local-attention ring-buffer behavior are held fixed?

## Experimental coverage

- Model: `/home/team8/.litert-lm/models/gemma-4-E2B-it.litertlm/model.litertlm`
- Valid configurations: **7**; skipped impossible configurations: **1**
- Trials: **30** succeeded / **5** failed / **0** pending (planned **35**).
- Independent subprocess trials per configuration: **5** planned, randomized across repeat blocks.
- Fixed decode token counts: **64**; prefill token counts: **128, 512**.
- Local-attention ringbuffers: **model-default**. `model-default` means no override was passed to the CLI.

**INCOMPLETE:** Treat all observed differences as preliminary until failed and pending runs are resolved.

## Controlled comparisons

Every row below holds all settings other than the maximum KV capacity constant. The 4096-token capacity (when present) is the within-experiment reference, not a reused sample from Brian.

### Prefill 128 / decode 64 / 4 threads / cpu

Local-attention ringbuffers: `model-default`; batch size: 1.

| KV capacity | Successful / planned | TTFT median (s) | TTFT vs 4096 | Prefill med. (tok/s) | Decode med. (tok/s) | Decode vs 4096 | Decode p10–p90 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0/5 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1024 | 5/5 | 0.868 | -30.4% | 167.67 | 9.56 | +23.4% | 9.27–9.81 |
| 2048 | 5/5 | 1.043 | -16.3% | 138.29 | 8.52 | +9.9% | 5.03–9.01 |
| 4096 | 5/5 | 1.246 | +0.0% | 114.39 | 7.75 | +0.0% | 6.99–7.88 |

### Prefill 512 / decode 64 / 4 threads / cpu

Local-attention ringbuffers: `model-default`; batch size: 1.

| KV capacity | Successful / planned | TTFT median (s) | TTFT vs 4096 | Prefill med. (tok/s) | Decode med. (tok/s) | Decode vs 4096 | Decode p10–p90 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 5/5 | 3.276 | -32.8% | 161.62 | 9.28 | +24.1% | 5.08–9.83 |
| 2048 | 5/5 | 3.523 | -27.8% | 150.09 | 8.92 | +19.3% | 6.69–9.10 |
| 4096 | 5/5 | 4.877 | +0.0% | 107.95 | 7.48 | +0.0% | 5.16–7.82 |

## Interpretation and next steps

- **Largest observed KV capacity contrast** (relative to 4096 capacity): prefill=512, decode=64, capacity=1024; decode throughput 9.28 vs 7.48 tok/s (+24.1%). This is descriptive, not a confirmed gain.
- **If a smaller capacity consistently improves decode tok/s at fixed workload:** verify with a fresh, interleaved two-capacity run (10–20 repeats), inspect thermal data and compare CPU perf counters / RSS for the two settings before attributing the difference to memory traffic.
- **If TTFT improves but decode tok/s does not:** inspect initialization, prefill throughput and benchmark time scope. Do not assume faster attention during decode.
- **If the effect differs between 128 and 512 prefill tokens:** you have a KV-capacity × workload-size interaction, not just a general prefill-size result. Investigate what changes in attention or cache allocation with the larger context.
- **If there is no repeatable effect:** KV-cache capacity is not a useful optimization lever on this runtime/workload. Prioritize profiling the already identified CPU decode bottlenecks instead.
- **Limit of this experiment:** `max_num_tokens` is configured capacity, not bytes read from DRAM; token speeds alone cannot prove memory-bound or compute-bound behavior. `--cache=disk` controls compiled artifacts and is unrelated to KV-cache size.
- **Application validation:** after choosing a candidate capacity, test actual English–Chinese translation requests and check that the largest input+output sequences fit; separately validate FLORES-200 or IWSLT quality. Synthetic benchmarking does not test translation accuracy.

## Plots

Matplotlib not installed; the CSV and Markdown comparison tables are still complete.
