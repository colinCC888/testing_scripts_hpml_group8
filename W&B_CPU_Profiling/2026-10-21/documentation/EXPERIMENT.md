# Experiment protocol

## Fixed conditions

CPU backend; one sequence per benchmark; maximum context 4096; speculative decoding off; local-attention ringbuffers enabled; native CLI disk artifact cache. API phase measurements exclude engine initialization and warm-up. CLI warm-up is retained. The existing CPU governor is preserved.

Before each model trial, the collector waits up to 60 s for temperature to fall to 42 C or below and records whether the target was met. It terminates its own benchmark if sampled temperature reaches 78 C. Resource snapshots are 1 s for native timings and 0.25 s for phase profiling. Peak values are sampled, not continuous maxima.

## Native timing: 24 trials

Three randomized blocks; deterministic random seed 20261021; one native measured iteration per configuration per block.

| CPU threads | Prefill tokens | Decode tokens | Repeats |
|---|---:|---:|---:|
| 1, 2, 3, 4 | 128 | 64 | 3 per thread count |
| 4 | 512, 1024 | 64 | 3 per input length |
| 4 | 128 | 16, 128 | 3 per output length |

Native CLI metrics are parsed from its logs. Actual requested token counts are asserted. These are synthetic token workloads, not real-question task-quality evaluations. Native timings have no perf counters attached, but retain 1 s telemetry.

## Phase profiling: 30 trials

- 3 resource traces: 1-thread/128-input, 4-thread/128-input and 4-thread/1024-input; all generate 64 tokens.
- 18 hardware-counter trials: prefill/decode × pipeline/cache/last-level sets × 3 repeats, 4 threads.
- 3 additional pipeline-counter decode trials with 1 thread.
- 6 sampled recordings: prefill/decode × 3 repeats with 4 threads.

Each worker first warms the native benchmark, then creates a benchmark-enabled API engine/session, records non-overlapping `run_prefill` and `run_decode` boundaries, and checks native token counts. The engine settings and API entry points match LiteRT-LM 0.17.1. Model initialization and warm-up are excluded from measured phase counters.

perf starts disabled. A FIFO enable command is acknowledged immediately before the target API call; disable is issued after the call returns. Timestamps validate the gate. Small control/mark overhead remains. Prefill and decode use separate recordings.

Hardware counter sets (all user-mode):

| Set | Events |
|---|---|
| Pipeline | cycles, instructions, stall_frontend, stall_backend, mem_access, bus_access |
| Cache | cycles, instructions, l1d_cache, l1d_cache_refill, l2d_cache, l2d_cache_refill |
| Last level | cycles, instructions, l3d_cache, l3d_cache_refill, ll_cache_rd, ll_cache_miss_rd |

Each set contains six grouped events. Reference events ran 100%; the collector rejects running percentages below 99%. Counter sets are separate runs and should not be combined as simultaneous measurements.

Cycle sampling uses `cycles:u`, 99 Hz, `dwarf,8192`, monotonic timestamps, sample CPU IDs and inherited switch events. Exclusive leaf reports use cycle-period weighting. Reports assert zero lost samples. Raw `perf.data`, stack exports and exact addresses are retained.

## Thread confirmation: 6 trials

Three paired blocks with orders `[3,4]`, `[4,3]`, `[3,4]`; 128 prefill and 64 decode tokens. Total inference is the sum of measured prefill and decode wall times, excluding initialization and warm-up. This separate API confirmation is not mixed with native CLI rates to estimate profiler overhead.

## Memory diagnostic: 96 measured operations

Three arrays of 16M doubles each, 384 MiB total. Read reduction, copy and triad at 1/2/3/4 OpenMP threads, bound to cores. One warm-up plus eight measured passes per operation/thread configuration. GCC flags: `-O3 -mcpu=cortex-a76 -fopenmp -ffast-math`; vectorization diagnostics are saved. The read sum is consumed by a volatile sink and checked along with the final triad result.

Effective GB/s counts algorithmic bytes divided by elapsed time. This is not a controller traffic counter or a direct model bandwidth measurement.

## Scope of traces and interpretations

- Aggregate CPU 100% means all four cores. Per-core heatmaps use 100% per core. Benchmark CPU sums own process-tree CPU deltas; RSS sums resident sets, not PSS.
- User-mode PMU counters exclude kernel execution. CPU utilization comes from `/proc`; perf provides cycle samples and actual own-process scheduling events.
- The exported scheduler trace selects workers with at least 1% of measured cycle weight, excludes warm-up-only threads and clips switch intervals to decode. On-CPU intervals include any kernel time while scheduled. Off-CPU seconds are summed across workers, not fractions of wall latency.
- Backend stall events include execution-resource constraints beyond memory. Last-level cache miss ratios are event ratios. L3 refill × 64 bytes / wall time is only a cache-transaction proxy, not total DDR bandwidth.
- The device was not reserved exclusively. The collector does not stop other workloads or claim that device-minus-benchmark CPU measures teammate activity.
- Hidden leaf names are unresolved. Assembly windows A/B/C identify load/unpack/dot loops by address; nearby exported symbols are not exact hidden function identities. Sample skid prevents causal attribution to one specific instruction.

Four separate pilots preceded the 60 formal model trials. The pilots remain in the raw archive and are not counted as formal timing/phase/confirmation repetitions.

References: [Linux perf record](https://raw.githubusercontent.com/torvalds/linux/master/tools/perf/Documentation/perf-record.txt), [Arm Cortex-A76 PMU events](https://raw.githubusercontent.com/ARM-software/data/master/pmu/cortex-a76.json).
