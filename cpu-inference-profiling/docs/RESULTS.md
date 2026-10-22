# Reference results — 2026-10-21

**Task:** Investigate perf on the CPU inference side and obtain a CPU utilization trace.

**Status:** CPU utilization trace collection and initial hotspot localization are complete. Causal bottleneck isolation and runtime optimization remain follow-up work. User-mode PMU sampling, counters, call stacks and scheduling events work with the existing private perf binary; no new sudo or system-wide permission change was needed. Exact names of hidden native kernels still require matching debug symbols.

## Main findings

- During measured decode, the benchmark used **86.3% of the four-core CPU** in the representative resource trace; the whole device used 91.5%. High CPU occupancy alone does not show that arithmetic throughput is the bottleneck.
- Decode IPC was **0.86** and the backend-stall indicator was **71.2%**. The last-level cache read-miss ratio was **90.8%**. Together with limited thread scaling, these support investigating data movement and kernel efficiency first. Backend stalls also include other execution-resource constraints.
- Three verified native assembly windows containing loads, packed-bit manipulation and `SDOT` accounted for **61.2%** of sampled decode user cycles; `memcpy` accounted for **8.6%**. These are exclusive period-weighted sample shares, not percentages of wall latency or whole named operators.
- Three CPU threads generated tokens **4.30% faster** than four in the native benchmark, while time to first token was **13.2% longer**. The 3-thread setting reduced median measured inference latency by 1.69% in this short synthetic workload. Treat this as a small candidate gain, and confirm it on the project's real prompts and output lengths before changing defaults.
- Peak observed benchmark RSS was **2.56 GiB**, minimum available system RAM was **5.77 GiB**, and peak sampled inference temperature was **63.4 C**. Firmware throttle/undervoltage flags remained zero. These runs do not point to RAM capacity exhaustion or thermal throttling as the first optimization target.

## Evidence to view first

![CPU utilization, per-core activity, RAM, temperature and frequency](../results/reference-2026-10-21/figures/cpu_utilization.png)

![Prefill and decode hardware counters](../results/reference-2026-10-21/figures/phase_diagnostics.png)

![Exclusive phase hotspots](../results/reference-2026-10-21/figures/phase_hotspots.png)

Other figures: [thread scaling](../results/reference-2026-10-21/figures/thread_scaling.png), [first-token vs full inference](../results/reference-2026-10-21/figures/thread_latency_confirmation.png), [workload sizes](../results/reference-2026-10-21/figures/workload_scaling.png), [actual native scheduling](../results/reference-2026-10-21/figures/cpu_scheduler.png), [memory bandwidth](../results/reference-2026-10-21/figures/memory_bandwidth.png).

## What was run

| Stage | Measurements | Purpose |
|---|---:|---|
| Preflight | Environment, scripts, hashes and perf permissions | Verify the model/runtime and reuse existing tools safely |
| Native benchmark timing | 8 configurations × 3 randomized-block repeats = 24 | Thread count, input length and output length without perf counters |
| Phase profiling | 30 runs | 3 resource traces; 18 phase/counter-set repeats; 3 one-thread decode counter runs; 6 sampled stack/scheduler recordings |
| End-to-end thread confirmation | 3 paired blocks × 2 settings = 6 | Measure actual prefill + decode wall time for 3 vs 4 threads |
| Memory diagnostic | 4 thread counts × 3 operations × 8 measured passes = 96 | Compare thread scaling outside the model; one warm-up per configuration |

There were **60 formal model trials**, plus 4 separate preflight pilots. These are repeat measurements within one CPU investigation, not 60 different project profiling rounds. Native timing, phase profiling and memory diagnostic numbers have different scopes and should not be mixed as optimization speedups.

## Environment and script review

- Raspberry Pi 5, 4 Cortex-A76 cores, Linux `6.18.50+rpt-rpi-2712`, Python 3.13.5, LiteRT-LM 0.17.1.
- Existing Gemma-4-E2B native model, CPU backend, context limit 4096, speculative decoding disabled, local-attention ringbuffers enabled, one benchmark sequence at a time. The native CLI uses explicit disk artifact caching; separate API phase measurements exclude engine initialization and warm-up.
- Root CPU/GPU baseline scripts were inspected and copied for audit. The Pi's `mine/` directory contained four GPU result/configuration directories and **no Python parameter-sweep script**. This describes the inspected Pi paths; it does not establish that Mine has no script elsewhere.
- Existing baseline command construction did not explicitly set the cache mode or maximum context, despite recording a cache setting. This investigation fixes those settings in the native CLI and preserves all shared scripts.
- `perf_event_paranoid=2` was kept unchanged. The existing private `perf-user` reports perf 6.18.50 and successfully records own-process user-mode PMU events, DWARF call chains and inherited switch events. Full system-wide tracing is outside this collection's scope.
- CPU governor remained `ondemand`; it was not forced to a new setting. Per-sample clocks are included. Shared model, native library and baseline script hashes were checked again after the experiments.
- Model SHA256: `181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c`.
- Native library SHA256: `6c075c8eeb65255347a19edcbe9d7e73a586bb76fb3f2719328d6017067d10c5`.

## Performance and thread tradeoff

Medians of three native runs, 128 prefill / 64 decode tokens:

| CPU threads | Prefill tokens/s | Decode tokens/s | Reported first token (s) |
|---:|---:|---:|---:|
| 1 | 43.36 | 5.23 | 3.143 |
| 2 | 76.76 | 7.87 | 1.793 |
| 3 | 103.18 | 8.98 | 1.352 |
| 4 | 118.68 | 8.61 | 1.195 |

The separate API confirmation measured prefill and decode directly. Median total inference: **8.4373 s with 3 threads**, **8.5825 s with 4 threads**. Paired-block latency reductions with 3 threads were 1.54%, 0.95%, 1.69%. Positive values mean faster. Total inference excludes initialization and warm-up; it is not a cold-start application latency. The gain is small and three repeats are not a general statistical guarantee.

With 4 threads, increasing input length from 128 to 1024 tokens increased native TTFT from 1.195 to 10.378 s; decode remained near 8.67 tokens/s. Longer inputs therefore need a separate prefill plan. This range does not establish that KV-cache cost is negligible at much longer contexts.

## Hotspots and optimization priorities

Each sample run used `cycles:u`, 99 Hz, DWARF 8192-byte user stacks. Numbers below are means across three independent decode recordings; ranges show observed repeat variation.

| Candidate | Native library virtual-address window | Mean cycle share | Repeat range |
|---|---|---:|---:|
| Unpack + dot A | 0x7463dc8–0x7463e74 | 28.65% | 27.85–29.48% |
| Unpack + dot B | 0x742f360–0x742f3cc | 24.14% | 23.36–24.75% |
| Unpack + dot C | 0x7429c20–0x7429c84 | 8.40% | 8.19–8.63% |
| memcpy | resolved memcpy symbol | 8.64% | 8.14–9.52% |

1. **Packed-weight load / unpack / dot-product path.** Start with A and B, then C: together they contain 61.2% of decode cycle weight. Correlated PMU evidence points to data movement and execution efficiency. Obtain symbols/source, identify tensor sizes and layouts, then A/B test blocking, packing reuse, data reuse and prefetch distance. Keep numerical results identical. Do not blindly expand all packed weights to a wider format: extra traffic could erase gains.
2. **Thread count and worker coordination.** This is the simplest measurable configuration candidate: 3-thread native decode gains 4.30%, but first-token latency loses 13.2%. Actual decode switch records show a mean of 3.37 scheduled worker cores. Across selected workers, preempted off-CPU time totals 0.229 s and non-preempted off-CPU time totals 4.608 s over a 7.674 s decode window. These are sums across workers, not fractions of end-to-end latency. Waiting may include worker coordination; the trace does not prove that all waits are barriers or that another user caused them.
3. **Copies and slicing.** `memcpy` is 8.6% of decode sampled cycles. Inspect its callers and buffers, including observed TFLite slicing paths; try buffer reuse or avoiding redundant materialization. The complete stack export is included. Do not label every copy as a KV-cache operation. Even eliminating this entire sampled category would be only a limited upper-bound opportunity; actual gains need wall-time validation.
4. **Optional next algorithm experiment.** If the model/runtime supports CPU speculative or multi-token decoding, compare it with the same prompts, output budget and correctness criteria. It may amortize weight traffic; it was disabled here, so this investigation demonstrates no gain from it.

For exact hidden kernel names, ask Colin/the runtime provider for the **unstripped library or matching debug symbols** for build ID `6784daa12b843a850fef6112af359bb6d`, plus the matching source/build revision. Existing exported names and unwind information are available, but most hot leaves have no exact symbol. Nearby symbols printed by disassembly are only nearest exported labels and must not be treated as the true function identity. The A/B/C assembly evidence from the earlier collection is included because the full library SHA256 is unchanged.

## Memory and PMU interpretation

Decode's L3-refill traffic proxy was 7.79 GB/s using `L3D_CACHE_REFILL × 64 / phase wall seconds`. This is an event-derived cache-transaction proxy, **not measured total DDR bandwidth**. Do not divide it by the diagnostic table to claim a hardware saturation percentage.

The separate STREAM-style diagnostic uses 384 MiB total arrays, explicit observable read reduction, OpenMP core binding, one warm-up and 8 measured passes. Effective bandwidth counts algorithmic bytes, not controller traffic; read, copy and triad have different access patterns. Correctness checks passed.

| Threads | Read GB/s | Copy GB/s | Triad GB/s |
|---:|---:|---:|---:|
| 1 | 14.11 | 12.10 | 11.30 |
| 2 | 13.66 | 10.38 | 9.24 |
| 3 | 13.14 | 9.21 | 8.73 |
| 4 | 12.57 | 8.51 | 7.97 |

The PMU backend-stall indicator includes constraints on execution resources. Cache miss ratios are event ratios, not the probability that every model load goes to DRAM. Counter sets were collected in separate runs; all six events in each set ran 100%, avoiding multiplex scaling in these records. User-only counters exclude kernel execution.

The one-thread decode control had IPC 1.70 and backend-stall indicator 44.0%, compared with 0.86 and 71.2% at four threads. Native decode speedup from one to four threads was only 1.65×. The standalone read/copy/triad tests also failed to scale upward with threads in this setup. This strengthens the case for investigating shared data paths and coordination, but does not distinguish all possible causes or prove DDR saturation.

## Trace files and reproducibility

- `CPU_Utilization_Trace.json`: Chrome/Perfetto trace with exact warm-up/prefill/decode spans, 0.25 s resource counters and per-thread sampled CPU use. Open locally in a trace viewer such as [Perfetto](https://ui.perfetto.dev/).
- `CPU_Scheduler_Trace.json`: actual own-process switch IN/OUT intervals from `sample_decode_1`. Active workers are selected by at least 1% of measured cycle-period weight; selection covers 99.999724% of sampled cycles. Warm-up-only threads are excluded. These intervals include kernel time while on CPU and are not a user-mode instruction trace.
- `decode_flamegraph.svg`: period-weighted decode call stacks, with full symbol/address text on hover. Hidden leaf addresses are retained. The primary raw `perf.data` files remain available for further reports.
- `timing_summary.csv`, `pmu_summary.csv`, `analysis.json`, `validation.json`: machine-readable results and checks.
- Original records and historical collection scripts are in `data/reference-2026-10-21/raw.tar.gz`; SHA256 values are in the adjacent `checksums.json`. Historical scripts retain their original machine paths. The portable executable code is in `src/`, with entry points in `scripts/`.
- [Reproduction instructions](REPRODUCING.md) describe both offline figure rebuilding and fresh collection. [Experiment protocol](EXPERIMENT.md) records the exact measurement procedure.

## Validation and limits

- 24 timing + 30 phase + 6 confirmation runs passed; 6 perf recordings contain 8414 samples and **zero lost samples**. Exact native token counts matched every requested phase workload.
- All 60 formal model monitors completed without errors; firmware flags stayed zero. Firmware final check: `throttled=0x0`. Temperature/RAM peaks summarize sampled inference telemetry and may miss sub-sample peaks; the bandwidth diagnostic has a separate final flag check.
- Perf events were enabled only around the selected measured API phase with acknowledged FIFO control. The small control/mark envelope remains; no initialization or warm-up cycles are intentionally included in PMU totals.
- Timing runs used 1 s telemetry, deep runs 0.25 s. Collector CPU use was measured and is retained in `analysis.json`. Perf stack sampling and denser monitoring add overhead, so profiler-run rates are not clean speedup comparisons against native timing.
- The device was not reserved exclusively. Device minus benchmark CPU includes the collector, kernel work, other tasks and sample timing differences; it is not a measured teammate-process share. No teammate processes were stopped.
- Synthetic token workloads and three repetitions do not constitute a task-quality evaluation or production performance guarantee. No optimized runtime/kernel was deployed, and no source-code speedup is claimed. Model, runtime and teammates' scripts remained unchanged.

## Primary technical references

- [Linux perf record documentation](https://raw.githubusercontent.com/torvalds/linux/master/tools/perf/Documentation/perf-record.txt): phase controls, DWARF sampling and switch records.
- [Arm Cortex-A76 PMU event definitions](https://raw.githubusercontent.com/ARM-software/data/master/pmu/cortex-a76.json): backend stalls and cache-event semantics; these limit claims about DRAM traffic.
