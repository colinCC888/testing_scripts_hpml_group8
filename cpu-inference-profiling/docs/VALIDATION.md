# Verification record

Verification date: 2026-10-21.

## Offline result reproduction

Ran `python scripts/reproduce_results.py` with Python 3.12.14, NumPy 2.4.2 and Matplotlib 3.10.8.

- Verified the compressed archive SHA256 and all 646 raw member files.
- Rebuilt 8 PNG figures, 9 SVG figures/stack profile and 2 trace JSON files.
- All analysis metrics matched the reference within 1e-9 relative / 1e-10 absolute tolerance.
- Both timing and PMU CSV tables matched the reference.
- Original reference measurements and figure files were preserved.

Machine-readable outcome: [offline_reproduction.json](validation/offline_reproduction.json).

## Real Pi collection check

Ran `python scripts/run_experiment.py --out results/runs/smoke-20261021 --stage smoke` on the same Raspberry Pi and installed model/runtime as the reference.

- Two real 4-thread, 128-prefill / 64-decode model trials completed: a pipeline PMU counter run and a cycle/stack/scheduler sampling run.
- Exact native token counts were verified.
- All six grouped counter events ran 100%.
- The sampled run recorded 2,466 samples with zero lost samples.
- Model, native library and existing baseline script checksums remained unchanged; firmware flags stayed zero.
- The collection-source checksums recorded in the outcome match the checked-in collector, sampler and C diagnostic source.

Machine-readable outcome: [pi_smoke.json](validation/pi_smoke.json).

## Coverage

The existing reference study contains 60 formal model trials plus 4 pilots and 96 standalone bandwidth measurements. Packaging verification rebuilt those existing results and performed the two fresh smoke trials above. It did not repeat the entire 60-trial study or certify installation on a clean, unrelated machine. Fresh collection requires the documented model, runtime, compatible perf and Pi hardware; its rates can vary with load and temperature.

The portable collector retains the original workload/phase protocol. Changes resolve configurable paths, separate source/output locations, add source/configuration checks for resume, and expose smoke/full-stage entry points. Offline analysis writes figures, tables and traces into separate directories. Matching metrics validate the analysis migration; the real Pi check validates the collection entry point and perf mechanisms.
