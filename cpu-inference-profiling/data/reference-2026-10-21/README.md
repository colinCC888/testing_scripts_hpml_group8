# Original measurement archive

`raw.tar.gz` contains the original 2026-10-21 model timing records, exact API phase boundaries, telemetry CSVs, native benchmark logs, PMU counter CSVs, 7 raw perf recordings (including the pilot), stack/switch exports, environment snapshots and historical collector sources.

`checksums.json` contains the archive SHA256 and the SHA256 of each of its 646 member files. Measurement bytes are unchanged. Python bytecode caches and the locally compiled bandwidth executable are omitted; its C source, compiler command, vectorization record and measured output remain available.

Extract/rebuild with `python scripts/reproduce_results.py` from the repository root. Extraction goes to `data/extracted/reference-2026-10-21/`, which is ignored by Git. Each archived command retains its original Linux paths for provenance. Use the portable code in `src/` and `scripts/` for fresh collection rather than running the historical scripts directly.

The model, native library and perf tool are not bundled. Their identities and the model/runtime hash checks are documented in [the reproduction guide](../../docs/REPRODUCING.md).
