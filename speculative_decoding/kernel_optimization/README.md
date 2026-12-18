# XNNPACK INT2 dispatch for speculative verification

Report §§3.3.7, 4.6.3 and 4.7. From the repository root on Linux AArch64 with
Arm dot product support, Git LFS, Clang 19, patch, binutils and Bazelisk installed
as bazel (workspace Bazel 7.6.1), choose a **new** absolute build directory.

    export BUILD="$HOME/hpml-mtp-build"
    bash speculative_decoding/kernel_optimization/build.sh "$BUILD"
    export LD_LIBRARY_PATH="$BUILD/artifacts${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

The script checks out LiteRT-LM v0.18.1 into an isolated directory, applies
common Bazel dependency fixes, builds an unmodified-dispatch comparison library,
enables the existing four-row NEON dot product microkernel in the production
lists, then rebuilds with the dispatch patch. It checks the original and final
gemm-config.c hashes and the exported selector. Inspect build-*.log on failure.
Do not replace the installed SDK. The paper uses the stock wheel for O/M, not
the source-built baseline.so.

The runner calls hpml_int2_route before the engine initializes in a fresh process.
Mode 0 retains eight-row dispatch (R). Mode 2 targets K=1536 expansion (U).
Mode 3 also targets K=12288 down projection (D). These are shape checks, not
layer-name checks. Single-row decoding retains its dedicated path. Calls with
two to four rows can use the four-row kernel. Four rows correspond to one
current token plus three proposals. No weights or verification semantics change.

## Compatibility observation

Run `python speculative_decoding/kernel_optimization/check_compatibility.py`.
The saved four-input stock-runtime traces in compatibility.json are summarized
counts. With YNNPACK enabled, none of the monitored XNNPACK calls appeared.
The modified build excludes YNNPACK. This check concerns path selection only.
Do not combine the team's backend timing and dispatch speedups.
