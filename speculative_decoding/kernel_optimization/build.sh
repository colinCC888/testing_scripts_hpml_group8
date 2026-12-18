#!/usr/bin/env bash
# Build a matched pair on Linux ARM64; never install over an existing runtime.
set -euo pipefail
bundle=$(cd "$(dirname "$0")" && pwd)
root=${1:?Usage: build.sh /absolute/new/build-directory}
[[ "$root" = /* ]]
test "$(uname -s)" = Linux && test "$(uname -m)" = aarch64
test ! -e "$root"
mkdir -p "$root/artifacts"
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v0.18.1 https://github.com/google-ai-edge/LiteRT-LM.git "$root/src"
test "$(git -C "$root/src" rev-parse HEAD)" = bda624851d74be34d4e1f7fac1fc4155939539c7
git -C "$root/src" lfs pull --include='prebuilt/linux_arm64/libGemmaModelConstraintProvider.so' --exclude=''
cp -R "$bundle/cc_compatibility_proxy" "$root/src/"
patch -p1 -d "$root/src" <"$bundle/workspace-compat.patch"
cp "$root/src/prebuilt/linux_arm64/libGemmaModelConstraintProvider.so" "$root/artifacts/"
cd "$root/src"
args=(--batch --output_user_root="$root/bazel" build --jobs=3 --local_ram_resources=4096 --define=litert_runtime_link_mode=static --define=litert_enable_ynnpack=false //c:litert-lm)
env -u LD_LIBRARY_PATH -u PYTHONPATH -u OPENBLAS_NUM_THREADS bazel "${args[@]}" >"$root/build-baseline.log" 2>&1
lib="$root/src/bazel-bin/c/liblitert-lm.so"
test -f "$lib"
cp -L "$lib" "$root/artifacts/baseline.so"
xnn=$(find "$root/bazel" -path '*/external/XNNPACK/src/configs/gemm-config.c' -print)
test "$(sha256sum "$xnn" | cut -d' ' -f1)" = 0967ea0d1d9aba4c0efc2bf64f2c4683201e2e34f6d7f8b1bb74aa3b93fd7fb1
for name in microkernels dispatch; do
  patch --batch -p1 -d "${xnn%/src/configs/gemm-config.c}" <"$bundle/$name.patch"
done
test "$(sha256sum "$xnn" | cut -d' ' -f1)" = 62bc2303f5c907d43060ed1fffeda6dfa3a4a10f6a1f745c958bfd7573991686
env -u LD_LIBRARY_PATH -u PYTHONPATH -u OPENBLAS_NUM_THREADS bazel "${args[@]}" >"$root/build-dispatch.log" 2>&1
cp -L "$lib" "$root/artifacts/dispatch.so"
nm -D "$root/artifacts/dispatch.so" | grep ' hpml_int2_route$'
sha256sum "$root/artifacts/"*.so >"$root/artifacts.sha256"
