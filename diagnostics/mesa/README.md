# Experimental V3DV shader-key diagnostic

This patch targets Raspberry Pi Mesa `26.2.2-1~bpo13+0~rpt1`. It is opt-in and
was built from the upstream source with the Raspberry Pi package patches and
tested in a diagnostic Pi run. It does not replace the system driver. The
trace-to-job association remains unconfirmed; validate diagnostic output before
relying on it.

With `HPML_V3DV_SHADER_MAP=1`, it writes two line types to the server's stderr:

- `HPML_V3DV_PIPELINE`: process ID, Mesa compute pipeline cache key and the
  corresponding shader-stage key.
- `HPML_V3DV_CSD`: process ID, raw CSD `cfg5`/`cfg6`, pipeline key, local
  workgroup size, group counts and base, and whether dispatch is direct or an
  indirect template. Indirect template counts are placeholders, not actual
  dispatch counts.

The stage key covers shader-stage inputs and specialization; it is not a
Gemma operator name. Set `HPML_V3DV_SPIRV_DIR` to an existing directory to
save the corresponding input SPIR-V as `<stage-key>.spv` when available. Address reuse, missing log
records, or multiple keys for the same address make a mapping ambiguous. The
job-to-ioctl trace correlation also remains unconfirmed.

## Prepare source and build tools

The build requires Mesa's development dependencies, including Meson, Ninja,
Python Mako, and libdrm development headers. The Pi currently has no `deb-src`
repositories configured; configure matching Raspberry Pi source repositories
and install the Mesa build dependencies using your normal system setup before
running the build. The exact dependencies depend on the Pi's package state.
These steps build under `gpu-shader-debug/mesa-build` and do not install or
replace system libraries:

```sh
cd /home/team8/testing_scripts_hpml_group8
WORK="$PWD/gpu-shader-debug/mesa-build"
mkdir -p "$WORK"
curl -fL -o "$WORK/mesa.tar.xz" https://archive.raspberrypi.com/debian/pool/main/m/mesa/mesa_26.2.2.orig.tar.xz
curl -fL -o "$WORK/debian.tar.xz" 'https://archive.raspberrypi.com/debian/pool/main/m/mesa/mesa_26.2.2-1~bpo13+0~rpt1.debian.tar.xz'
tar -xf "$WORK/mesa.tar.xz" -C "$WORK"
SRC="$WORK/mesa-26.2.2"
tar -xf "$WORK/debian.tar.xz" -C "$SRC"
while IFS= read -r p; do
  case "$p" in ''|'#'*) continue;; esac
  patch -d "$SRC" -p1 < "$SRC/debian/patches/$p"
done < "$SRC/debian/patches/series"
patch -d "$SRC" -p1 < diagnostics/mesa/v3dv-shader-map-26.2.2.patch

meson setup "$WORK/build" "$SRC" \
  -Dvulkan-drivers=broadcom -Dgallium-drivers= -Dplatforms= \
  -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
  -Degl=disabled -Dglx=disabled -Dgbm=disabled -Dllvm=disabled \
  -Dbuild-tests=false
meson compile -C "$WORK/build"
```

If the distribution's development packages do not satisfy Meson's dependency
checks, resolve those errors before continuing; do not substitute a different
Mesa version without rechecking the patch and driver compatibility.

## Record and analyze a separate diagnostic run

Point a temporary Vulkan ICD at the built driver. The build path below follows
Mesa's Broadcom build layout; verify the library exists before running. The
system Vulkan ICD and normal benchmarks remain unchanged. Stop if the library
check does not print `Built driver found`.

```sh
DRIVER="$WORK/build/src/broadcom/vulkan/libvulkan_broadcom.so"
test -f "$DRIVER" && echo 'Built driver found'
python -c 'import json,sys; json.dump({"file_format_version":"1.0.1", "ICD":{"library_path":sys.argv[1], "api_version":"1.3.0"}}, open(sys.argv[2],"w"))' "$DRIVER" "$WORK/icd.json"
sudo -v
OUT="runs/pi-gpu-shader-map-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$WORK/spirv"
HPML_V3DV_SHADER_MAP=1 HPML_V3DV_SPIRV_DIR="$WORK/spirv" VK_DRIVER_FILES="$WORK/icd.json" \
  python -m pipeline --config configs/pi/pi-gpu-baseline.json --out "$OUT"
TRIAL=$(find "$OUT/trials" -mindepth 1 -maxdepth 1 -type d -print -quit)
grep -m 3 'HPML_V3DV_' "$TRIAL/server.log"
python -m pipeline.gpu_shader_map \
  --trace "$TRIAL/trace.perfetto-trace" \
  --mesa-log "$TRIAL/server.log" \
  --processor "$HOME/.local/share/perfetto/prebuilts/trace_processor_shell-a08e4836171c87be" \
  --out "$WORK/shader-map.json"
```

Run the trace and server log through the analyzer **from the same run**. Check
`mesa_key_mapping`, per-job `shader_mapping_status`, GPU event counts and loss
stats. Multiple pipeline keys for a process/`cfg5`, or multiple shader keys for
a pipeline, are rejected. Even a unique diagnostic key is connected to a job
through the trace's unconfirmed ioctl-to-fence correlation. A confirmed mapping
requires a stable shared job identifier or independently validated bridge.

Use `spirv-dis "$WORK/spirv/<shader-stage-key>.spv"` to inspect a captured
shader. SPIR-V can reveal arithmetic and memory access patterns; it does not
automatically identify a Gemma operator. Verify the dump completed and the key
comes from the same trace run before drawing conclusions.

To summarize the evidence for a configuration in one run:

```sh
python -m pipeline.gpu_operator_evidence \
  --report "$TRIAL/gpu_shader_map.json" --server-log "$TRIAL/server.log" \
  --shader-dir "$WORK/spirv" --cfg5 0x67c95000 \
  --out "$TRIAL/operator-evidence.json"
```

The report preserves unknown operator, shape, quantization, and scale fields.
It cannot establish exact operator identity: the runtime does not expose a
verified graph-node-to-dispatch link. Configuration addresses can change between
runs, so use the target run's `cfg5`. A local-size or group-count record is
linked to a job by the existing unconfirmed association, and conflicting records
are rejected. Use a fresh shader directory for each run; the driver log checks
file size but does not independently verify the file's content hash.
On this Pi the updated driver was also built separately at
`gpu-shader-debug/mesa-build/icd-evidence.json`; set `VK_DRIVER_FILES` to its
absolute path for a new capture. Older builds do not emit dispatch dimensions.
