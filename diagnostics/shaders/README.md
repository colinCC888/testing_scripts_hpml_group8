# Slow V3D shader: captured SPIR-V

The stage key `17be8d455b2bee1fbf0ed33a3b7c75763a32f1df22d9136b8778e6e3cd2fe2f8`
was associated with all 67 ~500 ms CSD jobs in the instrumented Pi trace. That
job association remains inferred from the ioctl → scheduler fence → hardware
submit chain; the trace does not contain a shared ioctl/job identifier.

A separate run using the same instrumented Mesa driver produced a SPIR-V module
with the identical shader-stage key. The binary and disassembly are in this
directory. Its SHA-256 is
`dbc89381cfe4b6299974feb1b8c7f2dd3bcf9501077aa11cb0060ae10d060f4c`.

The SPIR-V shows a compute shader with local size 32×1×1. Each invocation:

1. Reads FP16 vectors and a packed 32-bit integer, extracts sixteen two-bit
   values using shifts and `& 3`, and converts those values to FP16.
2. Uses FP16 fused multiply-add operations to apply a scale/offset expression
   and accumulate products with four values fetched from an input image, in a
   loop whose bound is supplied by a uniform.
3. Scales the accumulated vector, clamps it to [-10, 10], applies `tanh`,
   applies another scale, and stores an FP16 vector.

This is consistent with a 2-bit quantized matrix/vector-style operation fused
with a tanh-based output transform. The SPIR-V does not name its input tensors,
layer, or operator. It is not enough to identify the exact Gemma operation or
to prove the kernel's performance bottleneck. Workgroup launch dimensions,
actual uniform values, tensor bindings, and device profiling are still needed.
The module is input SPIR-V, not the final V3D machine code.

## Decode projection evidence

The model file's SHA-256 is
`181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c`.
Its static prefill/decode model has graph 0 operators 2064–2067: a
`FULLY_CONNECTED` followed by multiply, `TANH`, and multiply. The projection's
input is `[1, 1, 1536]`, its weight is INT2 `[262144, 1536]`, and its output
is `[1, 1, 262144]`. The original weight tensor has 262144 FP32 scales and
262144 zero points, quantized along dimension 0; all stored zero points are
zero. See `decode-projection-candidate.json` for the actual metadata and scale
array digest. These are static model types; the driver may use another runtime
representation.

The separately generated ML Drift program cache contains Broadcom V3D nodes
named `fc1x1_int2_weights -> mul -> tanh -> mul`. In one-token contexts its
GPU tensor references include 2697, 2698 and 2702, matching the graph's
projection input, weight, and final output, respectively. The cache records a
32×1×1 workgroup and a 65536×1×1 grid. See `ml-drift-candidates.json`; this
is a cache-to-model correspondence, not a trace-job identifier. The extracted
WGSL candidates in `wgsl-candidates` are selected by textual features and are
not proven to be the source of the captured SPIR-V.

A separate 32-prefill/one-decode-token Pi diagnostic recorded the same Mesa
shader key and SPIR-V SHA-256 as the earlier shader, and the driver recorded
direct command creation with 32×1×1 local size and 2048×1×1 workgroups. See
`native-driver-dispatch-evidence.json`. The capture was a diagnostic workload,
not the original translation run. Driver command creation does not prove which
kernel job executed it. In particular, the available evidence still does not
directly link the trace's 0x67c95000 job to the cached node or graph operators;
the projection is a strong candidate, not a confirmed attribution.

## Isolated LiteRT-LM 0.20 Vulkan-layer experiment

A separate Pi run loaded the LiteRT-LM 0.20.0 wheel from an isolated directory,
using the existing HPML Vulkan layer, an instrumented V3DV driver, 32 prefill
tokens, and one decode token. It completed on V3D and the layer recorded 4730
dispatches. None had Vulkan debug labels. Two dispatches had the same FNV64
fingerprint as the reference SPIR-V and took approximately 484 ms and 500 ms.
The layer did not dump the actual shader module in this run, so the 64-bit hash
match is corroborating evidence, not proof of shader identity. Its GPU clock is
not calibrated to Perfetto, and the layer waits for queue completion, changing
overlap. Do not merge its timestamps into a Perfetto trace as if synchronized.

`litert-020-vulkan-evidence.json` records the summary. The raw diagnostic files
are under `gpu-shader-debug/litert-020-vulkan-diagnostic/` in this workspace.
Use `python -m pipeline.gpu_vulkan_evidence --help` to summarize another layer
output. A newer runtime alone did not provide operator identities to the layer;
the upstream LiteRT profiler still needs a separately enabled and validated
native entry point, and neither source provides a shared kernel job identifier.
