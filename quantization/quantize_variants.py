"""Build many quantized Gemma 4 E2B variants from ONE unquantized .litertlm.

Why this way: export_hf (PyTorch -> LiteRT) is the slow, RAM-hungry step. Do it once
without quantization, then let AI Edge Quantizer (AEQ, now also called LiteRT Quantizer)
produce each variant from that float file.

    pip install litert-quantizer        # (older name: ai-edge-quantizer-nightly)
    python quantize_variants.py --list
    python quantize_variants.py --src out/float/model.litertlm --out-dir out/variants
    python quantize_variants.py --src ... --only g_mixed48 g_mixed48_b32 dyn_w8

Gemma 4 .litertlm has three sections that take separate recipes:
    tf_lite_embedder            token embedding table      (EMBEDDING_LOOKUP)
    tf_lite_per_layer_embedder  per-layer embeddings (PLE) (EMBEDDING_LOOKUP)
    tf_lite_prefill_decode      the transformer            (FULLY_CONNECTED, ...)
Inside a section, a later rule overrides an earlier one for the ops it matches
(same pattern as AEQ's built-in gemma4_mixed48 recipe).

NOTE: regexes for attention vs MLP (ATTN_RE / MLP_RE) are GUESSES. Open the float model
in Model Explorer, read the real op/tensor names, and fix them before trusting the
"attn8_mlp4" variant.
"""

import argparse
import json
import os
import time
import traceback

try:  # AEQ was renamed LiteRT Quantizer; same API
    from litert_quantizer import qtyping, recipe, recipe_manager
    from litert_quantizer.litert_quantizer import quantize_litertlm
except ImportError:
    from ai_edge_quantizer import qtyping, recipe, recipe_manager
    from ai_edge_quantizer.litert_quantizer import quantize_litertlm

Op = qtyping.TFLOperationName
G = qtyping.QuantGranularity
A = recipe.AlgorithmName

ATTN_RE = r".*(attn|attention).*"   # TODO: verify in Model Explorer
MLP_RE = r".*(mlp|ffw|feed_forward).*"  # TODO: verify in Model Explorer
PLE_RE = "per_layer"                # from AEQ's own gemma4 recipes


# ----------------------------------------------------------------- builders

def dyn(bits, op, regex=".*", gran=G.CHANNELWISE, algo=A.MIN_MAX_UNIFORM_QUANT):
    """Dynamic: int weights, activations quantized on the fly -> integer matmul."""
    m = recipe_manager.RecipeManager()
    m.add_dynamic_config(regex=regex, operation_name=op, num_bits=bits,
                         granularity=gran, algorithm_key=algo)
    return m.get_quantization_recipe()


def wo(bits, op, regex=".*", algo=A.MIN_MAX_UNIFORM_QUANT):
    """Weight-only: int weights dequantized to float -> float matmul."""
    m = recipe_manager.RecipeManager()
    m.add_weight_only_config(regex=regex, operation_name=op, num_bits=bits, algorithm_key=algo)
    return m.get_quantization_recipe()


def gemma4(emb, body, ple_fc=None, extra=()):
    """Assemble a per-section recipe.
    emb:    rule list for both embedding tables
    body:   rule list for the transformer FCs
    ple_fc: rule list overriding the per-layer-embedding FCs (None = same as body)
    extra:  further override rule lists for the transformer, applied last
    """
    pd = list(body)
    if ple_fc is not None:
        pd += ple_fc
    for e in extra:
        pd += e
    return {
        "tf_lite_embedder": emb,
        "tf_lite_per_layer_embedder": emb,
        "tf_lite_prefill_decode": pd,
    }


FC, EMB = Op.FULLY_CONNECTED, Op.EMBEDDING_LOOKUP
PLE8 = dyn(8, FC, regex=PLE_RE)  # Google keeps PLE FCs at 8 bits


def variants() -> dict[str, tuple[str, callable]]:
    v = {
        # ---- Google's built-in Gemma 4 recipes (reference points)
        "g_mixed48":     ("AEQ built-in: int4 channelwise, PLE FC int8", recipe.gemma4_mixed48),
        "g_mixed48_hr":  ("built-in + Hadamard rotation on the int4 ops", recipe.gemma4_mixed48_hr),
        "g_mixed48_b32": ("built-in, int4 blockwise-32", recipe.gemma4_mixed48_b32),
        "g_mixed48_b64": ("built-in, int4 blockwise-64", recipe.gemma4_mixed48_b64),

        # ---- Axis: granularity (extends the b32/b64 pair)
        "mixed48_b128": ("int4 blockwise-128, PLE FC int8",
                         lambda: gemma4(dyn(4, EMB, gran=G.BLOCKWISE_128),
                                        dyn(4, FC, gran=G.BLOCKWISE_128), PLE8)),
        "mixed48_b256": ("int4 blockwise-256, PLE FC int8",
                         lambda: gemma4(dyn(4, EMB, gran=G.BLOCKWISE_256),
                                        dyn(4, FC, gran=G.BLOCKWISE_256), PLE8)),

        # ---- Axis: bit width (uniform, channelwise)
        "dyn_w8":        ("everything int8 channelwise",
                          lambda: gemma4(dyn(8, EMB), dyn(8, FC))),
        "dyn_w4_all":    ("everything int4 incl. PLE FC (ablation of Google's 8-bit PLE rule)",
                          lambda: gemma4(dyn(4, EMB), dyn(4, FC))),
        "dyn_w2_b32":    ("int2 blockwise-32 body, int8 PLE, int4 emb (expected to break: lower bound)",
                          lambda: gemma4(dyn(4, EMB), dyn(2, FC, gran=G.BLOCKWISE_32), PLE8)),

        # ---- Axis: bit width, float end. FP16 weights (float casting), compute stays float.
        #   Quality upper bound. CAUTION: kernels may expand fp16 weights to fp32 at load
        #   time, so peak RAM can approach the fp32 model size; check it fits on the Pi.
        "wo_fp16":       ("weight-only fp16 (float casting): quality upper bound",
                          lambda: gemma4(wo(16, EMB, algo=A.FLOAT_CASTING),
                                         wo(16, FC, algo=A.FLOAT_CASTING))),

        # ---- Axis: compute mode (integer vs float matmul)
        "wo_w8":         ("weight-only int8 (float compute)",
                          lambda: gemma4(wo(8, EMB), wo(8, FC))),
        "wo_w4":         ("weight-only int4 body, int8 PLE (float compute)",
                          lambda: gemma4(wo(4, EMB), wo(4, FC), wo(8, FC, regex=PLE_RE))),

        # ---- Axis: mixed precision placement
        "emb8_b32":      ("int4 b32 body, int8 embeddings, int8 PLE",
                          lambda: gemma4(dyn(8, EMB), dyn(4, FC, gran=G.BLOCKWISE_32), PLE8)),
        "attn8_mlp4":    ("int8 attention, int4 b32 MLP, int8 PLE (fix ATTN_RE/MLP_RE first!)",
                          lambda: gemma4(dyn(4, EMB), dyn(4, FC, gran=G.BLOCKWISE_32), PLE8,
                                         extra=[dyn(8, FC, regex=ATTN_RE)])),
    }

    # ---- Axis: algorithm (same int4 layout as g_mixed48, different rounding/clipping)
    #   min-max (g_mixed48) vs Hadamard rotation (g_mixed48_hr) vs OCTAV vs MSE-optimal scales.
    #   GPTQ also exists (A.GPTQ) but needs calibration data through the Python API.
    for key, label in [("OCTAV", "OCTAV optimal clipping"), ("MSE", "MSE-optimal scale search")]:
        algo = getattr(A, key, None)
        if algo is not None:
            v[f"mixed48_{key.lower()}"] = (
                f"int4 channelwise with {label}, int8 PLE",
                lambda algo=algo: gemma4(dyn(4, EMB, algo=algo), dyn(4, FC, algo=algo), PLE8),
            )
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="unquantized .litertlm from export_float.sh")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "variants"))
    ap.add_argument("--only", nargs="*", help="subset of variant names")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    v = variants()
    if args.list or not args.src:
        for name, (desc, _) in v.items():
            print(f"{name:16s} {desc}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    names = args.only or list(v)
    failed = []
    for name in names:
        desc, build = v[name]
        out = os.path.join(args.out_dir, f"gemma4_e2b_{name}.litertlm")
        if os.path.exists(out):
            print(f"[skip] {out} exists")
            continue
        print(f"=== {name}: {desc}", flush=True)
        t0 = time.time()
        # A .litertlm bundle holds several TFLite sections (embedder, per-layer embedder,
        # prefill/decode). quantize_litertlm quantizes each section with the recipe keyed by its
        # model_type and rebuilds the bundle. (quantizer.Quantizer only takes a single .tflite.)
        recipe_path = os.path.join(args.out_dir, f"{name}.recipe.json")
        with open(recipe_path, "w") as f:
            json.dump(build(), f, indent=1)
        produced = os.path.join(
            args.out_dir, f"{os.path.splitext(os.path.basename(args.src))[0]}_{name}.recipe.litertlm")
        try:
            status = quantize_litertlm(args.src, recipe_path, output_dir=args.out_dir, overwrite_outputs=True)
        except Exception:  # keep going; one bad recipe should not kill the batch
            print(f"[FAILED] {name}:")
            traceback.print_exc()
            failed.append(name)
            continue
        if status != 0 or not os.path.exists(produced):
            print(f"[FAILED] {name}: quantize_litertlm returned {status}; expected {produced}")
            failed.append(name)
            continue
        os.replace(produced, out)
        size_gb = os.path.getsize(out) / 1e9
        print(f"    -> {out}  {size_gb:.2f} GB  ({time.time() - t0:.0f}s)")
    if failed:
        print("failed:", " ".join(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
