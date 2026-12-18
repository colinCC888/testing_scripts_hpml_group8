"""Write a bf16 checkpoint whose weights are quantized and dequantized the way LiteRT Quantizer
does it (symmetric min-max, one scale per output channel or row; int8 uses [-127, 127]), so
vLLM on the GPU shows the quality of a quantized .litertlm without exporting it.

Usage: fakequant.py <merged_dir> <out_dir> [--fc 4] [--ple-fc 8] [--emb 4] [--ple-emb 4]
Bits 0 leaves that group in bf16. Built for the g_mixed48 recipe only (see group()).
"""
import argparse, re, shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

LM = "model.language_model."
FC_RE = re.compile(r"layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")
PLE_FC_RE = re.compile(r"(layers\.\d+\.per_layer_(input_gate|projection)|per_layer_model_projection)\.weight$")


def fake_quant(w, bits):
    """Per-row symmetric quantize-dequantize (row = output channel or vocabulary entry)."""
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax if bits >= 8 else -(2 ** (bits - 1))  # narrow range only at 8+ bits
    out = torch.empty_like(w)
    for i in range(0, w.shape[0], 8192):  # chunks keep fp32 copies small for the 2.3B-entry PLE table
        x = w[i:i + 8192].cuda().float()
        scale = (x.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-9)
        out[i:i + 8192] = (torch.round(x / scale).clamp(qmin, qmax) * scale).to(w.dtype).cpu()
    return out


def group(name):
    """Which g_mixed48 recipe group a checkpoint tensor belongs to, or None if LiteRT keeps it float.

    This file targets the g_mixed48 recipe only. The groups were worked out by hand from the
    Gemma 4 E2B model structure, so another recipe needs this function changed.
    """
    if not name.startswith(LM):
        return None
    rest = name[len(LM):]
    if rest == "embed_tokens.weight":
        return "emb"
    if rest == "embed_tokens_per_layer.weight":
        return "ple_emb"
    if FC_RE.search(rest):
        return "fc"
    if PLE_FC_RE.search(rest):
        return "ple_fc"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("merged", type=Path)
    p.add_argument("out", type=Path)
    for g, bits in (("fc", 4), ("ple-fc", 8), ("emb", 4), ("ple-emb", 4)):
        p.add_argument(f"--{g}", type=int, default=bits)
    a = p.parse_args()
    bits = {"fc": a.fc, "ple_fc": a.ple_fc, "emb": a.emb, "ple_emb": a.ple_emb}
    state = load_file(a.merged / "model.safetensors")
    counts = {}
    for name, w in state.items():
        g = group(name)
        if g and bits[g]:
            state[name] = fake_quant(w, bits[g])
            counts[g] = counts.get(g, 0) + 1
    print("quantized tensors:", counts, "bits:", bits)
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.merged.iterdir():
        if f.name != "model.safetensors" and f.is_file():
            shutil.copy(f, a.out / f.name)
    save_file(state, a.out / "model.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    main()
