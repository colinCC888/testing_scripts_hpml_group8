#!/usr/bin/env bash
# Download the quantized variants + manifest from Hugging Face and verify their sha256.
source "$(dirname "$0")/common.sh"
INCLUDE=()
for v in $VARIANTS; do INCLUDE+=("variants/gemma4_e2b_${v}.litertlm"); done
mkdir -p "$(dirname "$VARIANT_DIR")"
hf download "$HF_REPO" "${INCLUDE[@]}" manifest.json --local-dir "$(dirname "$VARIANT_DIR")"
python3 - "$(dirname "$VARIANT_DIR")" $VARIANTS <<'PY'
import hashlib, json, os, sys
root, names = sys.argv[1], sys.argv[2:]
manifest = json.load(open(os.path.join(root, "manifest.json")))
bad = 0
for n in names:
    path = os.path.join(root, "variants", f"gemma4_e2b_{n}.litertlm")
    want = manifest.get(n, {}).get("sha256")
    if not os.path.exists(path):
        print(f"MISSING  {n}"); bad += 1; continue
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    ok = want is None or h.hexdigest() == want
    print(f"{'OK      ' if ok else 'CORRUPT '} {n:16s} {os.path.getsize(path) / 1e9:.2f} GB" + ("" if want else "  (no sha in manifest)"))
    bad += not ok
sys.exit(1 if bad else 0)
PY
df -h "$REPO" | tail -1
