#!/usr/bin/env bash
# Register every variant with LiteRT-LM under the ID gemma4_e2b_<name>, so `litert lm serve`
# can serve it, and write quant_eval/pi/models.tsv (name, model ID, file path) for the later scripts.
source "$(dirname "$0")/common.sh"
listing="$("${LITERT[@]}" list 2>/dev/null || true)"
printf 'official\t%s\t%s\n' "$OFFICIAL_ID" "$OFFICIAL_PATH" > "$MODELS_TSV"
grep -q "$OFFICIAL_ID" <<<"$listing" || echo "WARNING: official ID '$OFFICIAL_ID' not in 'litert lm list'; fix OFFICIAL_ID in config.env"
[[ -f "$OFFICIAL_PATH" ]] || echo "WARNING: OFFICIAL_PATH not found: $OFFICIAL_PATH (fix it in config.env)"
for v in $VARIANTS; do
  id="gemma4_e2b_${v}"; path="$REPO/$VARIANT_DIR/${id}.litertlm"
  [[ -f "$path" ]] || { echo "[missing] $path (run 01_fetch_variants.sh)"; continue; }
  if grep -q "$id" <<<"$listing"; then
    echo "[ok] $id already registered"
  else
    echo "+ ${LITERT[*]} import $path $id"
    "${LITERT[@]}" import "$path" "$id"
  fi
  printf '%s\t%s\t%s\n' "$v" "$id" "$path" >> "$MODELS_TSV"
done
"${LITERT[@]}" list
echo; echo "Wrote $MODELS_TSV:"; cat "$MODELS_TSV"
