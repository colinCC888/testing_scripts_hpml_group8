#!/usr/bin/env bash
# Download IWSLT2017 zh-en test and WMT24++ en-zh_CN into sweep/data/prepared (once).
# Reads IWSLT from the parquet branch (refs/convert/parquet); main only has a loader script.
source "$(dirname "$0")/common.sh"
if [[ -f sweep/data/prepared/manifest.json ]]; then
  echo "Data already prepared: sweep/data/prepared/manifest.json"; exit 0
fi
python3 - <<'PY'
import sys
sys.path.insert(0, "sweep")
from prepare_datasets import prepare
prepare("sweep/data/prepared", "test", False, "refs/convert/parquet", None)
PY
