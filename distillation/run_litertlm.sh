#!/usr/bin/env bash
# Load a .litertlm bundle and translate one sentence in each direction on the CPU.
# Runs on Raspberry Pi OS 64-bit (aarch64) and on Linux x86-64 or macOS hosts.
# Usage: bash run_litertlm.sh path/to/model.litertlm
set -euo pipefail
cd "$(dirname "$0")"
model=${1:?Usage: bash run_litertlm.sh path/to/model.litertlm}

if [ ! -x .venv-runtime/bin/litert-lm ]; then
  rm -rf .venv-runtime  # Discard a half-created environment.
  if command -v uv >/dev/null; then
    UV_PYTHON_PREFERENCE=only-managed uv venv --python 3.12 .venv-runtime
    uv pip install --python .venv-runtime/bin/python 'litert-lm==0.20.0'
  else
    python3 -m venv .venv-runtime
    .venv-runtime/bin/python -m pip install 'litert-lm==0.20.0'
  fi
fi

# The same prompt format that teacher.py and train.py use (data.translation_prompt).
for prompt in \
  $'Translate the following Chinese text into English. Output only the translation, without explanation or quotation marks.\n\nText:\n火车要开了。' \
  $'Translate the following English text into Simplified Chinese. Output only the translation, without explanation or quotation marks.\n\nText:\nThe library closes at six.'; do
  echo "=== $(head -n 1 <<< "$prompt")"
  .venv-runtime/bin/litert-lm run "$model" --backend=cpu --prompt="$prompt"
done
