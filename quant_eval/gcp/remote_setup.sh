#!/usr/bin/env bash
# Runs on the VM (./vm.sh setup). Installs tmux + a Python venv with everything run_chrf.py needs.
set -euo pipefail
cd "$(dirname "$0")"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-pip tmux > /dev/null
[[ -d .venv ]] || python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q litert-lm-api sacrebleu huggingface_hub pyarrow psutil
python -c "import litert_lm, sacrebleu; from importlib.metadata import version; print('litert-lm-api', version('litert-lm-api'), '| cores', __import__('os').cpu_count())"
