# Sourced by the quant_eval/pi scripts: repo paths, config, litert CLI detection, model list.
set -euo pipefail
PI_EVAL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$PI_EVAL/../.." && pwd)"
cd "$REPO"
# shellcheck source=config.env
source "$PI_EVAL/config.env"
MODELS_TSV="$PI_EVAL/models.tsv"     # written by 02_register_models.sh: name <tab> model_id <tab> path

# The team uses `litert lm ...`; the docs also show `litert-lm ...`. Use whichever exists.
if command -v litert >/dev/null 2>&1 && litert lm --help >/dev/null 2>&1; then
  LITERT=(litert lm)
elif command -v litert-lm >/dev/null 2>&1; then
  LITERT=(litert-lm)
else
  echo "LiteRT-LM CLI not found (neither 'litert lm' nor 'litert-lm')." >&2; exit 1
fi

need_models_tsv () {
  [[ -f "$MODELS_TSV" ]] || { echo "Run quant_eval/pi/02_register_models.sh first." >&2; exit 1; }
}
