#!/usr/bin/env bash
# Lance OmniSVG en LOCAL (127.0.0.1:8090). 4B = licence Qwen Research : essai local seulement.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ML="$(cd "$HERE/../.." && pwd)"
set -a; source "$HERE/.env.local"; set +a
export OMNISVG_MODEL_SIZE="${OMNISVG_MODEL_SIZE:-4B}"
if [ "$OMNISVG_MODEL_SIZE" = "4B" ]; then
  export OMNISVG_ALLOW_RESEARCH_LICENSE=1
  export OMNISVG_BASE_PATH="$ML/models/base/Qwen2.5-VL-3B-Instruct"
else
  export OMNISVG_BASE_PATH="$ML/models/base/Qwen2.5-VL-7B-Instruct"
fi
export OMNISVG_WEIGHT_PATH="$ML/models/base/OmniSVG1.1_$OMNISVG_MODEL_SIZE"
export OMNISVG_REPO="$HERE/vendor/OmniSVG"
export OMNISVG_HOST=127.0.0.1
export HF_HUB_OFFLINE=1 HF_HOME="$ML/models/hf-home"
[ -f "$OMNISVG_WEIGHT_PATH/pytorch_model.bin" ] || { echo "Poids absents : lancer d'abord $HERE/download-weights.sh"; exit 1; }
exec "$HERE/.venv/bin/python" "$HERE/server.py"
