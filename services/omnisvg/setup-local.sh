#!/usr/bin/env bash
# Prépare l'essai LOCAL d'OmniSVG (processeur, sans GPU) : Python 3.11 (uv), dépendances, code officiel figé, poids.
# 4B par défaut : licence Qwen Research → essai local seulement, JAMAIS en production (voir README).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ML="$(cd "$HERE/../.." && pwd)"
SIZE="${OMNISVG_MODEL_SIZE:-4B}"
if [ "$SIZE" = "4B" ]; then BASE=Qwen/Qwen2.5-VL-3B-Instruct; else BASE=Qwen/Qwen2.5-VL-7B-Instruct; fi

command -v uv >/dev/null || { echo "uv manquant : brew install uv"; exit 1; }
[ -d "$HERE/vendor/OmniSVG" ] || { mkdir -p "$HERE/vendor" && git clone -q https://github.com/OmniSVG/OmniSVG.git "$HERE/vendor/OmniSVG"; }
git -C "$HERE/vendor/OmniSVG" checkout -q 308b49b3e3df29c8b5424bbaa7f1f7c6ff218e8d

[ -d "$HERE/.venv" ] || uv venv --python 3.11 "$HERE/.venv"
REQ="$HERE/requirements.txt"
if [ "$(uname -s)-$(uname -m)" = "Darwin-x86_64" ]; then REQ="$HERE/requirements-local-intel-mac.txt"; fi
VIRTUAL_ENV="$HERE/.venv" uv pip install -r "$REQ"

mkdir -p "$ML/models/base"
"$HERE/.venv/bin/huggingface-cli" download "OmniSVG/OmniSVG1.1_$SIZE" --local-dir "$ML/models/base/OmniSVG1.1_$SIZE"
"$HERE/.venv/bin/huggingface-cli" download "$BASE" --local-dir "$ML/models/base/${BASE#Qwen/}"

[ -f "$HERE/.env.local" ] || echo "OMNISVG_API_KEY=$(openssl rand -hex 24)" > "$HERE/.env.local"
echo "Prêt. Lancer : $HERE/run-local.sh"
