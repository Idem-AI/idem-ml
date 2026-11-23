#!/usr/bin/env bash
# Prépare l'essai LOCAL d'OmniSVG (processeur, sans GPU) : Python 3.11 (uv), dépendances, code officiel figé, clé.
# Ne télécharge PAS les poids (voir download-weights.sh). Déjà fait sur le Mac de développement le 23/11/2026.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export UV_CACHE_DIR="$HERE/.uv/cache" UV_PYTHON_INSTALL_DIR="$HERE/.uv/python"

UV="$(command -v uv || true)"
[ -n "$UV" ] || UV="$HOME/Library/Python/3.9/bin/uv"
[ -x "$UV" ] || { python3 -m pip install --user -q uv; UV="$(python3 -m site --user-base)/bin/uv"; }

[ -d "$HERE/vendor/OmniSVG" ] || { mkdir -p "$HERE/vendor" && git clone -q https://github.com/OmniSVG/OmniSVG.git "$HERE/vendor/OmniSVG"; }
git -C "$HERE/vendor/OmniSVG" checkout -q 308b49b3e3df29c8b5424bbaa7f1f7c6ff218e8d

[ -d "$HERE/.venv" ] || "$UV" venv -q --python 3.11 "$HERE/.venv"
REQ="$HERE/requirements.txt"
[ "$(uname -s)-$(uname -m)" = "Darwin-x86_64" ] && REQ="$HERE/requirements-local-intel-mac.txt"
VIRTUAL_ENV="$HERE/.venv" "$UV" pip install -q -r "$REQ"

[ -f "$HERE/.env.local" ] || echo "OMNISVG_API_KEY=$(openssl rand -hex 24)" > "$HERE/.env.local"
echo "Environnement prêt. Étape suivante : $HERE/download-weights.sh"
