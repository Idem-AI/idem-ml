#!/usr/bin/env bash
# Télécharge les poids d'OmniSVG + de sa base Qwen dans idem-ml/models/base (≈ 15 Go pour la 4B, ≈ 33 Go pour la 8B).
# Relançable à volonté : un téléchargement coupé REPREND là où il s'est arrêté.
#   ./download-weights.sh          # 4B (licence Qwen Research : essai local seulement)
#   OMNISVG_MODEL_SIZE=8B ./download-weights.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ML="$(cd "$HERE/../.." && pwd)"
SIZE="${OMNISVG_MODEL_SIZE:-4B}"
if [ "$SIZE" = "4B" ]; then BASE=Qwen/Qwen2.5-VL-3B-Instruct; else BASE=Qwen/Qwen2.5-VL-7B-Instruct; fi
export HF_HOME="$ML/models/hf-home" HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DOWNLOAD_TIMEOUT=60
CLI="$HERE/.venv/bin/huggingface-cli"
[ -x "$CLI" ] || { echo "Lancer d'abord $HERE/setup-local.sh"; exit 1; }
mkdir -p "$ML/models/base"

fetch() { # dépôt, dossier — jusqu'à 20 reprises si la connexion coupe
  for attempt in $(seq 1 20); do
    if "$CLI" download "$1" --local-dir "$2"; then return 0; fi
    echo "Coupure (essai $attempt/20), reprise dans 15 s…"; sleep 15
  done
  return 1
}
echo "1/2 OmniSVG1.1_$SIZE"; fetch "OmniSVG/OmniSVG1.1_$SIZE" "$ML/models/base/OmniSVG1.1_$SIZE"
echo "2/2 ${BASE#Qwen/}";    fetch "$BASE" "$ML/models/base/${BASE#Qwen/}"
ls "$ML/models/base/OmniSVG1.1_$SIZE/pytorch_model.bin" >/dev/null && echo "Poids prêts. Lancer : $HERE/run-local.sh"
