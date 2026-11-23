#!/usr/bin/env bash
# Premier essai : attend que le modèle soit chargé, demande 1 symbole, l'enregistre dans /tmp/omnisvg-essai.svg.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
set -a; source "$HERE/.env.local"; set +a
URL="${OMNISVG_URL:-http://127.0.0.1:8090}"
until curl -fsS "$URL/health" >/dev/null 2>&1; do echo "chargement du modèle…"; sleep 10; done
curl -fsS "$URL/health"; echo
echo "Génération (sur processeur : plusieurs minutes)…"
time curl -fsS -X POST "$URL/v1/text-to-svg" -H "authorization: Bearer $OMNISVG_API_KEY" -H 'content-type: application/json' \
  -d '{"prompts":[{"id":"d0","text":"Logo icon: a minimal flat pictogram showing a seed sprouting into a leaf. Bold simple geometric shapes, 2 solid flat colors (dark blue, orange), centered on a white background. No text, no letters."}],"candidates":1,"max_tokens":768,"deadline_ms":600000}' \
  | "$HERE/.venv/bin/python" -c 'import json,sys; r=json.load(sys.stdin); c=r["results"][0]["candidates"]; print(r["ms"],"ms,",len(c),"candidat(s)"); c and open("/tmp/omnisvg-essai.svg","w").write(c[0]["svg"]); c and print("→ /tmp/omnisvg-essai.svg")'
