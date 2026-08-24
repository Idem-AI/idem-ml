#!/usr/bin/env bash
# setup-local.sh — Installe Ollama et télécharge le modèle GLM pour le dev local.
#
# Usage : ./scripts/setup-local.sh [MODEL_NAME]
# Exemple : ./scripts/setup-local.sh glm4:9b-chat-q4_K_M

set -euo pipefail

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

# Modèle par défaut. Sur un Mac Intel avec 32 GB de RAM, la version quantifiée
# Q4_K_M du GLM-4 9B est le meilleur compromis qualité/performance :
#   - ~5.5 GB en mémoire (confortable sur 32 GB)
#   - Qualité quasi identique au modèle complet
#   - Vitesse acceptable en CPU (~3-5 tokens/s sur i9)
MODEL_NAME="${1:-glm4:9b-chat-q4_K_M}"

OLLAMA_URL="http://localhost:11434"

# ──────────────────────────────────────────────────────────────────────────────
# 1. Vérifier / Installer Ollama
# ──────────────────────────────────────────────────────────────────────────────

if command -v ollama &>/dev/null; then
  echo "✅ Ollama est déjà installé : $(ollama --version)"
else
  echo "📦 Installation d'Ollama..."
  if [[ "$(uname)" == "Darwin" ]]; then
    # macOS — installer via le .dmg officiel ou brew
    if command -v brew &>/dev/null; then
      brew install ollama
    else
      echo "❌ Homebrew non trouvé. Installez Ollama manuellement depuis https://ollama.com/"
      exit 1
    fi
  else
    # Linux
    curl -fsSL https://ollama.com/install.sh | sh
  fi
fi

# ──────────────────────────────────────────────────────────────────────────────
# 2. Démarrer Ollama si nécessaire
# ──────────────────────────────────────────────────────────────────────────────

if ! curl -sf "$OLLAMA_URL/api/tags" &>/dev/null; then
  echo "🚀 Démarrage d'Ollama en arrière-plan..."
  ollama serve &
  OLLAMA_PID=$!
  # Attendre que le serveur soit prêt
  for i in {1..30}; do
    if curl -sf "$OLLAMA_URL/api/tags" &>/dev/null; then
      break
    fi
    sleep 1
  done
  echo "✅ Ollama démarré (PID: $OLLAMA_PID)"
else
  echo "✅ Ollama tourne déjà sur $OLLAMA_URL"
fi

# ──────────────────────────────────────────────────────────────────────────────
# 3. Télécharger le modèle
# ──────────────────────────────────────────────────────────────────────────────

echo ""
echo "📥 Téléchargement du modèle : $MODEL_NAME"
echo "   (cela peut prendre plusieurs minutes la première fois)"
echo ""

ollama pull "$MODEL_NAME"

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "✅ Installation terminée !"
echo ""
echo "  Modèle    : $MODEL_NAME"
echo "  Endpoint  : $OLLAMA_URL/v1  (compatible OpenAI)"
echo ""
echo "  Pour tester :"
echo "    curl $OLLAMA_URL/v1/chat/completions \\"
echo "      -H 'Content-Type: application/json' \\"
echo "      -d '{\"model\": \"$MODEL_NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"Bonjour\"}]}'"
echo ""
echo "  Dans le dépôt idem (.env.dev) :"
echo "    IDEM_LLM_URL=$OLLAMA_URL/v1"
echo "════════════════════════════════════════════════════════════════"
