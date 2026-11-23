# OmniSVG — serveur de logos d'IDEM

OmniSVG ([dépôt](https://github.com/OmniSVG/OmniSVG), [modèle](https://huggingface.co/OmniSVG/OmniSVG1.1_8B)) dessine des
SVG à partir d'un texte ou d'une image. Le moteur de logos de l'API IDEM (`apps/api/api/services/logo-engine`)
l'appelle par HTTP. Il ne charge jamais le modèle lui-même.

## Rôle dans IDEM

| Où | Ce que fait OmniSVG | Ce que fait le moteur |
|---|---|---|
| Création de logo, cran Ultra | dessine 4 symboles par direction du directeur de création, toutes les directions en une passe GPU | convertit chaque SVG en Logo IR aux couleurs de la charte, pose le nom, mesure, puis fait départager par le jury et le critique avec les brouillons de l'auteur |
| « Améliorer mon logo », logo sans texte | vectorise l'image de l'original (3 candidats) | garde les candidats ressemblants comme proposition « fidèle » |

OmniSVG ne sait pas écrire du texte. Le nom de la marque est toujours posé par le moteur typographique.

Sans `OMNISVG_URL` côté API, ou si le serveur est en panne, occupé ou trop lent, les logos se font exactement comme avant.

## Licence : 8B seulement

| Modèle | Base | Licence de la base | Usage IDEM |
|---|---|---|---|
| **OmniSVG1.1_8B** | Qwen2.5-VL-7B-Instruct | Apache 2.0 | **oui** |
| OmniSVG1.1_4B | Qwen2.5-VL-3B-Instruct | Qwen Research (usage commercial interdit) | non : démarre seulement avec `OMNISVG_ALLOW_RESEARCH_LICENSE=1`, pour un essai local |

Les poids et le code d'OmniSVG sont sous Apache 2.0. Le jeu de données MMSVG (CC BY-NC-SA) ne sert qu'à l'entraînement et n'est pas utilisé ici.

## Matériel

- GPU NVIDIA avec **≥ 32 Go** de mémoire. La 8B occupe ≈ 26 Go, plus le cache de génération. Cartes qui conviennent : L40S 48 Go, A100 40/80 Go, H100, RTX 5090 32 Go.
- Disque : ≈ 35 Go de poids (17 Go OmniSVG + 16 Go Qwen2.5-VL-7B) dans le volume `/models/hf`.
- Durée (chiffres de l'éditeur) : ≈ 20 s pour 1 024 jetons. Le moteur demande 1 024 jetons au plus par symbole et groupe les 3 directions × 6 séquences dans une seule passe.

## Lancer

```bash
cd idem-ml/docker
export OMNISVG_API_KEY=$(openssl rand -hex 32)
docker compose --profile omnisvg up -d omnisvg      # 1er démarrage : téléchargement des poids
curl -s localhost:8090/health                        # {"ready": true, "model": "OmniSVG1.1_8B", …}
```

Côté API IDEM (Infisical, projet `api`) :

```env
OMNISVG_URL=http://<hôte-gpu>:8090
OMNISVG_API_KEY=<la même clé>
OMNISVG_DEADLINE_MS=90000   # facultatif
```

Poids déjà téléchargés : `huggingface-cli download OmniSVG/OmniSVG1.1_8B --local-dir /srv/omnisvg-8b`, puis `OMNISVG_WEIGHT_PATH=/srv/omnisvg-8b` (et `OMNISVG_BASE_PATH` pour Qwen2.5-VL-7B), en montant ces dossiers dans le conteneur.

## Essai local sur processeur (Mac sans GPU NVIDIA)

Pour voir la qualité, pas la vitesse : un symbole prend plusieurs minutes. La 4B est autorisée **ici seulement**.

```bash
cd idem-ml/services/omnisvg
./setup-local.sh        # Python 3.11 (uv), dépendances, code officiel figé, clé (.env.local). Déjà fait le 23/11/2026.
./download-weights.sh   # ≈ 15 Go, reprend après une coupure ; à relancer tant qu'il n'a pas fini
./run-local.sh          # serveur sur 127.0.0.1:8090 (chargement ≈ 1 à 3 min)
./smoke-test.sh         # dans un 2e terminal : 1 symbole → /tmp/omnisvg-essai.svg
```

Ensuite, relancer l'API IDEM et créer un logo. `apps/api/.env` contient déjà `OMNISVG_URL=http://127.0.0.1:8090`, la clé, 2 candidats par direction, 768 jetons et une échéance de 10 min.

Particularités du mode local, gérées par `server.py` et les scripts :
- **float32 sur processeur** : le code officiel interroge CUDA dès son import, une réponse « non » est posée avant.
- **Mac Intel** : PyTorch 2.2.2 et NumPy 1.26, la dernière version de PyTorch publiée pour macOS x86_64 (`requirements-local-intel-mac.txt`).
- **Sans libcairo** (Homebrew injoignable), `compat/cairosvg.py` rend les SVG avec resvg. L'image Docker garde le vrai CairoSVG.
- Caches de uv et de Hugging Face dans le dépôt (`.uv/`, `models/hf-home/`), ignorés par git.

## Variables

| Variable | Défaut | Rôle |
|---|---|---|
| `OMNISVG_API_KEY` | (requise) | clé Bearer attendue des apps |
| `OMNISVG_MODEL_SIZE` | `8B` | taille du modèle (voir Licence) |
| `OMNISVG_WEIGHT_PATH` / `OMNISVG_BASE_PATH` | Hugging Face | dossiers locaux des poids |
| `OMNISVG_MAX_QUEUE` | `4` | demandes en attente au plus ; au-delà, réponse 503 « occupé » et l'API passe sans OmniSVG |
| `OMNISVG_MAX_SEQUENCES` | `32` | séquences d'une passe groupée ; au-delà, ou si la mémoire manque, génération demande par demande |
| `OMNISVG_INSECURE_LOCAL` | — | `1` : démarre sans clé (sur sa machine seulement) |

## API

`GET /health` : 200 quand le modèle est chargé, 503 pendant le chargement ou en panne.

`POST /v1/text-to-svg`, avec `Authorization: Bearer <clé>` :

```json
{ "prompts": [{ "id": "d0", "text": "Logo icon: a minimal flat pictogram showing a seed…" }],
  "candidates": 4, "subtype": "icon", "max_tokens": 1024, "seed": 42, "deadline_ms": 90000 }
```

Réponse : `{ "model": "OmniSVG1.1_8B", "ms": 18400, "results": [{ "id": "d0", "candidates": [{ "svg": "<svg …>", "paths": 7 }] }] }`

`POST /v1/image-to-svg` : `{ "image_base64": "<PNG>", "candidates": 3 }` renvoie `{ "candidates": [...] }`.

Les SVG reçus sont bruts : viewBox 0–200, un `<path fill>` par couleur, peints dans l'ordre. La conversion en Logo IR est faite par l'API (`logo-engine/vector/import.ts`).

## Exploitation

- **Une génération à la fois par GPU**, avec une file courte. Une demande restée dans la file au-delà de son `deadline_ms` n'est pas calculée.
- **Journaux** : JSON d'une ligne sur stdout, sans contenu (ni demande, ni image, ni SVG). `alert="critical"` signale un échec de chargement du modèle.
- **Code officiel figé** sur le commit `308b49b` (Dockerfile, `OMNISVG_COMMIT`). Avant de le changer, relire `inference.py`, `tokenizer.py` et `decoder.py`, car le serveur appelle leurs fonctions (`load_models`, `prepare_inputs`, `generate_candidates`, `preprocess_image_for_svg`, `svg_tokenizer`).
- **Pas de vLLM** : OmniSVG produit des jetons maison (commandes, coordonnées, couleurs) que seul son tokenizer deepsvg relit.
