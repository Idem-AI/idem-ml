# Passerelle d'idem-ml : basculer IDEM d'OpenRouter vers nos machines

Aujourd'hui, IDEM envoie tout à OpenRouter. La passerelle parle **le même protocole qu'OpenRouter** (`/chat/completions`, `/images`, `/videos`) et sert **les mêmes identifiants de modèles**. Le jour où les GPU sont là, on lance les serveurs ici et on change **un seul réglage** côté IDEM.

```
IDEM (API, iVision via l'API, iCode)
   │  IDEM_AI_BACKEND=openrouter (défaut)  ──►  OpenRouter
   │  IDEM_AI_BACKEND=idem-ml              ──►  passerelle :8080 ──► llm-text     (vLLM)       DeepSeek V4.1 Flash 1017
   │                                                      ├──► image-flux2  (diffusers)  FLUX.2 klein 4B
   │                                                      ├──► video-wan-fast    (diffusers)  Wan 2.2 TI2V-5B
   │                                                      └──► video-wan-quality (diffusers)  Wan 2.2 I2V-A14B
   └─ voix off (ElevenLabs) et recherche web : TOUJOURS OpenRouter
```

## Ce qui est servi

| IDEM demande | Servi ici par | Licence | Matériel | Service compose |
|---|---|---|---|---|
| `deepseek/deepseek-v4.1-flash-1017` (texte, vision, code iCode : le modèle unique) | le même modèle, vLLM | MIT | lourd : plusieurs GPU 80 Go (`LLM_TENSOR_PARALLEL`, 8 par défaut) | `llm-text` (profil `text`) |
| `black-forest-labs/flux.2-klein-4b` (images) | le même modèle | Apache 2.0 | 1 GPU 24 Go | `image-flux2` (profil `image`) |
| `google/gemini-3.1-flash-image` (mises en situation de la charte) | FLUX.2 klein 4B (lit 4 images de référence) | Apache 2.0 | idem | idem |
| `google/veo-3.1-fast` (clips rapides) | Wan 2.2 TI2V-5B, 1280×704, 24 i/s, 5 s max | Apache 2.0 | 1 GPU 24–48 Go | `video-wan-fast` (profil `video`) |
| `google/veo-3.1` (clips qualité, image de départ) | Wan 2.2 I2V-A14B, 1280×720, 16 i/s, 5 s max | Apache 2.0 | 1 GPU 80 Go | `video-wan-quality` (profil `video-quality`) |
| `elevenlabs/eleven-v4` (voix off) | **non servi** : reste chez OpenRouter (décision produit) | — | — | — |
| OmniSVG (`logo:idem-ml`) | `/v1/text-to-svg`, `/v1/image-to-svg` proxifiés par la passerelle | Apache 2.0 | 1 GPU ≥ 32 Go | `omnisvg` (profil `omnisvg`) |

La table complète, alias compris, est dans [`models.yaml`](models.yaml). Un modèle que la passerelle ne sert pas répond `404 model_not_served`, et IDEM le demande alors à OpenRouter.

Le clip IA est recadré par la scène. Wan s'arrête à environ 5 s là où Veo va jusqu'à 8 s : la scène boucle ou coupe le plan.

## Lancer (sur la machine GPU)

```bash
cd idem-ml/docker
cp .env.example .env          # puis remplir IDEM_ML_API_KEY, IDEM_ML_INTERNAL_KEY (openssl rand -hex 32), HF_TOKEN
docker compose up -d gateway
docker compose --profile text up -d llm-text            # quand les GPU du texte sont là
docker compose --profile image up -d image-flux2
docker compose --profile video up -d video-wan-fast
docker compose --profile video-quality up -d video-wan-quality
curl -s localhost:8080/health                           # {"ready": true, "models": {"deepseek/…": true, …}}
```

On lance seulement ce que les ressources permettent. Un serveur absent répond 503, et IDEM repart chez OpenRouter **pour ce modèle seulement**. Pour ne pas payer ce détour à chaque appel : `GATEWAY_DISABLED=wan-ai/wan2.2-i2v-a14b`, et sans GPU 80 Go `VEO_QUALITY_TARGET=wan-ai/wan2.2-ti2v-5b`.

## Basculer IDEM

Dans Infisical (projets `api` **et** `appgen`) :

```env
IDEM_AI_BACKEND=idem-ml            # tout sur idem-ml (texte, image, vidéo, logo)
IDEM_ML_URL=http://<hôte-gpu>:8080
IDEM_ML_API_KEY=<la même clé que la passerelle>
```

Une seule variable, plusieurs valeurs possibles :

```env
IDEM_AI_BACKEND=idem-ml                                     # tout
IDEM_AI_BACKEND=image:idem-ml,logo:idem-ml,text:openrouter  # mixte
```

- **À chaud, sans redéploiement** (API seulement, relu sous 15 s) : `npm run ai:models -- --backend image=idem-ml --backend logo=idem-ml`, et `--backend logo=default` pour revenir à la variable d'environnement.
- **Repli** : si la passerelle est injoignable, renvoie 404/408/429/5xx ou ne sert pas le modèle, l'appel est rejoué chez OpenRouter avec la politique `data_collection: 'deny'`, puis la passerelle est mise de côté 30 s (`IDEM_ML_RETRY_AFTER_MS`). Avec `IDEM_AI_FALLBACK=off`, rien ne repart chez OpenRouter : la panne remonte.
- **Rien d'autre ne change** : liste blanche, prix, quotas et features restent identiques. Le journal de consommation inscrit `provider: idem_ml` et garde le coût équivalent OpenRouter, pour que plafonds et budgets restent en vigueur.

Côté IDEM, le code est dans `apps/api/api/config/ai-backend.config.ts` et `apps/api/api/services/model-transport.ts`, et pour iCode dans `apps/appgen/apps/we-dev-next/src/config/modelConfig.ts`. Le contrôle s'appelle `npm run check:ai-backend`.

## Variables de la passerelle

| Variable | Défaut | Rôle |
|---|---|---|
| `IDEM_ML_API_KEY` | (requise) | clé Bearer qu'IDEM présente |
| `IDEM_ML_INTERNAL_KEY` | (requise en compose) | clé entre la passerelle et ses serveurs (vLLM `--api-key`, image, vidéo) |
| `GATEWAY_PUBLIC_URL` | adresse de la requête | base des `polling_url` vidéo vue par IDEM (derrière un proxy) |
| `GATEWAY_DISABLED` | — | identifiants à ne pas servir (séparés par des virgules) |
| `GATEWAY_MODELS` | `models.yaml` | autre table de modèles |
| `LLM_TEXT_URL`, `IMAGE_FLUX2_URL`, `VIDEO_WAN_FAST_URL`, `VIDEO_WAN_QUALITY_URL` | noms des services compose | serveurs hors compose |
| `GATEWAY_TEXT_TIMEOUT_S` / `GATEWAY_IMAGE_TIMEOUT_S` | 600 / 180 | délais de lecture |
| `GATEWAY_INSECURE_LOCAL` | — | `1` : sans clé, sur sa machine seulement |

Texte (`llm-text`) : `LLM_TEXT_WEIGHTS`, `LLM_TENSOR_PARALLEL`, `LLM_MAX_MODEL_LEN`, `LLM_GPU_MEMORY`, `LLM_TOOL_PARSER`, `VLLM_IMAGE` (à figer sur une version). **À vérifier sur la fiche Hugging Face avant le premier lancement** : la taille réelle du modèle (donc le nombre de GPU), le parseur d'appels d'outils et la clé du gabarit qui coupe le raisonnement (`thinking_kwargs` dans `models.yaml`). Aucun de ces réglages n'a encore tourné sur un vrai GPU.

Image : `IMAGE_STEPS` (4, klein est distillé), `IMAGE_MEGAPIXELS` (1), `IMAGE_REFERENCE_HOSTS` (hôtes https autorisés pour les références, à remplir avec celui de MinIO), `IMAGE_CPU_OFFLOAD=1` en dessous de 24 Go. Vidéo : `WAN_MODE` (`ti2v`/`i2v`), `WAN_STEPS`, `WAN_GUIDANCE`, `WAN_MAX_FRAMES`, `WAN_KEEP_S` (1 h), `WAN_CPU_OFFLOAD`. `DIFFUSERS_VERSION` (argument de construction) : à vérifier sur les fiches FLUX.2 klein et Wan 2.2.

## Contrôle sans GPU

```bash
pip install -r services/gateway/requirements.txt
python services/gateway/check_gateway.py      # faux serveurs + vraie passerelle : 18 vérifications
```

## Exploitation

- **Journaux** : JSON d'une ligne sur stdout, sans contenu (ni prompt, ni image, ni réponse). vLLM est lancé avec `--disable-log-requests`. `alert="critical"` signale un modèle qui n'a pas chargé.
- **Vidéo sans état** : l'identifiant de tâche porte le serveur (`wan-fast~<id>`), donc un redémarrage de la passerelle ne perd rien. Un redémarrage d'un serveur vidéo perd ses tâches en cours : IDEM dépasse son délai et passe à la banque d'images.
- **Une génération à la fois par GPU** pour l'image et la vidéo, avec une file courte. Au-delà, le serveur répond 503 et IDEM se replie.
