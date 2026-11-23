"""Serveur d'images d'idem-ml — FLUX.2 [klein] 4B (Apache 2.0) par diffusers.

Appelé par la passerelle (`services/gateway`), jamais directement par les apps. Il reçoit le corps de l'API Images
d'OpenRouter, tel qu'IDEM l'envoie (`apps/api/api/services/media.service.ts`) :

  POST /v1/images  { model, prompt, n, aspect_ratio, output_format, input_references: [{ image_url: { url } }] }
  →                { data: [{ b64_json, media_type }], model, ms }

`input_references` (jusqu'à 4, https ou data:) : les images que le modèle reprend — le logo d'une marque imprimé sur
un support (mises en situation de la charte, qu'IDEM demandait à Gemini Image).

  · modèle chargé une fois au démarrage (dans un fil : /health répond 503 tant qu'il charge) ;
  · un GPU = une génération à la fois, une file courte (au-delà : 503 « occupé », IDEM repart chez OpenRouter) ;
  · clé d'accès obligatoire, journaux JSON sans contenu (ni prompt, ni image).
"""
from __future__ import annotations

import base64
import inspect
import io
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, List, Optional
from urllib.parse import urlparse

import httpx
import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from pydantic import BaseModel, Field

# ─── Réglages ────────────────────────────────────────────────────────────────

MODEL_ID = os.environ.get("IMAGE_MODEL_ID", "black-forest-labs/flux.2-klein-4b")  # nom côté IDEM
WEIGHTS = os.environ.get("IMAGE_WEIGHTS", "black-forest-labs/FLUX.2-klein-4B")  # dépôt Hugging Face ou dossier local
API_KEY = os.environ.get("IMAGE_API_KEY", "")
INSECURE_LOCAL = os.environ.get("IMAGE_INSECURE_LOCAL") == "1"
MAX_QUEUE = int(os.environ.get("IMAGE_MAX_QUEUE", "4"))
STEPS = int(os.environ.get("IMAGE_STEPS", "4"))  # klein est distillé : 4 étapes
GUIDANCE = float(os.environ.get("IMAGE_GUIDANCE", "1.0"))
MEGAPIXELS = float(os.environ.get("IMAGE_MEGAPIXELS", "1.0"))
MAX_REFERENCES = int(os.environ.get("IMAGE_MAX_REFERENCES", "4"))
MAX_REFERENCE_BYTES = 10 * 1024 * 1024
# Hôtes d'où une image de référence peut être téléchargée (vide = tout hôte https). Ex. « minio.idem.africa,cdn.idem.africa ».
REFERENCE_HOSTS = {h.strip() for h in os.environ.get("IMAGE_REFERENCE_HOSTS", "").split(",") if h.strip()}
CPU_OFFLOAD = os.environ.get("IMAGE_CPU_OFFLOAD") == "1"  # GPU de moins de 24 Go : plus lent, mais tient

RATIOS = {"21:9": 21 / 9, "16:9": 16 / 9, "3:2": 3 / 2, "4:3": 4 / 3, "5:4": 5 / 4, "1:1": 1.0, "4:5": 4 / 5, "3:4": 3 / 4, "2:3": 2 / 3, "9:16": 9 / 16}


def log(event: str, **fields: Any) -> None:
    print(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "service": "image", "event": event, **fields}), flush=True)


class State:
    ready = False
    error: Optional[str] = None
    waiting = 0
    pipe: Any = None
    accepts_image = False
    gpu_lock = threading.Lock()


state = State()


def load_model() -> None:
    started = time.time()
    try:
        from diffusers import DiffusionPipeline

        # `DiffusionPipeline` lit `model_index.json` et choisit la classe du dépôt (FLUX.2 klein) : aucun nom de
        # classe figé ici, qui casserait au prochain renommage de diffusers.
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        pipe = DiffusionPipeline.from_pretrained(WEIGHTS, torch_dtype=dtype)
        if torch.cuda.is_available():
            pipe.enable_model_cpu_offload() if CPU_OFFLOAD else pipe.to("cuda")
        state.pipe = pipe
        state.accepts_image = "image" in inspect.signature(pipe.__call__).parameters
        state.ready = True
        log("model_loaded", model=MODEL_ID, seconds=round(time.time() - started, 1), references=state.accepts_image, cuda=torch.cuda.is_available())
    except Exception as error:  # le serveur reste debout et répond 503 : IDEM repart chez OpenRouter
        state.error = str(error)[:300]
        log("model_load_failed", error=state.error, alert="critical")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not API_KEY and not INSECURE_LOCAL:
        raise SystemExit("IMAGE_API_KEY manquante (IMAGE_INSECURE_LOCAL=1 pour un essai sur sa machine seulement).")
    threading.Thread(target=load_model, daemon=True).start()
    yield


app = FastAPI(title="idem-ml image", lifespan=lifespan, docs_url=None, redoc_url=None)


def check_key(authorization: str = Header(default="")) -> None:
    if INSECURE_LOCAL and not API_KEY:
        return
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="clé invalide")


# ─── Requêtes ────────────────────────────────────────────────────────────────


class ImageUrl(BaseModel):
    url: str


class Reference(BaseModel):
    type: str = "image_url"
    image_url: ImageUrl


class ImageRequest(BaseModel):
    model: str = MODEL_ID
    prompt: str = Field(min_length=1, max_length=8000)
    n: int = Field(default=1, ge=1, le=4)
    aspect_ratio: str = "16:9"
    output_format: str = "png"
    seed: Optional[int] = None
    input_references: List[Reference] = []


def size_for(aspect_ratio: str) -> tuple[int, int]:
    """Le ratio demandé, à ~IMAGE_MEGAPIXELS, en multiples de 16 (contrainte du VAE)."""
    ratio = RATIOS.get(aspect_ratio, 16 / 9)
    area = MEGAPIXELS * 1024 * 1024
    width = (area * ratio) ** 0.5
    height = width / ratio
    return int(round(width / 16) * 16), int(round(height / 16) * 16)


def load_reference(url: str) -> Image.Image:
    if url.startswith("data:"):
        raw = base64.b64decode(url.split(",", 1)[1])
    else:
        parsed = urlparse(url)
        if parsed.scheme != "https" or (REFERENCE_HOSTS and parsed.hostname not in REFERENCE_HOSTS):
            raise HTTPException(status_code=400, detail="référence refusée : https sur un hôte autorisé, ou data:")
        response = httpx.get(url, timeout=20.0, follow_redirects=False)
        response.raise_for_status()
        raw = response.content
    if len(raw) > MAX_REFERENCE_BYTES:
        raise HTTPException(status_code=413, detail="référence trop lourde")
    return Image.open(io.BytesIO(raw)).convert("RGB")


def generate(request: ImageRequest) -> list[bytes]:
    width, height = size_for(request.aspect_ratio)
    kwargs: dict[str, Any] = {"prompt": request.prompt, "width": width, "height": height, "num_inference_steps": STEPS, "guidance_scale": GUIDANCE, "num_images_per_prompt": request.n}
    if request.seed is not None:
        kwargs["generator"] = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(request.seed)
    references = [load_reference(r.image_url.url) for r in request.input_references[:MAX_REFERENCES]]
    if references and state.accepts_image:
        kwargs["image"] = references
    with state.gpu_lock:
        images = state.pipe(**kwargs).images
    fmt = "JPEG" if request.output_format.lower() in ("jpg", "jpeg") else "PNG"
    out = []
    for image in images:
        buffer = io.BytesIO()
        image.save(buffer, format=fmt)
        out.append(buffer.getvalue())
    return out


@app.get("/health")
def health():
    if not state.ready:
        raise HTTPException(status_code=503, detail=state.error or "chargement du modèle")
    return {"ready": True, "model": MODEL_ID, "waiting": state.waiting, "references": state.accepts_image}


@app.post("/v1/images", dependencies=[Depends(check_key)])
async def images(request: ImageRequest):
    if not state.ready:
        raise HTTPException(status_code=503, detail="modèle pas prêt")
    if state.waiting >= MAX_QUEUE:
        raise HTTPException(status_code=503, detail="occupé")
    state.waiting += 1
    started = time.time()
    try:
        buffers = await run_in_threadpool(generate, request)
    finally:
        state.waiting -= 1
    media_type = "image/jpeg" if request.output_format.lower() in ("jpg", "jpeg") else "image/png"
    ms = int((time.time() - started) * 1000)
    log("image_generated", ms=ms, n=len(buffers), references=len(request.input_references), ratio=request.aspect_ratio)
    return {"model": MODEL_ID, "ms": ms, "data": [{"b64_json": base64.b64encode(b).decode(), "media_type": media_type} for b in buffers]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("IMAGE_PORT", 8091)), log_level="warning")
