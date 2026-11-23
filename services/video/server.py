"""Serveur vidéo d'idem-ml — Wan 2.2 (Apache 2.0) par diffusers, en tâches asynchrones.

Appelé par la passerelle (`services/gateway`). Il reçoit le corps de l'API Vidéos d'OpenRouter tel qu'IDEM l'envoie
(`apps/api/api/services/media.service.ts`, clips des vidéos qu'IDEM demandait à Veo 3.1) :

  POST /v1/videos              { model, prompt, resolution, aspect_ratio, duration, frame_images: [{ image_url, frame_type }] }
                               → { id, status: "pending" }
  GET  /v1/videos/{id}         → { status: pending | in_progress | completed | failed, error }
  GET  /v1/videos/{id}/content → le MP4

Deux modes, un par conteneur (cf. docker-compose.yml) :
  WAN_MODE=ti2v   Wan2.2-TI2V-5B : texte → vidéo ET image → vidéo, 1280×704, 24 i/s, 1 GPU 24–48 Go (clips rapides) ;
  WAN_MODE=i2v    Wan2.2-I2V-A14B : image → vidéo, 1280×720, 16 i/s, 1 GPU 80 Go (clips en qualité).

  · un GPU = une tâche à la fois ; file courte (au-delà : 503, IDEM repart chez OpenRouter ou la banque d'images) ;
  · les MP4 sont gardés WAN_KEEP_S (1 h) puis effacés ;
  · clé d'accès obligatoire, journaux JSON sans contenu (ni prompt, ni image).
"""
from __future__ import annotations

import base64
import io
import json
import os
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, List, Optional

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

# ─── Réglages ────────────────────────────────────────────────────────────────

MODE = os.environ.get("WAN_MODE", "ti2v").lower()
DEFAULTS = {
    "ti2v": {"weights": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "id": "wan-ai/wan2.2-ti2v-5b", "fps": 24, "frames": 121, "long": 1280, "short": 704, "steps": 50, "guidance": 5.0},
    "i2v": {"weights": "Wan-AI/Wan2.2-I2V-A14B-Diffusers", "id": "wan-ai/wan2.2-i2v-a14b", "fps": 16, "frames": 81, "long": 1280, "short": 720, "steps": 40, "guidance": 3.5},
}[MODE]

MODEL_ID = os.environ.get("WAN_MODEL_ID", DEFAULTS["id"])
WEIGHTS = os.environ.get("WAN_WEIGHTS", DEFAULTS["weights"])
FPS = int(os.environ.get("WAN_FPS", DEFAULTS["fps"]))
MAX_FRAMES = int(os.environ.get("WAN_MAX_FRAMES", DEFAULTS["frames"]))
LONG_SIDE = int(os.environ.get("WAN_LONG_SIDE", DEFAULTS["long"]))
SHORT_SIDE = int(os.environ.get("WAN_SHORT_SIDE", DEFAULTS["short"]))
STEPS = int(os.environ.get("WAN_STEPS", DEFAULTS["steps"]))
GUIDANCE = float(os.environ.get("WAN_GUIDANCE", DEFAULTS["guidance"]))
API_KEY = os.environ.get("VIDEO_API_KEY", "")
INSECURE_LOCAL = os.environ.get("VIDEO_INSECURE_LOCAL") == "1"
MAX_QUEUE = int(os.environ.get("WAN_MAX_QUEUE", "4"))
KEEP_S = int(os.environ.get("WAN_KEEP_S", "3600"))
OUT_DIR = Path(os.environ.get("WAN_OUT_DIR", "/data/videos"))
CPU_OFFLOAD = os.environ.get("WAN_CPU_OFFLOAD") == "1"
NEGATIVE = os.environ.get("WAN_NEGATIVE_PROMPT", "blurry, low quality, distorted, watermark, text artifacts, static, worst quality")


def log(event: str, **fields: Any) -> None:
    print(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "service": "video", "mode": MODE, "event": event, **fields}), flush=True)


class State:
    ready = False
    error: Optional[str] = None
    t2v: Any = None
    i2v: Any = None
    jobs: dict[str, dict[str, Any]] = {}
    work: "queue.Queue[tuple[str, VideoRequest]]" = queue.Queue()
    lock = threading.Lock()


state = State()


def load_model() -> None:
    started = time.time()
    try:
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        # Le VAE de Wan reste en float32 (recommandation de l'éditeur : moins d'artefacts de couleur).
        vae = AutoencoderKLWan.from_pretrained(WEIGHTS, subfolder="vae", torch_dtype=torch.float32)
        if MODE == "ti2v":
            state.t2v = WanPipeline.from_pretrained(WEIGHTS, vae=vae, torch_dtype=dtype)
            try:
                state.i2v = WanImageToVideoPipeline.from_pipe(state.t2v)
            except Exception as error:  # image → vidéo indisponible : l'image de départ sera ignorée
                log("i2v_unavailable", error=str(error)[:200])
        else:
            state.i2v = WanImageToVideoPipeline.from_pretrained(WEIGHTS, vae=vae, torch_dtype=dtype)
        for pipe in filter(None, {id(p): p for p in (state.t2v, state.i2v)}.values()):
            if torch.cuda.is_available():
                pipe.enable_model_cpu_offload() if CPU_OFFLOAD else pipe.to("cuda")
        state.ready = True
        log("model_loaded", model=MODEL_ID, seconds=round(time.time() - started, 1), t2v=state.t2v is not None, i2v=state.i2v is not None)
    except Exception as error:
        state.error = str(error)[:300]
        log("model_load_failed", error=state.error, alert="critical")


def worker() -> None:
    while True:
        job_id, request = state.work.get()
        job = state.jobs.get(job_id)
        if not job:
            continue
        job["status"] = "in_progress"
        started = time.time()
        try:
            path = render(job_id, request)
            job.update(status="completed", path=str(path))
            log("video_generated", ms=int((time.time() - started) * 1000), frames=job.get("frames"), size=job.get("size"), image=bool(request.frame_images))
        except Exception as error:
            job.update(status="failed", error=str(error)[:300])
            log("video_failed", error=str(error)[:200])
        cleanup()


def cleanup() -> None:
    limit = time.time() - KEEP_S
    for job_id, job in list(state.jobs.items()):
        if job["created"] < limit:
            if job.get("path"):
                Path(job["path"]).unlink(missing_ok=True)
            state.jobs.pop(job_id, None)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not API_KEY and not INSECURE_LOCAL:
        raise SystemExit("VIDEO_API_KEY manquante (VIDEO_INSECURE_LOCAL=1 pour un essai sur sa machine seulement).")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=load_model, daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    yield


app = FastAPI(title="idem-ml video", lifespan=lifespan, docs_url=None, redoc_url=None)


def check_key(authorization: str = Header(default="")) -> None:
    if INSECURE_LOCAL and not API_KEY:
        return
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="clé invalide")


# ─── Requêtes ────────────────────────────────────────────────────────────────


class ImageUrl(BaseModel):
    url: str


class FrameImage(BaseModel):
    type: str = "image_url"
    image_url: ImageUrl
    frame_type: str = "first_frame"


class VideoRequest(BaseModel):
    model: str = MODEL_ID
    prompt: str = Field(min_length=1, max_length=4000)
    resolution: str = "720p"
    aspect_ratio: str = "16:9"
    duration: float = Field(default=5, gt=0, le=30)
    seed: Optional[int] = None
    frame_images: List[FrameImage] = []


def size_for(aspect_ratio: str) -> tuple[int, int]:
    """Paysage, portrait ou carré, aux côtés natifs du modèle (multiples de 16)."""
    try:
        w, h = (float(x) for x in aspect_ratio.split(":"))
    except ValueError:
        w, h = 16.0, 9.0
    if abs(w - h) < 0.01:
        return SHORT_SIDE, SHORT_SIDE
    return (LONG_SIDE, SHORT_SIDE) if w > h else (SHORT_SIDE, LONG_SIDE)


def frames_for(duration: float) -> int:
    """Une durée en images, de la forme 4k + 1 (contrainte de Wan), plafonnée : la scène recadre le clip."""
    wanted = int(round(duration * FPS / 4)) * 4 + 1
    return max(17, min(MAX_FRAMES, wanted))


def first_frame(request: VideoRequest, width: int, height: int) -> Optional[Image.Image]:
    for frame in request.frame_images:
        url = frame.image_url.url
        if frame.frame_type == "first_frame" and url.startswith("data:"):
            image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
            return image.resize((width, height), Image.LANCZOS)
    return None


def render(job_id: str, request: VideoRequest) -> Path:
    from diffusers.utils import export_to_video

    width, height = size_for(request.aspect_ratio)
    frames = frames_for(request.duration)
    state.jobs[job_id].update(frames=frames, size=f"{width}x{height}")
    image = first_frame(request, width, height)
    kwargs: dict[str, Any] = {"prompt": request.prompt, "negative_prompt": NEGATIVE, "width": width, "height": height, "num_frames": frames, "num_inference_steps": STEPS, "guidance_scale": GUIDANCE}
    if request.seed is not None:
        kwargs["generator"] = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(request.seed)
    if image is not None and state.i2v is not None:
        pipe, kwargs["image"] = state.i2v, image
    elif state.t2v is not None:
        pipe = state.t2v
    else:
        raise RuntimeError("image de départ requise (Wan2.2-I2V)")
    with state.lock:
        output = pipe(**kwargs).frames[0]
    path = OUT_DIR / f"{job_id}.mp4"
    export_to_video(output, str(path), fps=FPS)
    return path


@app.get("/health")
def health():
    if not state.ready:
        raise HTTPException(status_code=503, detail=state.error or "chargement du modèle")
    return {"ready": True, "model": MODEL_ID, "mode": MODE, "queued": state.work.qsize()}


@app.post("/v1/videos", dependencies=[Depends(check_key)])
def submit(request: VideoRequest):
    if not state.ready:
        raise HTTPException(status_code=503, detail="modèle pas prêt")
    if state.work.qsize() >= MAX_QUEUE:
        raise HTTPException(status_code=503, detail="occupé")
    if state.t2v is None and not request.frame_images:
        raise HTTPException(status_code=400, detail="image de départ requise (Wan2.2-I2V)")
    job_id = uuid.uuid4().hex
    state.jobs[job_id] = {"status": "pending", "created": time.time()}
    state.work.put((job_id, request))
    return {"id": job_id, "status": "pending", "model": MODEL_ID}


@app.get("/v1/videos/{job_id}", dependencies=[Depends(check_key)])
def poll(job_id: str):
    job = state.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="tâche inconnue")
    return {"id": job_id, "status": job["status"], "error": job.get("error")}


@app.get("/v1/videos/{job_id}/content", dependencies=[Depends(check_key)])
def content(job_id: str):
    job = state.jobs.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="vidéo indisponible")
    return FileResponse(job["path"], media_type="video/mp4")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("VIDEO_PORT", 8092)), log_level="warning")
