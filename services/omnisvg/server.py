"""
OmniSVG — serveur d'inférence d'IDEM (texte → SVG, image → SVG).

Le modèle OmniSVG ne s'écrit pas en SVG : il produit des jetons maison (commandes, coordonnées,
couleurs) que seul son tokenizer (deepsvg) sait relire. Il ne se sert donc pas avec vLLM ou un
serveur « compatible OpenAI ». Ce serveur importe le code d'inférence officiel tel quel
(`inference.py`, figé sur un commit dans le Dockerfile) et n'ajoute que ce qui manque pour la
production :

  · un modèle chargé une fois, au démarrage ;
  · un GPU = une génération à la fois, une file courte (au-delà : 503, l'appelant passe sans OmniSVG) ;
  · plusieurs demandes de texte dans UNE seule passe GPU (les directions d'un même logo) ;
  · une échéance par requête : une demande qui a trop attendu n'est pas calculée pour rien ;
  · une clé d'accès obligatoire et des journaux JSON SANS contenu (ni demande, ni image, ni SVG).

Licence : seul OmniSVG1.1_8B (base Qwen2.5-VL-7B-Instruct, Apache 2.0) est autorisé. La 4B repose
sur Qwen2.5-VL-3B-Instruct, sous licence « Qwen Research » (usage commercial interdit) : elle ne
démarre que pour un essai local, avec OMNISVG_ALLOW_RESEARCH_LICENSE=1.

Les apps d'IDEM appellent ce serveur ; elles ne chargent jamais le modèle elles-mêmes.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

# Le code officiel lit `./config.yaml` dès l'import : on se place dans son dossier avant de l'importer.
SERVER_DIR = os.path.dirname(os.path.abspath(__file__))  # avant le chdir
REPO = os.environ.get("OMNISVG_REPO", "/opt/omnisvg")
os.chdir(REPO)
sys.path.insert(0, REPO)

import torch  # noqa: E402

# Machine sans GPU NVIDIA (essai local) : le code officiel interroge CUDA dès l'import
# (`torch.cuda.is_bf16_supported()` lève sans CUDA). On répond « non » avant de l'importer,
# puis le modèle tourne en float32 sur le processeur (le bf16 émulé est plus lent sur AVX2).
CPU_ONLY = not torch.cuda.is_available()
if CPU_ONLY:
    torch.cuda.is_bf16_supported = lambda *args, **kwargs: False  # type: ignore[assignment]
    torch.set_num_threads(int(os.environ.get("OMNISVG_THREADS", str(os.cpu_count() or 4))))
from fastapi import Depends, FastAPI, Header, HTTPException  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from PIL import Image  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

# Sans libcairo (Mac sans Homebrew), CairoSVG ne se charge pas : un remplaçant fondé sur resvg prend sa place.
try:
    import cairosvg  # noqa: F401,E402
except (ImportError, OSError):
    for name in [m for m in sys.modules if m.startswith(("cairosvg", "cairocffi"))]:
        sys.modules.pop(name, None)
    sys.path.insert(0, os.path.join(SERVER_DIR, "compat"))

import inference as omni  # noqa: E402  (code officiel d'OmniSVG)

if CPU_ONLY:
    omni.DTYPE = torch.float32

# ─── Réglages ────────────────────────────────────────────────────────────────

MODEL_SIZE = os.environ.get("OMNISVG_MODEL_SIZE", "8B")
WEIGHT_PATH = os.environ.get("OMNISVG_WEIGHT_PATH") or None  # dossier local des poids OmniSVG (sinon Hugging Face)
BASE_PATH = os.environ.get("OMNISVG_BASE_PATH") or None  # dossier local de Qwen2.5-VL (sinon Hugging Face)
# Même clé interne que les autres services idem-ml (passée par la passerelle). `OMNISVG_API_KEY` reste
# acceptée comme alias pour la migration, mais `IDEM_ML_INTERNAL_KEY` est la valeur canonique.
API_KEY = os.environ.get("IDEM_ML_INTERNAL_KEY") or os.environ.get("OMNISVG_API_KEY", "")
INSECURE_LOCAL = os.environ.get("OMNISVG_INSECURE_LOCAL") == "1"
MAX_QUEUE = int(os.environ.get("OMNISVG_MAX_QUEUE", "4"))
MAX_SEQUENCES = int(os.environ.get("OMNISVG_MAX_SEQUENCES", "32"))  # séquences d'une passe GPU (demandes × candidats)
MAX_IMAGE_BYTES = 8 * 1024 * 1024

ALLOWED_SIZES = {"8B"} | ({"4B"} if os.environ.get("OMNISVG_ALLOW_RESEARCH_LICENSE") == "1" else set())
MODEL_NAMES = {"8B": "OmniSVG1.1_8B", "4B": "OmniSVG1.1_4B"}

# Le gabarit de consigne du code officiel (`prepare_inputs`), recopié à l'identique pour la passe groupée.
TEXT_INSTRUCTION = """Generate an SVG illustration for: {prompt}

Requirements:
- Create complete SVG path commands
- Include proper coordinates and colors
- Maintain visual clarity and composition"""


def log(event: str, **fields) -> None:
    """Journal JSON d'une ligne, sans aucun contenu d'utilisateur."""
    print(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "service": "omnisvg", "event": event, **fields}), flush=True)


# ─── État du modèle ──────────────────────────────────────────────────────────

class State:
    ready = False
    error: Optional[str] = None
    waiting = 0
    gpu_lock = threading.Lock()


state = State()


def load_model() -> None:
    started = time.time()
    try:
        omni.load_models(MODEL_SIZE, weight_path=WEIGHT_PATH, model_path=BASE_PATH)
        if CPU_ONLY:
            omni.sketch_decoder.to(torch.float32)
        state.ready = True
        log("model_loaded", model=MODEL_NAMES.get(MODEL_SIZE, MODEL_SIZE), seconds=round(time.time() - started, 1), devices=omni.get_model_devices_info())
    except Exception as error:  # le serveur reste debout et répond 503 : l'API IDEM se passe d'OmniSVG
        state.error = str(error)[:300]
        log("model_load_failed", error=state.error, alert="critical")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if MODEL_SIZE not in ALLOWED_SIZES:
        raise SystemExit(f"OMNISVG_MODEL_SIZE={MODEL_SIZE} refusé : seule la 8B (Apache 2.0) sert en production. La 4B (licence Qwen Research) exige OMNISVG_ALLOW_RESEARCH_LICENSE=1.")
    if not API_KEY and not INSECURE_LOCAL:
        raise SystemExit("OMNISVG_API_KEY manquante (OMNISVG_INSECURE_LOCAL=1 pour un essai sur sa machine seulement).")
    threading.Thread(target=load_model, daemon=True).start()
    yield


app = FastAPI(title="IDEM OmniSVG", version="1.0.0", lifespan=lifespan)


def authorize(authorization: str = Header(default="")) -> None:
    if INSECURE_LOCAL and not API_KEY:
        return
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="clé invalide")


# ─── Contrats ────────────────────────────────────────────────────────────────

class Sampling(BaseModel):
    temperature: Optional[float] = Field(default=None, ge=0.05, le=1.5)
    top_p: Optional[float] = Field(default=None, gt=0, le=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=200)
    repetition_penalty: Optional[float] = Field(default=None, ge=1, le=2)


class TextPrompt(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=3, max_length=600)


class TextRequest(Sampling):
    prompts: List[TextPrompt] = Field(min_length=1, max_length=8)
    candidates: int = Field(default=4, ge=1, le=8)
    subtype: Literal["icon", "illustration"] = "icon"
    max_tokens: int = Field(default=1024, ge=256, le=2048)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)
    deadline_ms: int = Field(default=90_000, ge=1_000, le=600_000)


class ImageRequest(Sampling):
    image_base64: str = Field(min_length=16)
    candidates: int = Field(default=4, ge=1, le=8)
    replace_background: bool = True
    max_tokens: int = Field(default=1536, ge=256, le=2048)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)
    deadline_ms: int = Field(default=90_000, ge=1_000, le=600_000)


# ─── Génération ──────────────────────────────────────────────────────────────

def sampling_of(req: Sampling, task: str) -> dict:
    defaults = omni.TASK_CONFIGS[task]
    return {
        "temperature": req.temperature if req.temperature is not None else defaults["default_temperature"],
        "top_p": req.top_p if req.top_p is not None else defaults["default_top_p"],
        "top_k": req.top_k if req.top_k is not None else defaults["default_top_k"],
        "repetition_penalty": req.repetition_penalty if req.repetition_penalty is not None else defaults["default_repetition_penalty"],
    }


def decode_row(row: torch.Tensor, subtype: str) -> Optional[dict]:
    """Une séquence générée → SVG validé (mêmes étapes que `generate_candidates` du code officiel)."""
    try:
        ids = row.unsqueeze(0).cpu()
        wrapper = torch.cat([torch.full((1, 1), omni.BOS_TOKEN_ID), ids, torch.full((1, 1), omni.EOS_TOKEN_ID)], dim=1)
        xy = omni.svg_tokenizer.process_generated_tokens(wrapper)
        if len(xy) == 0:
            return None
        svg_tensors, colors = omni.svg_tokenizer.raster_svg(xy)
        if not svg_tensors or not svg_tensors[0]:
            return None
        paths = len(svg_tensors[0])
        while len(colors) < paths:
            colors.append(omni.BLACK_COLOR_TOKEN)
        svg = omni.svg_tokenizer.apply_colors_to_svg(svg_tensors[0], colors).to_str()
        valid, _reason = omni.is_valid_candidate(svg, omni.render_svg_to_image(svg, size=256), subtype)
        return {"svg": svg, "paths": paths} if valid else None
    except Exception:
        return None


def text_batch(req: TextRequest) -> List[List[dict]]:
    """Toutes les demandes dans une seule passe GPU : chaque demande est répétée `n` fois par `generate`."""
    n = req.candidates + max(1, req.candidates // 2)  # quelques séquences de plus : certaines ne se décodent pas
    texts = []
    for p in req.prompts:
        messages = [
            {"role": "system", "content": omni.SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "text", "text": TEXT_INSTRUCTION.format(prompt=p.text.strip())}]},
        ]
        texts.append(omni.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    inputs = omni.processor(text=texts, padding=True, truncation=True, return_tensors="pt")
    device = omni.get_model_input_device()
    sampling = sampling_of(req, f"text-to-svg-{req.subtype}")
    with torch.no_grad():
        out = omni.sketch_decoder.transformer.generate(
            input_ids=inputs["input_ids"].to(device),
            attention_mask=inputs["attention_mask"].to(device),
            max_new_tokens=req.max_tokens,
            num_return_sequences=n,
            use_cache=True,
            do_sample=True,
            early_stopping=True,
            no_repeat_ngram_size=0,
            eos_token_id=omni.EOS_TOKEN_ID,
            pad_token_id=omni.PAD_TOKEN_ID,
            bos_token_id=omni.BOS_TOKEN_ID,
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            top_k=int(sampling["top_k"]),
            repetition_penalty=sampling["repetition_penalty"],
        )
    generated = out[:, inputs["input_ids"].shape[1]:]
    results: List[List[dict]] = []
    for i in range(len(req.prompts)):
        found: List[dict] = []
        for row in generated[i * n:(i + 1) * n]:
            candidate = decode_row(row, req.subtype)
            if candidate:
                found.append(candidate)
            if len(found) >= req.candidates:
                break
        results.append(found)
    return results


def text_one_by_one(req: TextRequest) -> List[List[dict]]:
    """Repli (mémoire GPU insuffisante pour la passe groupée) : le chemin officiel, demande par demande."""
    sampling = sampling_of(req, f"text-to-svg-{req.subtype}")
    results = []
    for p in req.prompts:
        inputs = omni.prepare_inputs("text-to-svg", p.text.strip())
        found = omni.generate_candidates(inputs, "text-to-svg", req.subtype, sampling["temperature"], sampling["top_p"], sampling["top_k"], sampling["repetition_penalty"], req.max_tokens, req.candidates)
        results.append([{"svg": c["svg"], "paths": c["path_count"]} for c in found])
    return results


def run_text(req: TextRequest) -> List[List[dict]]:
    if req.seed is not None:
        torch.manual_seed(req.seed)
    if len(req.prompts) * (req.candidates + max(1, req.candidates // 2)) <= MAX_SEQUENCES:
        try:
            return text_batch(req)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log("batch_oom_fallback", prompts=len(req.prompts), candidates=req.candidates)
    return text_one_by_one(req)


def run_image(req: ImageRequest) -> List[dict]:
    raw = base64.b64decode(req.image_base64, validate=True)
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("image trop lourde")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception:
        raise ValueError("image illisible")
    if req.seed is not None:
        torch.manual_seed(req.seed)
    processed, _ = omni.preprocess_image_for_svg(image, replace_background=req.replace_background)
    inputs = omni.prepare_inputs("image-to-svg", processed)
    sampling = sampling_of(req, "image-to-svg")
    found = omni.generate_candidates(inputs, "image-to-svg", "icon", sampling["temperature"], sampling["top_p"], sampling["top_k"], sampling["repetition_penalty"], req.max_tokens, req.candidates)
    return [{"svg": c["svg"], "paths": c["path_count"]} for c in found]


async def on_gpu(fn, req, deadline_ms: int, task: str):
    """Une génération à la fois ; une file courte ; une demande périmée n'est pas calculée."""
    if not state.ready:
        raise HTTPException(status_code=503, detail="modèle en chargement" if not state.error else "modèle indisponible")
    if state.waiting >= MAX_QUEUE:
        log("busy", task=task, waiting=state.waiting)
        raise HTTPException(status_code=503, detail="occupé")
    received = time.time()
    state.waiting += 1
    try:
        def guarded():
            with state.gpu_lock:
                if (time.time() - received) * 1000 > deadline_ms:
                    return None
                return fn(req)
        result = await run_in_threadpool(guarded)
    finally:
        state.waiting -= 1
    ms = int((time.time() - received) * 1000)
    if result is None:
        log("expired", task=task, ms=ms)
        raise HTTPException(status_code=503, detail="échéance dépassée dans la file")
    return result, ms


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    body = {"ready": state.ready, "model": MODEL_NAMES.get(MODEL_SIZE, MODEL_SIZE), "waiting": state.waiting, "cuda": torch.cuda.is_available(), "licence": "apache-2.0" if MODEL_SIZE == "8B" else "qwen-research (essai local seulement)"}
    if state.error:
        body["error"] = state.error
    if not state.ready:
        raise HTTPException(status_code=503, detail=body)
    return body


@app.post("/v1/text-to-svg", dependencies=[Depends(authorize)])
async def text_to_svg(req: TextRequest):
    results, ms = await on_gpu(run_text, req, req.deadline_ms, "text")
    log("text_to_svg", prompts=len(req.prompts), candidates=req.candidates, returned=sum(len(r) for r in results), ms=ms)
    return {"model": MODEL_NAMES[MODEL_SIZE], "ms": ms, "results": [{"id": p.id, "candidates": r} for p, r in zip(req.prompts, results)]}


@app.post("/v1/image-to-svg", dependencies=[Depends(authorize)])
async def image_to_svg(req: ImageRequest):
    try:
        base64.b64decode(req.image_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="image_base64 illisible")
    try:
        candidates, ms = await on_gpu(run_image, req, req.deadline_ms, "image")
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    log("image_to_svg", candidates=req.candidates, returned=len(candidates), ms=ms)
    return {"model": MODEL_NAMES[MODEL_SIZE], "ms": ms, "candidates": candidates}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("OMNISVG_HOST", "0.0.0.0"), port=int(os.environ.get("OMNISVG_PORT", "8090")), log_level="warning")
