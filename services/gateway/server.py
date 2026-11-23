"""Passerelle d'idem-ml : le protocole d'OpenRouter, servi par nos machines.

IDEM bascule ici en changeant un réglage (`IDEM_AI_BACKEND=idem-ml`, `IDEM_ML_URL`, `IDEM_ML_API_KEY`). La passerelle
parle exactement ce qu'IDEM envoie à OpenRouter, avec les MÊMES identifiants de modèles. Elle proxifie aussi OmniSVG
(logo vectoriel) : la même URL, la même clé pour toutes les sortes.

  POST /v1/chat/completions        texte, vision, outils, flux        → vLLM (API OpenAI)
  POST /v1/images                  API Images d'OpenRouter            → serveur FLUX.2 (services/image)
  POST /v1/videos                  API Vidéos d'OpenRouter (tâche)    → serveur Wan 2.2 (services/video)
  GET  /v1/videos/{id}             suivi de la tâche (polling_url)
  GET  /v1/videos/{id}/content     le MP4
  POST /v1/text-to-svg             logos vectoriels (texte→SVG)       → OmniSVG (services/omnisvg)
  POST /v1/image-to-svg            logos vectoriels (image→SVG)       → OmniSVG (services/omnisvg)
  GET  /v1/models, GET /health

Elle retire ce qui n'a de sens que chez OpenRouter (`provider`, `plugins`…), traduit `reasoning: {enabled}` pour
vLLM, et répond 404 `model_not_served` / 503 `upstream_unavailable` quand elle ne peut pas servir : IDEM repart
alors chez OpenRouter. Journaux JSON d'une ligne, SANS contenu (ni prompt, ni image, ni réponse).
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

# ── Journaux ───────────────────────────────────────────────────────────────────────────────────────────────────


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": round(record.created, 3), "level": record.levelname.lower(), "service": "idem-ml-gateway", "msg": record.getMessage()}
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, ensure_ascii=False)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
log = logging.getLogger("gateway")
log.addHandler(handler)
log.setLevel(os.environ.get("GATEWAY_LOG_LEVEL", "INFO").upper())
log.propagate = False


def info(msg: str, **fields: Any) -> None:
    log.info(msg, extra={"fields": fields})


def warn(msg: str, **fields: Any) -> None:
    log.warning(msg, extra={"fields": fields})


# ── Table des modèles ──────────────────────────────────────────────────────────────────────────────────────────

ENV_REF = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def expand(value: Any) -> Any:
    if isinstance(value, str):
        return ENV_REF.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    return value


@dataclass
class Entry:
    id: str
    kind: str
    upstream: str
    name: str = ""
    upstream_key: str = ""
    served_name: str = ""
    thinking_kwargs: list[str] = field(default_factory=list)
    without_image: str = ""


@dataclass
class Registry:
    entries: dict[str, Entry]
    aliases: dict[str, str]

    def resolve(self, model: str, kind: str) -> Entry | None:
        target = self.aliases.get(model, model)
        entry = self.entries.get(target)
        return entry if entry and entry.kind == kind else None

    def by_name(self, name: str) -> Entry | None:
        return next((e for e in self.entries.values() if e.kind == "video" and e.name == name), None)


def load_registry(path: Path) -> Registry:
    raw = expand(yaml.safe_load(path.read_text()) or {})
    entries: dict[str, Entry] = {}
    for kind in ("text", "image", "video"):
        for item in raw.get(kind) or []:
            if not item.get("upstream"):
                continue  # serveur non déclaré pour cette machine : le modèle n'est pas servi
            entry = Entry(
                id=item["id"],
                kind=kind,
                upstream=item["upstream"].rstrip("/"),
                name=item.get("name") or re.sub(r"[^a-z0-9]+", "-", item["id"].lower()).strip("-"),
                upstream_key=item.get("upstream_key") or "",
                served_name=item.get("served_name") or item["id"],
                thinking_kwargs=list(item.get("thinking_kwargs") or []),
                without_image=item.get("without_image") or "",
            )
            entries[entry.id] = entry
    aliases = {k: v for k, v in (raw.get("aliases") or {}).items() if v in entries}
    # Désactiver un modèle sans toucher au fichier : GATEWAY_DISABLED="id1,id2".
    for disabled in filter(None, (s.strip() for s in os.environ.get("GATEWAY_DISABLED", "").split(","))):
        entries.pop(disabled, None)
        aliases = {k: v for k, v in aliases.items() if v != disabled}
    return Registry(entries=entries, aliases=aliases)


REGISTRY = load_registry(Path(os.environ.get("GATEWAY_MODELS", Path(__file__).with_name("models.yaml"))))

# ── Sécurité ───────────────────────────────────────────────────────────────────────────────────────────────────

API_KEY = os.environ.get("IDEM_ML_API_KEY", "").strip()
INSECURE = os.environ.get("GATEWAY_INSECURE_LOCAL") == "1"
if not API_KEY and not INSECURE:
    sys.stderr.write("IDEM_ML_API_KEY requise (ou GATEWAY_INSECURE_LOCAL=1 sur sa propre machine)\n")
    sys.exit(1)


def authorized(request: Request) -> bool:
    if INSECURE and not API_KEY:
        return True
    header = request.headers.get("authorization", "")
    token = header[7:] if header.lower().startswith("bearer ") else ""
    return bool(token) and hmac.compare_digest(token, API_KEY)


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


# ── Requêtes ───────────────────────────────────────────────────────────────────────────────────────────────────

# Ce qui n'a de sens que chez OpenRouter : routage d'hébergeurs, plugins (recherche web), transformations.
OPENROUTER_ONLY = {"provider", "plugins", "transforms", "route", "models", "usage", "include_reasoning", "verbosity"}
TIMEOUTS = {
    "text": httpx.Timeout(connect=5.0, read=float(os.environ.get("GATEWAY_TEXT_TIMEOUT_S", 600)), write=60.0, pool=10.0),
    "image": httpx.Timeout(connect=5.0, read=float(os.environ.get("GATEWAY_IMAGE_TIMEOUT_S", 180)), write=60.0, pool=10.0),
    "video": httpx.Timeout(connect=5.0, read=60.0, write=60.0, pool=10.0),
}
client = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))
app = FastAPI(title="idem-ml gateway", docs_url=None, redoc_url=None)


def upstream_headers(entry: Entry) -> dict[str, str]:
    return {"Authorization": f"Bearer {entry.upstream_key}"} if entry.upstream_key else {}


def reasoning_enabled(body: dict[str, Any]) -> bool:
    """IDEM coupe le raisonnement par défaut ; `reasoning.enabled` (OpenRouter) ou `thinking.type` le rallume."""
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and "enabled" in reasoning:
        return bool(reasoning["enabled"])
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        return thinking.get("type") == "enabled"
    return False


def chat_body(entry: Entry, body: dict[str, Any]) -> dict[str, Any]:
    enabled = reasoning_enabled(body)
    clean = {k: v for k, v in body.items() if k not in OPENROUTER_ONLY and k not in ("reasoning", "reasoning_effort", "thinking")}
    clean["model"] = entry.served_name
    if entry.thinking_kwargs:
        kwargs = dict(clean.get("chat_template_kwargs") or {})
        for key in entry.thinking_kwargs:
            kwargs[key] = enabled
        clean["chat_template_kwargs"] = kwargs
    return clean


def upstream_failure(entry: Entry, exc: Exception) -> JSONResponse:
    warn("upstream_unavailable", model=entry.id, upstream=entry.upstream, error=type(exc).__name__)
    return error(503, "upstream_unavailable", f"{entry.id}: serveur injoignable")


def relay(response: httpx.Response, rewrite_model: str | None = None) -> Response:
    """Rend la réponse du serveur telle quelle (code compris : IDEM se replie sur 5xx), modèle remis à son nom IDEM."""
    content = response.content
    if rewrite_model and response.headers.get("content-type", "").startswith("application/json"):
        try:
            data = response.json()
            if isinstance(data, dict) and "model" in data:
                data["model"] = rewrite_model
                content = json.dumps(data).encode()
        except ValueError:
            pass
    return Response(content=content, status_code=response.status_code, media_type=response.headers.get("content-type", "application/json"))


def public_base(request: Request) -> str:
    return (os.environ.get("GATEWAY_PUBLIC_URL") or str(request.base_url)).rstrip("/")


@app.middleware("http")
async def guard(request: Request, call_next):
    started = time.time()
    if request.url.path != "/health" and not authorized(request):
        return error(401, "unauthorized", "clé invalide")
    response = await call_next(request)
    info("request", method=request.method, path=re.sub(r"/videos/[^/]+", "/videos/:id", request.url.path), status=response.status_code, ms=int((time.time() - started) * 1000))
    return response


# ── Santé et catalogue ─────────────────────────────────────────────────────────────────────────────────────────


async def probe(entry: Entry) -> bool:
    path = "/models" if entry.kind == "text" else "/health"
    try:
        response = await client.get(entry.upstream + path, headers=upstream_headers(entry), timeout=3.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


@app.get("/health")
async def health():
    states = {entry.id: await probe(entry) for entry in REGISTRY.entries.values()}
    return {"ready": True, "models": states, "aliases": REGISTRY.aliases}


@app.get("/v1/models")
async def models():
    now = int(time.time())
    data = [{"id": e.id, "object": "model", "created": now, "owned_by": "idem-ml", "kind": e.kind} for e in REGISTRY.entries.values()]
    data += [{"id": alias, "object": "model", "created": now, "owned_by": "idem-ml", "kind": REGISTRY.entries[target].kind, "served_by": target} for alias, target in REGISTRY.aliases.items()]
    return {"object": "list", "data": data}


# ── Texte ──────────────────────────────────────────────────────────────────────────────────────────────────────


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    entry = REGISTRY.resolve(str(body.get("model", "")), "text")
    if not entry:
        return error(404, "model_not_served", f"{body.get('model')} n'est pas servi par idem-ml")
    payload = chat_body(entry, body)
    url = f"{entry.upstream}/chat/completions"

    if not body.get("stream"):
        try:
            response = await client.post(url, json=payload, headers=upstream_headers(entry), timeout=TIMEOUTS["text"])
        except httpx.HTTPError as exc:
            return upstream_failure(entry, exc)
        return relay(response, rewrite_model=entry.id if entry.served_name != entry.id else None)

    try:
        upstream = await client.send(client.build_request("POST", url, json=payload, headers=upstream_headers(entry), timeout=TIMEOUTS["text"]), stream=True)
    except httpx.HTTPError as exc:
        return upstream_failure(entry, exc)
    if upstream.status_code >= 400:
        # Erreur AVANT le premier octet : rendue entière, pour que l'appelant puisse se replier.
        await upstream.aread()
        await upstream.aclose()
        return relay(upstream)

    async def chunks():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(chunks(), status_code=upstream.status_code, media_type=upstream.headers.get("content-type", "text/event-stream"))


# ── Image ──────────────────────────────────────────────────────────────────────────────────────────────────────


@app.post("/v1/images")
@app.post("/v1/images/generations")
async def images(request: Request):
    body = await request.json()
    entry = REGISTRY.resolve(str(body.get("model", "")), "image")
    if not entry:
        return error(404, "model_not_served", f"{body.get('model')} n'est pas servi par idem-ml")
    payload = {k: v for k, v in body.items() if k not in OPENROUTER_ONLY}
    payload["model"] = entry.id
    try:
        response = await client.post(f"{entry.upstream}/v1/images", json=payload, headers=upstream_headers(entry), timeout=TIMEOUTS["image"])
    except httpx.HTTPError as exc:
        return upstream_failure(entry, exc)
    return relay(response)


# ── Vidéo (tâche asynchrone) ───────────────────────────────────────────────────────────────────────────────────
#
# L'identifiant rendu à IDEM porte le serveur qui calcule (`wan-fast~<id>`) : la passerelle reste sans état, et un
# redémarrage de la passerelle ne perd pas les tâches en cours.


def video_entry(model: str, has_image: bool) -> Entry | None:
    entry = REGISTRY.resolve(model, "video")
    if entry and not has_image and entry.without_image:
        return REGISTRY.entries.get(entry.without_image) or entry
    return entry


def split_job(job: str) -> tuple[Entry | None, str]:
    name, _, upstream_id = job.partition("~")
    return REGISTRY.by_name(name), upstream_id


@app.post("/v1/videos")
async def submit_video(request: Request):
    body = await request.json()
    entry = video_entry(str(body.get("model", "")), bool(body.get("frame_images")))
    if not entry:
        return error(404, "model_not_served", f"{body.get('model')} n'est pas servi par idem-ml")
    payload = {k: v for k, v in body.items() if k not in OPENROUTER_ONLY}
    payload["model"] = entry.id
    try:
        response = await client.post(f"{entry.upstream}/v1/videos", json=payload, headers=upstream_headers(entry), timeout=TIMEOUTS["video"])
    except httpx.HTTPError as exc:
        return upstream_failure(entry, exc)
    if response.status_code >= 400:
        return relay(response)
    job = f"{entry.name}~{response.json()['id']}"
    info("video_submitted", model=entry.id, requested=body.get("model"))
    return {"id": job, "status": "pending", "model": entry.id, "polling_url": f"{public_base(request)}/v1/videos/{job}"}


@app.get("/v1/videos/{job}")
async def poll_video(job: str, request: Request):
    entry, upstream_id = split_job(job)
    if not entry or not upstream_id:
        return error(404, "job_not_found", "tâche inconnue")
    try:
        response = await client.get(f"{entry.upstream}/v1/videos/{upstream_id}", headers=upstream_headers(entry), timeout=TIMEOUTS["video"])
    except httpx.HTTPError as exc:
        return upstream_failure(entry, exc)
    if response.status_code >= 400:
        return relay(response)
    data = response.json()
    result = {"id": job, "status": data.get("status", "pending"), "error": data.get("error"), "model": entry.id}
    if result["status"] == "completed":
        result["unsigned_urls"] = [f"{public_base(request)}/v1/videos/{job}/content"]
    return result


@app.get("/v1/videos/{job}/content")
async def video_content(job: str):
    entry, upstream_id = split_job(job)
    if not entry or not upstream_id:
        return error(404, "job_not_found", "tâche inconnue")
    try:
        response = await client.get(f"{entry.upstream}/v1/videos/{upstream_id}/content", headers=upstream_headers(entry), timeout=httpx.Timeout(120.0, connect=5.0))
    except httpx.HTTPError as exc:
        return upstream_failure(entry, exc)
    return Response(content=response.content, status_code=response.status_code, media_type=response.headers.get("content-type", "video/mp4"))


# ── Logo vectoriel (OmniSVG) ───────────────────────────────────────────────────────────────────────────────────
#
# OmniSVG a sa propre API (`/v1/text-to-svg`, `/v1/image-to-svg`) : la passerelle la proxifie sous les mêmes
# chemins. Côté IDEM, la sorte « logo » utilise la même URL de passerelle et la même clé que les autres sortes
# (IDEM_ML_URL / IDEM_ML_API_KEY). En interne, la passerelle ajoute IDEM_ML_INTERNAL_KEY comme les autres services.
#
# OMNISVG_URL (env, dans le compose) : adresse du service OmniSVG (ex. http://omnisvg:8081).
# Absent ou vide : 404 `omnisvg_not_served`.

OMNISVG_URL = (os.environ.get("OMNISVG_URL") or "").rstrip("/")
OMNISVG_INTERNAL_KEY = os.environ.get("IDEM_ML_INTERNAL_KEY", "").strip()
OMNISVG_TIMEOUT = httpx.Timeout(connect=5.0, read=float(os.environ.get("GATEWAY_OMNISVG_TIMEOUT_S", 180)), write=60.0, pool=10.0)


def omnisvg_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {OMNISVG_INTERNAL_KEY}"} if OMNISVG_INTERNAL_KEY else {}


async def _proxy_omnisvg(path: str, request: Request) -> Response:
    if not OMNISVG_URL:
        return error(404, "omnisvg_not_served", "Le service OmniSVG n'est pas configuré sur cette passerelle")
    body = await request.body()
    target = f"{OMNISVG_URL}{path}"
    try:
        response = await client.post(target, content=body, headers={**{"content-type": request.headers.get("content-type", "application/json")}, **omnisvg_headers()}, timeout=OMNISVG_TIMEOUT)
    except httpx.HTTPError as exc:
        warn("omnisvg_unavailable", path=path, error=type(exc).__name__)
        return error(503, "upstream_unavailable", f"OmniSVG injoignable : {type(exc).__name__}")
    return Response(content=response.content, status_code=response.status_code, media_type=response.headers.get("content-type", "application/json"))


@app.post("/v1/text-to-svg")
async def text_to_svg(request: Request):
    return await _proxy_omnisvg("/v1/text-to-svg", request)


@app.post("/v1/image-to-svg")
async def image_to_svg(request: Request):
    return await _proxy_omnisvg("/v1/image-to-svg", request)


@app.on_event("startup")
async def announce() -> None:
    info("ready", models=sorted(REGISTRY.entries), aliases=REGISTRY.aliases, insecure=INSECURE and not API_KEY, omnisvg=bool(OMNISVG_URL))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("GATEWAY_HOST", "0.0.0.0"), port=int(os.environ.get("GATEWAY_PORT", 8080)), log_level="warning")
