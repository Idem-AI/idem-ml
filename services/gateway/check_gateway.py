"""Contrôle de la passerelle SANS GPU : de faux serveurs de modèles, la vraie passerelle, les appels d'IDEM.

    pip install -r services/gateway/requirements.txt
    python services/gateway/check_gateway.py

Vérifie : la clé, le texte (simple et en flux, raisonnement traduit, champs d'OpenRouter retirés), les alias des
modèles fermés, l'image, la vidéo (soumission, suivi, contenu, I2V sans image → modèle rapide), et les réponses de
repli d'IDEM (404 modèle non servi, 503 serveur injoignable).
"""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(app: FastAPI, port: int) -> None:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
            return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"port {port} jamais ouvert")


# ── Faux serveurs ────────────────────────────────────────────────────────────

seen: dict[str, dict] = {}
stub = FastAPI()


def internal_ok(request: Request) -> bool:
    return request.headers.get("authorization") == "Bearer internal"


@stub.get("/v1/models")
def stub_models():
    return {"data": []}


@stub.get("/health")
def stub_health():
    return {"ready": True}


@stub.post("/v1/chat/completions")
async def stub_chat(request: Request):
    if not internal_ok(request):
        return JSONResponse({"error": "internal key"}, status_code=401)
    body = await request.json()
    seen["chat"] = body
    if body.get("stream"):
        def events():
            for word in ("Bon", "jour"):
                yield f"data: {json.dumps({'choices': [{'delta': {'content': word}}], 'model': body['model']})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    return {"id": "c1", "model": body["model"], "choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


@stub.post("/v1/images")
async def stub_images(request: Request):
    body = await request.json()
    seen["image"] = body
    return {"model": body["model"], "data": [{"b64_json": "aW1n", "media_type": "image/png"}]}


@stub.post("/v1/videos")
async def stub_video(request: Request):
    body = await request.json()
    seen.setdefault("videos", []).append(body)
    return {"id": "job42", "status": "pending"}


@stub.get("/v1/videos/{job}")
def stub_poll(job: str):
    return {"id": job, "status": "completed"}


@stub.get("/v1/videos/{job}/content")
def stub_content(job: str):
    return Response(content=b"MP4DATA", media_type="video/mp4")


def main() -> int:
    stub_port, gw_port, dead_port = free_port(), free_port(), free_port()
    serve(stub, stub_port)
    base = f"http://127.0.0.1:{stub_port}"
    models = Path(tempfile.mkdtemp()) / "models.yaml"
    models.write_text(
        Path(__file__).with_name("models.yaml").read_text()
    )
    os.environ.update(
        GATEWAY_MODELS=str(models),
        IDEM_ML_API_KEY="public",
        IDEM_ML_INTERNAL_KEY="internal",
        LLM_TEXT_URL=f"{base}/v1",
        IMAGE_FLUX2_URL=base,
        VIDEO_WAN_FAST_URL=base,
        VIDEO_WAN_QUALITY_URL=f"http://127.0.0.1:{dead_port}",
    )
    sys.path.insert(0, str(Path(__file__).parent))
    import server  # noqa: E402  (lit l'environnement à l'import)

    serve(server.app, gw_port)
    gw = f"http://127.0.0.1:{gw_port}"
    auth = {"Authorization": "Bearer public"}
    failures: list[str] = []

    def ok(label: str, condition: bool) -> None:
        print(("  ✓ " if condition else "  ✗ ") + label)
        if not condition:
            failures.append(label)

    with httpx.Client(timeout=10) as c:
        ok("sans clé : 401", c.post(f"{gw}/v1/chat/completions", json={}).status_code == 401)
        ok("/health sans clé", c.get(f"{gw}/health").status_code == 200)

        # Texte, tel qu'IDEM l'envoie à OpenRouter.
        r = c.post(f"{gw}/v1/chat/completions", headers=auth, json={
            "model": "deepseek/deepseek-v4.1-flash-1017", "messages": [{"role": "user", "content": "x"}],
            "reasoning": {"enabled": False}, "provider": {"data_collection": "deny", "sort": "price"},
            "plugins": [{"id": "web"}], "response_format": {"type": "json_object"}, "max_tokens": 10,
        })
        body = seen.get("chat", {})
        ok("texte : 200 et modèle conservé", r.status_code == 200 and r.json()["model"] == "deepseek/deepseek-v4.1-flash-1017")
        ok("texte : provider/plugins/reasoning retirés", not {"provider", "plugins", "reasoning"} & set(body))
        ok("texte : raisonnement coupé → chat_template_kwargs", body.get("chat_template_kwargs") == {"thinking": False, "enable_thinking": False})
        ok("texte : response_format et max_tokens gardés", body.get("response_format") == {"type": "json_object"} and body.get("max_tokens") == 10)

        c.post(f"{gw}/v1/chat/completions", headers=auth, json={"model": "deepseek/deepseek-v4.1-flash-1017", "messages": [], "thinking": {"type": "enabled"}})
        ok("texte : thinking enabled → true", seen["chat"].get("chat_template_kwargs", {}).get("thinking") is True)

        with c.stream("POST", f"{gw}/v1/chat/completions", headers=auth, json={"model": "deepseek/deepseek-v4.1-flash-1017", "messages": [], "stream": True}) as s:
            text = "".join(s.iter_text())
        ok("texte en flux relayé", s.status_code == 200 and "Bon" in text and "[DONE]" in text)

        r = c.post(f"{gw}/v1/chat/completions", headers=auth, json={"model": "qwen/qwen3.5-27b", "messages": []})
        ok("modèle non servi : 404 model_not_served (IDEM se replie)", r.status_code == 404 and r.json()["error"]["code"] == "model_not_served")

        # Image, et l'alias Gemini Image → FLUX.2 klein.
        r = c.post(f"{gw}/v1/images", headers=auth, json={"model": "google/gemini-3.1-flash-image", "prompt": "p", "aspect_ratio": "1:1", "provider": {}, "input_references": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]})
        ok("image : alias Gemini → flux.2-klein-4b", r.status_code == 200 and seen["image"]["model"] == "black-forest-labs/flux.2-klein-4b" and "provider" not in seen["image"])
        ok("image : références transmises", len(seen["image"].get("input_references", [])) == 1)

        # Vidéo : Veo 3.1 Fast → Wan TI2V ; soumission, suivi, contenu.
        r = c.post(f"{gw}/v1/videos", headers=auth, json={"model": "google/veo-3.1-fast", "prompt": "p", "resolution": "720p", "aspect_ratio": "16:9", "duration": 8})
        job = r.json()
        ok("vidéo : tâche acceptée, identifiant porteur du serveur", r.status_code == 200 and job["id"] == "wan-fast~job42" and job["model"] == "wan-ai/wan2.2-ti2v-5b")
        poll = c.get(job["polling_url"], headers=auth).json()
        ok("vidéo : suivi completed + unsigned_urls", poll["status"] == "completed" and poll["unsigned_urls"][0].endswith("/v1/videos/wan-fast~job42/content"))
        ok("vidéo : contenu MP4", c.get(poll["unsigned_urls"][0], headers=auth).content == b"MP4DATA")

        # Veo 3.1 (qualité) sans image de départ → le modèle rapide ; avec image → le serveur qualité (ici éteint).
        r = c.post(f"{gw}/v1/videos", headers=auth, json={"model": "google/veo-3.1", "prompt": "p"})
        ok("vidéo : I2V sans image → modèle rapide", r.status_code == 200 and r.json()["model"] == "wan-ai/wan2.2-ti2v-5b")
        r = c.post(f"{gw}/v1/videos", headers=auth, json={"model": "google/veo-3.1", "prompt": "p", "frame_images": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}, "frame_type": "first_frame"}]})
        ok("serveur éteint : 503 upstream_unavailable (IDEM se replie)", r.status_code == 503 and r.json()["error"]["code"] == "upstream_unavailable")

        listed = {m["id"] for m in c.get(f"{gw}/v1/models", headers=auth).json()["data"]}
        ok("/v1/models : modèles et alias", {"deepseek/deepseek-v4.1-flash-1017", "google/veo-3.1-fast", "black-forest-labs/flux.2-klein-4b"} <= listed)

    print(f"\n{'ÉCHEC' if failures else 'OK'} — {len(failures)} échec(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
