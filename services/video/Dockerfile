# Serveur vidéo d'idem-ml — Wan 2.2 (Apache 2.0) : WAN_MODE=ti2v (5B, GPU ≥ 24 Go) ou i2v (A14B, GPU 80 Go).
#
#   docker build -t idem/ml-video services/video
#   docker run --gpus all -p 8092:8092 -e VIDEO_API_KEY=… -e WAN_MODE=ti2v -v idem_ml_hf:/models/hf idem/ml-video
#
# Les poids (TI2V-5B ≈ 35 Go, I2V-A14B ≈ 120 Go) ne sont PAS dans l'image : téléchargés au premier démarrage.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models/hf
RUN apt-get update && apt-get install -y --no-install-recommends python3.11 python3-pip curl ffmpeg \
    && rm -rf /var/lib/apt/lists/* && ln -sf /usr/bin/python3.11 /usr/local/bin/python

RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
ARG DIFFUSERS_VERSION=0.37.0
RUN python -m pip install diffusers==${DIFFUSERS_VERSION}
COPY requirements.txt /srv/requirements.txt
RUN python -m pip install -r /srv/requirements.txt
COPY server.py /srv/server.py

RUN useradd --create-home --uid 10001 ml && mkdir -p /models/hf /data/videos && chown -R ml /models /data
USER ml
EXPOSE 8092
HEALTHCHECK --interval=30s --timeout=10s --start-period=1800s --retries=3 CMD curl -fsS http://localhost:8092/health || exit 1
CMD ["python", "/srv/server.py"]
