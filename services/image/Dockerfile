# Serveur d'images d'idem-ml — FLUX.2 [klein] 4B (Apache 2.0), GPU NVIDIA ≥ 24 Go (IMAGE_CPU_OFFLOAD=1 en dessous).
#
#   docker build -t idem/ml-image services/image
#   docker run --gpus all -p 8091:8091 -e IMAGE_API_KEY=… -v idem_ml_hf:/models/hf idem/ml-image
#
# Les poids (≈ 16 Go) ne sont PAS dans l'image : téléchargés au premier démarrage dans /models/hf.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models/hf
RUN apt-get update && apt-get install -y --no-install-recommends python3.11 python3-pip curl \
    && rm -rf /var/lib/apt/lists/* && ln -sf /usr/bin/python3.11 /usr/local/bin/python

RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# FLUX.2 klein demande un diffusers récent : vérifier la version minimale sur la fiche Hugging Face avant de construire.
ARG DIFFUSERS_VERSION=0.37.0
RUN python -m pip install diffusers==${DIFFUSERS_VERSION}
COPY requirements.txt /srv/requirements.txt
RUN python -m pip install -r /srv/requirements.txt
COPY server.py /srv/server.py

RUN useradd --create-home --uid 10001 ml && mkdir -p /models/hf && chown -R ml /models
USER ml
EXPOSE 8091
HEALTHCHECK --interval=30s --timeout=10s --start-period=900s --retries=3 CMD curl -fsS http://localhost:8091/health || exit 1
CMD ["python", "/srv/server.py"]
