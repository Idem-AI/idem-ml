# Serveur OmniSVG d'IDEM — GPU NVIDIA (CUDA 12.1), ≈ 26 Go de mémoire GPU pour la 8B.
#
#   docker build -t idem/omnisvg services/omnisvg
#   docker run --gpus all -p 8090:8090 -e OMNISVG_API_KEY=… -v omnisvg_hf:/models/hf idem/omnisvg
#
# Les poids (≈ 17 Go OmniSVG + ≈ 16 Go Qwen2.5-VL-7B) ne sont PAS dans l'image : ils sont téléchargés
# au premier démarrage dans le volume /models/hf (cache Hugging Face), ou lus depuis
# OMNISVG_WEIGHT_PATH / OMNISVG_BASE_PATH (dossiers locaux, voir README).
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    OMNISVG_REPO=/opt/omnisvg

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.10 python3-pip git curl libcairo2 libcairo2-dev \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python

# Le code officiel, figé sur un commit relu (inference.py, tokenizer.py, decoder.py, deepsvg/, config.yaml).
ARG OMNISVG_COMMIT=308b49b3e3df29c8b5424bbaa7f1f7c6ff218e8d
RUN git clone https://github.com/OmniSVG/OmniSVG.git /opt/omnisvg \
    && cd /opt/omnisvg && git checkout ${OMNISVG_COMMIT} && rm -rf .git

RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.3.0+cu121 torchvision==0.18.0+cu121 --index-url https://download.pytorch.org/whl/cu121
COPY requirements.txt /srv/requirements.txt
RUN python -m pip install -r /srv/requirements.txt

COPY server.py /srv/server.py

RUN useradd --create-home --uid 10001 omnisvg && mkdir -p /models/hf && chown -R omnisvg /models /opt/omnisvg
USER omnisvg

EXPOSE 8090
# Le chargement du modèle prend plusieurs minutes (bien plus au premier démarrage : téléchargement).
HEALTHCHECK --interval=30s --timeout=10s --start-period=900s --retries=3 \
  CMD curl -fsS http://localhost:8090/health || exit 1

CMD ["python", "/srv/server.py"]
