# Passerelle d'idem-ml — CPU seul, aucun modèle chargé ici.
#
#   docker build -t idem/ml-gateway services/gateway
#   docker run -p 8080:8080 -e IDEM_ML_API_KEY=… idem/ml-gateway
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /srv/requirements.txt
RUN pip install -r /srv/requirements.txt
COPY server.py models.yaml /srv/

RUN useradd --create-home --uid 10001 gateway
USER gateway

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 CMD curl -fsS http://localhost:8080/health || exit 1
CMD ["python", "/srv/server.py"]
