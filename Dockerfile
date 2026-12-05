# Worker NDSA de re-ranking — modèle cuit dans l'image (cold start = tirage d'image seulement)
FROM runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04

ENV HF_HOME=/models \
    TRANSFORMERS_CACHE=/models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir "runpod==1.6.2" "sentence-transformers==3.0.1"

# ~2,3 Go de poids téléchargés UNE FOIS, au build — plus jamais au réveil
RUN python -c "from sentence_transformers import CrossEncoder; \
CrossEncoder('BAAI/bge-reranker-v2-m3', max_length=512); print('modele cuit dans l image')"

COPY handler.py /handler.py
CMD ["python", "-u", "/handler.py"]
