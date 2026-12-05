"""Worker RunPod serverless — re-ranker NDSA (bge-reranker-v2-m3).

Entrée  : {"input": {"query": "…", "texts": ["…", "…"], "max_car": 0, "batch": 32}}
Sortie  : {"scores": [0.87, 0.12, …], "paires": 3, "ms": 41.2, "modele": "…"}

Le modèle est CUIT dans l'image (voir Dockerfile) : aucun téléchargement au démarrage,
sinon chaque réveil de worker repaie 2,3 Go de poids et reste IN_QUEUE plusieurs minutes.
"""
import os
import time

import runpod
from sentence_transformers import CrossEncoder

MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
MAX_LEN = int(os.getenv("RERANK_MAX_LEN", "512"))
DEV = "cpu" if os.getenv("FORCE_CPU") == "1" else "cuda"
_ce = None


def charger():
    global _ce
    if _ce is None:
        t0 = time.time()
        _ce = CrossEncoder(MODEL, max_length=MAX_LEN, device=DEV)
        print(f"[worker] modèle chargé en {time.time() - t0:.1f} s sur {DEV}", flush=True)
    return _ce


def handler(job):
    d = (job or {}).get("input") or {}
    query, textes = d.get("query"), d.get("texts") or []
    if not query or not isinstance(textes, list) or not textes:
        return {"error": "input doit contenir query (str) et texts (list[str] non vide)", "scores": []}
    max_car = int(d.get("max_car") or 0)
    if max_car > 0:
        textes = [str(t)[:max_car] for t in textes]
    t0 = time.time()
    scores = charger().predict([[query, str(t)] for t in textes],
                               batch_size=int(d.get("batch") or 32))
    return {"scores": [float(s) for s in scores], "paires": len(textes),
            "ms": round((time.time() - t0) * 1000, 1), "modele": MODEL}


if __name__ == "__main__":
    charger()                     # préchauffage : le worker n'est « prêt » qu'avec le modèle en GPU
    runpod.serverless.start({"handler": handler})
