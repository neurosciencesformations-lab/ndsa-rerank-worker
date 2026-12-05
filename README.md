# ndsa-rerank-worker

Worker RunPod **serverless** du re-ranker NDSA (`BAAI/bge-reranker-v2-m3`).

- **Le modèle est cuit dans l'image** : le réveil d'un worker ne télécharge plus 2,3 Go de poids,
  cause mesurée de l'endpoint resté **IN_QUEUE 570 s** sans jamais démarrer (04/12/2026).
- Entrée : `{"input": {"query": "…", "texts": ["…"], "max_car": 400, "batch": 32}}`
- Sortie : `{"scores": [...], "paires": N, "ms": …, "modele": "…"}`

## Build

Poussé sur `main` → GitHub Actions construit et publie `ghcr.io/neurosciencesformations-lab/ndsa-rerank-worker:v2`.

## Branchement RunPod

Template `070vzs6i4j` : image `ghcr.io/neurosciencesformations-lab/ndsa-rerank-worker:v2`,
`RERANK_MODEL=BAAI/bge-reranker-v2-m3`, `RERANK_MAX_PAIRS=200`, disque conteneur 30 Go,
`workersMin=0` / `workersMax=1` (aucune dépense au repos).
