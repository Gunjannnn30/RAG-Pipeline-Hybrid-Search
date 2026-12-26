# Retrieval evaluation

Run 2026-12-26T20:50:31+00:00 at commit `fcee373`. 50 documents, 45 labelled questions.

| system | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| BM25 only | 0.756 | 0.844 | 0.911 | 0.797 | 0.824 | 0.07 | 0.2 |
| Dense only (MiniLM) | 0.889 | 1.0 | 1.0 | 0.944 | 0.959 | 7.24 | 8.52 |
| Hybrid RRF (BM25 + dense) | 0.822 | 1.0 | 1.0 | 0.894 | 0.921 | 7.54 | 8.92 |
| Hybrid RRF + cross-encoder rerank | 0.956 | 1.0 | 1.0 | 0.978 | 0.984 | 338.79 | 419.43 |

Best at recall@5: **Dense only (MiniLM)** (100.0%). Weakest: BM25 only (84.4%).

## Queries the best system still misses at k=5

None.

## Models used

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (app default: nomic-embed-text via Ollama)
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (app default: llama3 relevance judge via Ollama)

## Reproduce

```
pip install rank_bm25 sentence-transformers numpy
python eval/run_eval.py
```

Limits: one chunk per document, so chunk-level ranking is not measured. The dense and rerank stages run on local MiniLM models because the app's Ollama models are not part of this eval environment; fusion weights and top-k are the app defaults. Generation quality (answer correctness, citation accuracy) is not measured here because it needs a served LLM.
