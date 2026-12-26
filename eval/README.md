# Retrieval evaluation

A labelled retrieval set for the pipeline, run 27 December 2026 at commit `fcee373`: 50 documents
of a fictional analytics knowledge base and 45 questions, one gold document each, written to include
paraphrases that share few words with the source.

```
pip install rank_bm25 sentence-transformers numpy
python eval/run_eval.py        # writes eval/results/<date>-retrieval.{json,md}
```

| system | recall@1 | recall@5 | MRR@10 | nDCG@10 | p50 ms |
|---|---|---|---|---|---|
| BM25 only | 0.756 | 0.844 | 0.797 | 0.824 | 0.07 |
| Dense only | 0.889 | 1.000 | 0.944 | 0.959 | 7.2 |
| Hybrid RRF (0.7 dense / 0.3 sparse) | 0.822 | 1.000 | 0.894 | 0.921 | 7.5 |
| Hybrid RRF + cross-encoder rerank | 0.956 | 1.000 | 0.978 | 0.984 | 339 |

## What the numbers say

- Lexical search alone misses roughly one question in five at rank 1. Dense retrieval fixes most of
  that, which is what the hybrid design is for.
- **On this set the hybrid did not beat dense retrieval on its own** (0.822 against 0.889 at rank 1).
  With 50 documents, BM25's extra candidates mostly push the right document down rather than up.
  A larger corpus is the honest way to test whether fusion earns its place.
- Reranking is what lifts rank 1 to 0.956, and it costs about 340 ms per query against 7 ms without.
  That is the real trade: quality for a third of a second.

## Models used

The app's defaults are `nomic-embed-text` for embeddings and a `llama3` relevance judge for
reranking, both served by Ollama. Neither is available in the environment this was measured in, so:

- embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

Fusion, the RRF weights (0.7 / 0.3, k=60), top-k and the metrics are the app's own code. The
absolute numbers belong to these models, not to the Ollama ones; the comparison between systems is
what carries over.

## Limits

- One chunk per document, so this measures document retrieval, not chunk ranking.
- Dense retrieval here is in-memory cosine over MiniLM vectors, not the Chroma store the app uses.
- Generation quality (answer correctness, citation accuracy) is not measured: that needs a served LLM
  and the app's own judge.
