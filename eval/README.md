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

## Abstention evaluation

`run_abstention_eval.py` measures the pipeline's own confidence gate on a set that can test refusal:
the same 45 answerable questions, plus 20 in `unanswerable.json` whose answers are not anywhere in the
50-document corpus. The gate is the shipped code, `ConfidenceScorer._retrieval_confidence` against
`LOW_CONFIDENCE_THRESHOLD = 0.30`.

```
python eval/run_abstention_eval.py       # writes eval/results/<date>-abstention.{json,md}
```

| scoring path | answerable answered | answerable refused | unanswerable refused | unanswerable answered |
|---|---|---|---|---|
| Hybrid RRF only (no reranker) | 45/45 | 0/45 | 0/20 | 20/20 |
| Shipped default: RRF then rerank | 14/45 | 31/45 | 18/20 | 2/20 |

The judge is `cross-encoder/ms-marco-MiniLM-L-6-v2`, with its relevance probability multiplied by 10
to stand in for the llama3 judge's 0-10 integer, so the scorer's existing /10 normalisation sees the
scale it expects. Nothing else in the gate is substituted.

What the two rows mean:

- On the reranked path the gate separates the two sets (AUC 0.80) but the 0.30 cut is too high for
  this judge: it refuses 31 of the 45 questions the corpus can answer.
- On the fusion path the gate never fires. Answerable and unanswerable questions both score 0.49 to
  0.78, median 0.583, so the gate cannot tell them apart at all.

Limits: only the pre-generation retrieval gate is measured. The composite gate that runs after
generation needs a served LLM for citation support and completeness. The absolute numbers belong to
the cross-encoder, not to llama3, so they show the gate's shape rather than its rate in the shipped
app. The 20 unanswerable questions were written for this corpus, not sampled from real traffic.
