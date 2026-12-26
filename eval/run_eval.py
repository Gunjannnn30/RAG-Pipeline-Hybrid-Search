"""Retrieval evaluation for the hybrid search pipeline.

The pipeline's own components are used where they do not need a running
Ollama: BM25Index (src/indexing/bm25_index.py) and reciprocal_rank_fusion
(src/retrieval/fusion.py). The dense side and the reranker need models; here
they run on local sentence-transformers models instead of the app defaults
(nomic-embed-text and a llama3 relevance judge served by Ollama). Same
architecture, different weights - read every number with that in mind.

Corpus: 30 documents of a fictional analytics product knowledge base.
Queries: 45 labelled questions, one gold document each, written to include
paraphrases that share few words with the source.

Run:  python eval/run_eval.py
Writes: eval/results/<date>-retrieval.json and .md
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# chromadb is imported by src.indexing.vector_store at module import time but
# only used inside VectorStore.__init__, which this eval does not touch.
sys.modules.setdefault("chromadb", types.ModuleType("chromadb"))

from src.indexing.bm25_index import BM25Index  # noqa: E402
from src.models import Chunk  # noqa: E402
from src.retrieval.dense import RetrievalResult  # noqa: E402
from src.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402

EVAL = REPO / "eval"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load(name: str):
    return json.loads((EVAL / name).read_text())


def recall_at(ranked: list[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked[:k] else 0.0


def mrr(ranked: list[str], gold: str, k: int = 10) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if doc == gold:
            return 1.0 / i
    return 0.0


def ndcg_at(ranked: list[str], gold: str, k: int = 10) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if doc == gold:
            return 1.0 / math.log2(i + 1)
    return 0.0


def summarise(name: str, runs: list[dict]) -> dict:
    lat = [r["latency_ms"] for r in runs]
    return {
        "system": name,
        "n": len(runs),
        "recall@1": round(statistics.fmean(r["recall@1"] for r in runs), 3),
        "recall@5": round(statistics.fmean(r["recall@5"] for r in runs), 3),
        "recall@10": round(statistics.fmean(r["recall@10"] for r in runs), 3),
        "mrr@10": round(statistics.fmean(r["mrr"] for r in runs), 3),
        "ndcg@10": round(statistics.fmean(r["ndcg"] for r in runs), 3),
        "latency_ms": {
            "p50": round(statistics.median(lat), 2),
            "p95": round(sorted(lat)[int(len(lat) * 0.95)], 2),
        },
        "misses": [r["qid"] for r in runs if r["recall@5"] == 0.0],
    }


def main() -> None:
    corpus = load("corpus.json")
    queries = load("queries.json")

    chunks = [
        Chunk(chunk_id=d["doc_id"], doc_id=d["doc_id"], content=f"{d['title']}. {d['text']}",
              chunk_index=0, source_type="knowledge_base", title=d["title"])
        for d in corpus
    ]
    texts = [c.content for c in chunks]

    # --- sparse -----------------------------------------------------------
    bm25 = BM25Index(index_path=str(EVAL / "bm25_eval.pkl"))
    bm25.build(chunks)
    id_to_chunk = {c.chunk_id: c for c in chunks}

    # --- dense ------------------------------------------------------------
    from sentence_transformers import CrossEncoder, SentenceTransformer

    t0 = time.perf_counter()
    embedder = SentenceTransformer(EMBED_MODEL)
    doc_vecs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embed_load_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    reranker = CrossEncoder(RERANK_MODEL)
    rerank_load_ms = (time.perf_counter() - t0) * 1000

    def dense(query: str, k: int = 10) -> list[RetrievalResult]:
        qv = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = doc_vecs @ qv
        order = np.argsort(-sims)[:k]
        return [
            RetrievalResult(chunk_id=chunks[i].chunk_id, content=chunks[i].content,
                            score=float(sims[i]), metadata={"retrieval_type": "dense"})
            for i in order
        ]

    def sparse(query: str, k: int = 10) -> list[RetrievalResult]:
        out = []
        for chunk_id, score in bm25.query(query, top_k=k):
            c = id_to_chunk[chunk_id]
            out.append(RetrievalResult(chunk_id=chunk_id, content=c.content, score=score,
                                       metadata={"retrieval_type": "sparse"}))
        return out

    def hybrid(query: str, k: int = 10) -> list[RetrievalResult]:
        fused = reciprocal_rank_fusion(dense(query, 10), sparse(query, 10), top_k=20)
        return fused[:k]

    def hybrid_rerank(query: str, k: int = 5) -> list[RetrievalResult]:
        candidates = reciprocal_rank_fusion(dense(query, 10), sparse(query, 10), top_k=20)
        if not candidates:
            return []
        pairs = [(query, c.content) for c in candidates]
        scores = reranker.predict(pairs)
        order = np.argsort(-np.asarray(scores))
        return [
            RetrievalResult(chunk_id=candidates[i].chunk_id, content=candidates[i].content,
                            score=float(scores[i]), metadata={"retrieval_type": "hybrid_rerank"})
            for i in order[:k]
        ]

    systems = {
        "BM25 only": sparse,
        "Dense only (MiniLM)": dense,
        "Hybrid RRF (BM25 + dense)": hybrid,
        "Hybrid RRF + cross-encoder rerank": hybrid_rerank,
    }

    all_runs: dict[str, list[dict]] = {}
    for name, fn in systems.items():
        runs = []
        for q in queries:
            t0 = time.perf_counter()
            results = fn(q["query"])
            latency_ms = (time.perf_counter() - t0) * 1000
            ranked = [r.chunk_id for r in results]
            runs.append({
                "qid": q["qid"], "query": q["query"], "gold": q["doc_id"],
                "ranked": ranked, "latency_ms": latency_ms,
                "recall@1": recall_at(ranked, q["doc_id"], 1),
                "recall@5": recall_at(ranked, q["doc_id"], 5),
                "recall@10": recall_at(ranked, q["doc_id"], 10),
                "mrr": mrr(ranked, q["doc_id"]),
                "ndcg": ndcg_at(ranked, q["doc_id"]),
            })
        all_runs[name] = runs

    summary = [summarise(name, runs) for name, runs in all_runs.items()]

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_sha(),
        "corpus_documents": len(corpus),
        "queries": len(queries),
        "embedding_model": EMBED_MODEL,
        "reranker_model": RERANK_MODEL,
        "app_defaults": {"embedding": "nomic-embed-text via Ollama", "reranker": "llama3 relevance judge via Ollama"},
        "model_load_ms": {"embedder": round(embed_load_ms, 0), "reranker": round(rerank_load_ms, 0)},
        "summary": summary,
        "per_query": {name: runs for name, runs in all_runs.items()},
        "notes": [
            "One chunk per document; this measures document retrieval, not chunk ranking.",
            "Dense retrieval is in-memory cosine over MiniLM vectors, not the Chroma store the app uses.",
            "The reranker is a cross-encoder standing in for the app's llama3 relevance judge.",
            "Fusion weights and top-k are the app defaults (0.7 dense / 0.3 sparse, RRF k=60).",
        ],
    }

    out = EVAL / "results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (out / f"{stamp}-retrieval.json").write_text(json.dumps(result, indent=2))
    md = render(result)
    (out / f"{stamp}-retrieval.md").write_text(md)
    print(md)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def render(r: dict) -> str:
    lines = [
        "# Retrieval evaluation",
        "",
        f"Run {r['generated_at']} at commit `{r['commit']}`. {r['corpus_documents']} documents, {r['queries']} labelled questions.",
        "",
        "| system | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in r["summary"]:
        lines.append(
            f"| {s['system']} | {s['recall@1']} | {s['recall@5']} | {s['recall@10']} | "
            f"{s['mrr@10']} | {s['ndcg@10']} | {s['latency_ms']['p50']} | {s['latency_ms']['p95']} |"
        )
    best = max(r["summary"], key=lambda s: s["recall@5"])
    worst = min(r["summary"], key=lambda s: s["recall@5"])
    lines += [
        "",
        f"Best at recall@5: **{best['system']}** ({best['recall@5'] * 100:.1f}%). "
        f"Weakest: {worst['system']} ({worst['recall@5'] * 100:.1f}%).",
        "",
        "## Queries the best system still misses at k=5",
        "",
    ]
    if best["misses"]:
        lines.append(", ".join(best["misses"]))
    else:
        lines.append("None.")
    lines += [
        "",
        "## Models used",
        "",
        f"- Embeddings: `{r['embedding_model']}` (app default: {r['app_defaults']['embedding']})",
        f"- Reranker: `{r['reranker_model']}` (app default: {r['app_defaults']['reranker']})",
        "",
        "## Reproduce",
        "",
        "```",
        "pip install rank_bm25 sentence-transformers numpy",
        "python eval/run_eval.py",
        "```",
        "",
        "Limits: one chunk per document, so chunk-level ranking is not measured. The dense and rerank "
        "stages run on local MiniLM models because the app's Ollama models are not part of this eval "
        "environment; fusion weights and top-k are the app defaults. Generation quality (answer "
        "correctness, citation accuracy) is not measured here because it needs a served LLM.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
