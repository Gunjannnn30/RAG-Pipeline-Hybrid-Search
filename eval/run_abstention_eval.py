"""Abstention (confidence gate) evaluation for the hybrid search pipeline.

Measures what the pipeline's own confidence gate does on a set that can
actually test refusal: the 45 answerable questions in eval/queries.json,
plus the 20 questions in eval/unanswerable.json whose answers are not in
the 50-document corpus.

The gate is the pipeline's own code:
  src/generation/pipeline.py  -> LOW_CONFIDENCE_THRESHOLD and ask()'s first gate
  src/generation/confidence.py -> ConfidenceScorer._retrieval_confidence

What is substituted, and why: the app's reranker and completeness/citation
judges are llama3 calls to a local Ollama server, which is not available in
this environment. The closest reproducible stand-ins are the same ones
eval/run_eval.py uses: all-MiniLM-L6-v2 for embeddings and
cross-encoder/ms-marco-MiniLM-L-6-v2 for the relevance judge. The
cross-encoder's relevance probability (sigmoid of its logit) is multiplied
by 10 to stand in for the judge's 0-10 integer score, so the scorer's
existing /10 normalisation sees the same 0-10 scale it sees from llama3.

Only the retrieval-confidence gate is measured. The composite gate that runs
after generation needs a served LLM for citation support and completeness;
it is not measured here, and every question that clears the retrieval gate
is counted as answered.

Run:  python eval/run_abstention_eval.py
Writes: eval/results/<date>-abstention.json and .md
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# chromadb is imported by src.indexing.vector_store at module import time but
# only used inside VectorStore.__init__, which this eval does not touch.
sys.modules.setdefault("chromadb", types.ModuleType("chromadb"))

from src.config import RRF_DENSE_WEIGHT, RRF_SPARSE_WEIGHT  # noqa: E402
from src.generation.confidence import ConfidenceScorer  # noqa: E402
from src.generation.pipeline import LOW_CONFIDENCE_THRESHOLD  # noqa: E402
from src.indexing.bm25_index import BM25Index  # noqa: E402
from src.models import Chunk  # noqa: E402
from src.retrieval.dense import RetrievalResult  # noqa: E402
from src.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402

EVAL = REPO / "eval"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_K = 5
FUSION_TOP_K = 20


def load(name: str):
    return json.loads((EVAL / name).read_text())


def auc(pos: list[float], neg: list[float]) -> float:
    """Probability that an answerable question scores above an unanswerable one."""
    wins = 0.0
    for a in pos:
        for b in neg:
            wins += 1.0 if a > b else 0.5 if a == b else 0.0
    return wins / (len(pos) * len(neg))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def main() -> None:
    corpus = load("corpus.json")
    answerable = load("queries.json")
    unanswerable = load("unanswerable.json")

    chunks = [
        Chunk(chunk_id=d["doc_id"], doc_id=d["doc_id"], content=f"{d['title']}. {d['text']}",
              chunk_index=0, source_type="knowledge_base", title=d["title"])
        for d in corpus
    ]
    texts = [c.content for c in chunks]
    id_to_chunk = {c.chunk_id: c for c in chunks}

    bm25 = BM25Index(index_path=str(EVAL / "bm25_eval_abstention.pkl"))
    bm25.build(chunks)

    from sentence_transformers import CrossEncoder, SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL)
    doc_vecs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    reranker = CrossEncoder(RERANK_MODEL)

    def dense(query: str, k: int = 10) -> list[RetrievalResult]:
        qv = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = doc_vecs @ qv
        order = np.argsort(-sims)[:k]
        return [
            RetrievalResult(chunk_id=chunks[i].chunk_id, content=chunks[i].content,
                            score=float(sims[i]), metadata={"title": chunks[i].title,
                                                            "retrieval_type": "dense"})
            for i in order
        ]

    def sparse(query: str, k: int = 10) -> list[RetrievalResult]:
        out = []
        for chunk_id, score in bm25.query(query, top_k=k):
            c = id_to_chunk[chunk_id]
            out.append(RetrievalResult(chunk_id=chunk_id, content=c.content, score=score,
                                       metadata={"title": c.title, "retrieval_type": "sparse"}))
        return out

    def fuse(query: str) -> list[RetrievalResult]:
        return reciprocal_rank_fusion(dense(query, 10), sparse(query, 10), top_k=FUSION_TOP_K)

    def rerank(query: str, candidates: list[RetrievalResult], scale: str) -> list[RetrievalResult]:
        if not candidates:
            return []
        logits = reranker.predict([(query, c.content) for c in candidates])
        out = []
        for c, logit in zip(candidates, logits):
            logit = float(logit)
            if scale == "judge":          # 0-10 relevance, like the llama3 judge
                score = sigmoid(logit) * 10.0
            else:                          # raw logit / 10: the uncalibrated version
                score = logit / 10.0
            out.append(RetrievalResult(chunk_id=c.chunk_id, content=c.content, score=score,
                                       metadata={**c.metadata, "rerank_score": score}))
        out.sort(key=lambda r: r.score, reverse=True)
        return out[:RERANK_TOP_K]

    scorer = ConfidenceScorer()
    gate = LOW_CONFIDENCE_THRESHOLD

    configs = {
        "Hybrid RRF only (no reranker)": lambda q: fuse(q),
        "Shipped default: RRF -> rerank, judge score 0-10": lambda q: rerank(q, fuse(q), "judge"),
        "RRF -> rerank, raw logit / 10 (uncalibrated)": lambda q: rerank(q, fuse(q), "raw"),
    }

    def run_set(rows: list[dict], id_key: str, fn) -> list[dict]:
        out = []
        for r in rows:
            chunks_out = fn(r["query"])
            conf = scorer._retrieval_confidence(chunks_out) if chunks_out else 0.0
            out.append({
                "qid": r[id_key],
                "query": r["query"],
                "gold": r.get("doc_id"),
                "retrieval_confidence": round(conf, 3),
                "passed_gate": conf >= gate,
                "top_chunk": chunks_out[0].chunk_id if chunks_out else None,
                "top_title": chunks_out[0].metadata.get("title") if chunks_out else None,
                "scores": [round(c.score, 3) for c in chunks_out[:5]],
            })
        return out

    results: dict[str, dict] = {}
    for name, fn in configs.items():
        ans = run_set(answerable, "qid", fn)
        una = run_set(unanswerable, "uid", fn)
        ans_conf = [r["retrieval_confidence"] for r in ans]
        una_conf = [r["retrieval_confidence"] for r in una]
        results[name] = {
            "answerable": ans,
            "unanswerable": una,
            "separation": {
                "auc": round(auc(ans_conf, una_conf), 3),
                "sweep": [
                    {"threshold": t,
                     "answerable_refused": sum(1 for c in ans_conf if c < t),
                     "unanswerable_refused": sum(1 for c in una_conf if c < t)}
                    for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
                ],
            },
            "summary": {
                "threshold": gate,
                "answerable_n": len(ans),
                "answerable_answered": sum(1 for r in ans if r["passed_gate"]),
                "answerable_refused": sum(1 for r in ans if not r["passed_gate"]),
                "unanswerable_n": len(una),
                "unanswerable_refused": sum(1 for r in una if not r["passed_gate"]),
                "unanswerable_answered": sum(1 for r in una if r["passed_gate"]),
                "answerable_conf_min": round(min(ans_conf), 3),
                "answerable_conf_max": round(max(ans_conf), 3),
                "answerable_conf_median": round(statistics.median(ans_conf), 3),
                "unanswerable_conf_min": round(min(una_conf), 3),
                "unanswerable_conf_max": round(max(una_conf), 3),
                "unanswerable_conf_median": round(statistics.median(una_conf), 3),
            },
        }
        print(name)
        print(json.dumps(results[name]["summary"], indent=2))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_sha(),
        "corpus_documents": len(corpus),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "threshold": gate,
        "embedding_model": EMBED_MODEL,
        "judge_substitute": RERANK_MODEL,
        "app_defaults": {"embedding": "nomic-embed-text via Ollama",
                         "reranker": "llama3 relevance judge via Ollama",
                         "completeness": "llama3 0-10 judge via Ollama"},
        "fusion_weights": {"dense": RRF_DENSE_WEIGHT, "sparse": RRF_SPARSE_WEIGHT},
        "configs": results,
        "notes": [
            "Only the retrieval-confidence gate is measured; the composite gate after generation needs a served LLM.",
            "The cross-encoder's relevance probability x10 stands in for the llama3 judge's 0-10 score.",
            "One chunk per document, so this measures document-level retrieval confidence.",
            "The 45 answerable questions are unchanged from eval/queries.json, so the retrieval numbers in eval/results reproduce.",
        ],
    }

    out = EVAL / "results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (out / f"{stamp}-abstention.json").write_text(json.dumps(payload, indent=2))
    md = render(payload)
    (out / f"{stamp}-abstention.md").write_text(md)
    print(md)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def render(r: dict) -> str:
    lines = [
        "# Abstention evaluation",
        "",
        f"Run {r['generated_at']} at commit `{r['commit']}`. {r['corpus_documents']} documents, "
        f"{r['answerable_questions']} answerable questions and {r['unanswerable_questions']} questions "
        f"whose answers are not in the corpus. Gate: retrieval confidence >= {r['threshold']}.",
        "",
        "| scoring path | answerable answered | answerable refused | unanswerable refused | unanswerable answered |",
        "|---|---|---|---|---|",
    ]
    for name, block in r["configs"].items():
        s = block["summary"]
        lines.append(
            f"| {name} | {s['answerable_answered']}/{s['answerable_n']} | {s['answerable_refused']}/{s['answerable_n']} | "
            f"{s['unanswerable_refused']}/{s['unanswerable_n']} | {s['unanswerable_answered']}/{s['unanswerable_n']} |"
        )
    lines += ["", "## Confidence ranges", "",
              "| scoring path | answerable min / median / max | unanswerable min / median / max |",
              "|---|---|---|"]
    for name, block in r["configs"].items():
        s = block["summary"]
        lines.append(
            f"| {name} | {s['answerable_conf_min']} / {s['answerable_conf_median']} / {s['answerable_conf_max']} | "
            f"{s['unanswerable_conf_min']} / {s['unanswerable_conf_median']} / {s['unanswerable_conf_max']} |"
        )
    lines += ["", "## Does the gate separate answerable from unanswerable?", "",
              "| scoring path | AUC | at 0.15 | at 0.20 | at 0.25 | at 0.30 |",
              "|---|---|---|---|---|---|"]
    for name, block in r["configs"].items():
        sep = block["separation"]
        row = {x["threshold"]: x for x in sep["sweep"]}
        cells = [f"{row[t]['answerable_refused']}/45 vs {row[t]['unanswerable_refused']}/20"
                 for t in (0.15, 0.20, 0.25, 0.30)]
        lines.append(f"| {name} | {sep['auc']} | " + " | ".join(cells) + " |")
    lines += ["", "Each cell is answerable refused / unanswerable refused at that threshold.", ""]
    primary = r["configs"]["Shipped default: RRF -> rerank, judge score 0-10"]
    lines += ["", "## What the unanswerable questions retrieved (shipped path)", "",
              "| id | question | top passage | confidence | gate |", "|---|---|---|---|---|"]
    for row in primary["unanswerable"]:
        lines.append(f"| {row['qid']} | {row['query']} | {row['top_chunk']} {row['top_title']} | "
                     f"{row['retrieval_confidence']} | {'pass' if row['passed_gate'] else 'refuse'} |")
    lines += [
        "",
        "## Models used",
        "",
        f"- Embeddings: `{r['embedding_model']}` (app default: {r['app_defaults']['embedding']})",
        f"- Relevance judge: `{r['judge_substitute']}`, relevance probability x10 (app default: {r['app_defaults']['reranker']})",
        "",
        "## Reproduce",
        "",
        "```",
        "pip install rank_bm25 sentence-transformers numpy",
        "python eval/run_abstention_eval.py",
        "```",
        "",
        "## Limits",
        "",
        "- Only the retrieval-confidence gate is measured. The composite gate that runs after generation "
        "needs a served LLM for citation support and completeness, so it is not measured here.",
        "- The judge is a cross-encoder, not llama3. Its scores sit on the same 0-10 scale by construction, "
        "but the absolute values differ from the app's judge.",
        "- One chunk per document, so this measures document-level retrieval confidence.",
        "- The 20 unanswerable questions are written for this 50-document corpus; they are not a sample of "
        "real user traffic.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
