# Abstention evaluation

Run 2026-12-29T16:51:38+00:00 at commit `11cddde`. 50 documents, 45 answerable questions and 20 questions whose answers are not in the corpus. Gate: retrieval confidence >= 0.3.

| scoring path | answerable answered | answerable refused | unanswerable refused | unanswerable answered |
|---|---|---|---|---|
| Hybrid RRF only (no reranker) | 45/45 | 0/45 | 0/20 | 20/20 |
| Shipped default: RRF -> rerank, judge score 0-10 | 14/45 | 31/45 | 18/20 | 2/20 |
| RRF -> rerank, raw logit / 10 (uncalibrated) | 1/45 | 44/45 | 20/20 | 0/20 |

## Confidence ranges

| scoring path | answerable min / median / max | unanswerable min / median / max |
|---|---|---|
| Hybrid RRF only (no reranker) | 0.491 / 0.583 / 0.778 | 0.518 / 0.583 / 0.778 |
| Shipped default: RRF -> rerank, judge score 0-10 | 0.065 / 0.213 / 0.993 | 0.011 / 0.103 / 0.378 |
| RRF -> rerank, raw logit / 10 (uncalibrated) | -0.868 / -0.45 / 0.64 | -1.034 / -0.448 / -0.132 |

## Does the gate separate answerable from unanswerable?

| scoring path | AUC | at 0.15 | at 0.20 | at 0.25 | at 0.30 |
|---|---|---|---|---|---|
| Hybrid RRF only (no reranker) | 0.483 | 0/45 vs 0/20 | 0/45 vs 0/20 | 0/45 vs 0/20 | 0/45 vs 0/20 |
| Shipped default: RRF -> rerank, judge score 0-10 | 0.804 | 4/45 vs 12/20 | 11/45 vs 14/20 | 28/45 vs 17/20 | 31/45 vs 18/20 |
| RRF -> rerank, raw logit / 10 (uncalibrated) | 0.559 | 43/45 vs 20/20 | 44/45 vs 20/20 | 44/45 vs 20/20 | 44/45 vs 20/20 |

Each cell is answerable refused / unanswerable refused at that threshold.


## What the unanswerable questions retrieved (shipped path)

| id | question | top passage | confidence | gate |
|---|---|---|---|---|
| u01 | How much does the Growth plan cost per seat each month? | d14 Billing and invoices | 0.055 | refuse |
| u02 | Does Kestrel support SCIM provisioning so new members are created automatically? | d01 Signing in with SSO | 0.038 | refuse |
| u03 | Which security certifications does Kestrel hold, such as SOC 2 or ISO 27001? | d01 Signing in with SSO | 0.085 | refuse |
| u04 | How many dashboards can a single workspace hold? | d05 Data retention policy | 0.212 | refuse |
| u05 | Is there a GraphQL API for running queries against a dashboard? | d40 Filters and parameters | 0.107 | refuse |
| u06 | How do I connect a MySQL database as a data source? | d10 Connecting a Postgres database | 0.103 | refuse |
| u07 | Which encryption algorithm protects connector credentials at rest? | d43 Data source credentials | 0.2 | refuse |
| u08 | Can Kestrel send alerts to PagerDuty for on-call escalation? | d21 Mobile app support | 0.158 | refuse |
| u09 | What is the maximum number of API keys a workspace can create? | d03 API rate limits | 0.304 | pass |
| u10 | How do I transfer ownership of a dashboard to another member? | d19 Public dashboard links | 0.247 | refuse |
| u11 | Does Kestrel offer a free trial, and how long is it? | d02 Resetting a password | 0.097 | refuse |
| u12 | What is the largest CSV file I can upload to build a chart? | d06 Exporting data to CSV | 0.086 | refuse |
| u13 | What programming language is the Kestrel backend written in? | d50 Browser support | 0.078 | refuse |
| u14 | Can I white-label dashboards so the Kestrel logo and branding are removed? | d09 Roles and permissions | 0.26 | refuse |
| u15 | Which IP addresses does Kestrel call my webhook endpoint from? | d10 Connecting a Postgres database | 0.165 | refuse |
| u16 | How do I migrate my dashboards from Tableau? | d18 Data residency | 0.103 | refuse |
| u17 | Is there a sandbox workspace I can use to test alerts before going live? | d13 Alert evaluation frequency | 0.033 | refuse |
| u18 | What is the maximum number of rows one chart can render? | d06 Exporting data to CSV | 0.029 | refuse |
| u19 | Can I export a scheduled report straight into a Google Drive folder? | d07 Scheduled reports | 0.011 | refuse |
| u20 | How long does it take to erase a member's personal data after they request deletion? | d05 Data retention policy | 0.378 | pass |

## Models used

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (app default: nomic-embed-text via Ollama)
- Relevance judge: `cross-encoder/ms-marco-MiniLM-L-6-v2`, relevance probability x10 (app default: llama3 relevance judge via Ollama)

## Reproduce

```
pip install rank_bm25 sentence-transformers numpy
python eval/run_abstention_eval.py
```

## Limits

- Only the retrieval-confidence gate is measured. The composite gate that runs after generation needs a served LLM for citation support and completeness, so it is not measured here.
- The judge is a cross-encoder, not llama3. Its scores sit on the same 0-10 scale by construction, but the absolute values differ from the app's judge.
- One chunk per document, so this measures document-level retrieval confidence.
- The 20 unanswerable questions are written for this 50-document corpus; they are not a sample of real user traffic.
