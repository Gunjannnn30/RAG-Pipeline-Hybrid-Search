"""Document search: a single page over the hybrid retrieval API.

The engine is unchanged: this page posts to the FastAPI service in
src/api/main.py, which runs the hybrid retriever, the reranker, citation
verification and the confidence gate. Everything here is presentation.
"""

from __future__ import annotations

import os
import time

import httpx
import streamlit as st

API_BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000")
REQUEST_TIMEOUT = 180.0

st.set_page_config(
    page_title="Document search",
    page_icon="",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    .stApp { background: #0e1116; }
    #MainMenu, header, footer { visibility: hidden; }
    .block-container {
        padding-top: 3rem;
        padding-bottom: 4rem;
        max-width: 720px;
    }
    html, body, [class*="css"], .stMarkdown, p, li, label, input, textarea, button {
        font-family: ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    h1 {
        font-size: 30px;
        font-weight: 650;
        letter-spacing: -0.02em;
        color: #f2f4f8;
        margin-bottom: 0.35rem;
    }
    .lede {
        color: #99a1ad;
        font-size: 15.5px;
        line-height: 1.6;
        margin: 0 0 1.8rem 0;
        max-width: 34rem;
    }
    .label {
        font-size: 12px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #7f8894;
        margin: 0 0 0.45rem 0;
        padding-top: 1.7rem;
    }
    .label:first-child { padding-top: 0; }
    div[data-testid="stExpander"] { margin-top: 1rem; }
    .answer {
        font-size: 17px;
        line-height: 1.7;
        color: #eceff4;
        white-space: pre-wrap;
        margin: 0.2rem 0 0.9rem 0;
    }
    .refusal {
        font-size: 17px;
        line-height: 1.65;
        color: #eceff4;
        margin: 0.2rem 0 0.5rem 0;
    }
    .muted { color: #99a1ad; font-size: 14px; line-height: 1.6; }
    .source {
        border-left: 2px solid #2b3340;
        padding: 0.1rem 0 0.1rem 0.9rem;
        margin: 0.6rem 0 0.9rem 0;
    }
    .source-title { color: #e6e9ee; font-size: 14.5px; font-weight: 600; }
    .source-meta { color: #7f8894; font-size: 12.5px; }
    .source-text {
        color: #aab2bd;
        font-size: 13.5px;
        line-height: 1.6;
        margin-top: 0.35rem;
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .conf-line {
        display: flex;
        align-items: baseline;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-top: 0.2rem;
    }
    .conf-word { font-size: 14px; font-weight: 650; }
    .conf-high { color: #6ee7a8; }
    .conf-fair { color: #e6d08a; }
    .conf-low  { color: #f0a37e; }
    .conf-note { color: #99a1ad; font-size: 13.5px; line-height: 1.6; }
    div[data-testid="stForm"] { border: none; padding: 0; }
    .stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background-color: #1b2431 !important;
        color: #e8ebf0 !important;
        border: 1px solid #2b3648 !important;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6rem 1.1rem;
    }
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #232e3f !important;
        border-color: #3b4960 !important;
        color: #ffffff !important;
    }
    .stTextInput input {
        font-size: 16px;
        padding: 0.7rem 0.9rem;
        border-radius: 8px;
    }
    div[data-testid="stExpander"] details {
        border: 1px solid #1d232c;
        border-radius: 8px;
        background: #11151b;
    }
    hr { border-color: #1d232c; }
    @media (max-width: 520px) {
        .block-container { padding-top: 1.6rem; }
        h1 { font-size: 25px; }
        .answer, .refusal { font-size: 16px; }
        .lede { font-size: 14.5px; }
    }
</style>
""",
    unsafe_allow_html=True,
)

CONFIDENCE_WORDS = [
    (0.75, "High", "conf-high"),
    (0.50, "Fair", "conf-fair"),
    (0.30, "Low", "conf-low"),
    (0.00, "Very low", "conf-low"),
]


def confidence_words(composite: float) -> tuple[str, str]:
    for cut, word, css in CONFIDENCE_WORDS:
        if composite >= cut:
            return word, css
    return "Very low", "conf-low"


def service_state() -> tuple[bool, int, bool]:
    """Return (reachable, indexed chunks, model server up)."""
    try:
        resp = httpx.get(f"{API_BASE}/health", timeout=4.0)
        resp.raise_for_status()
        data = resp.json()
        return True, int(data.get("indexed_chunks", 0)), bool(data.get("ollama_available", False))
    except Exception:
        return False, 0, False


SOURCE_TYPES = {
    "knowledge_base": "Knowledge base",
    "pdf": "PDF",
    "md": "Markdown",
    "txt": "Text",
    "html": "Web page",
    "htm": "Web page",
}


def source_block(chunk: dict, index: int, show_text: bool = True) -> str:
    meta = chunk.get("metadata") or {}
    title = meta.get("title") or meta.get("filename") or "Untitled document"
    source_type = SOURCE_TYPES.get(meta.get("source_type") or "", meta.get("source_type") or "Document")
    bits = [f"{source_type}", f"passage {index}"]
    if meta.get("page"):
        bits.insert(0, f"page {meta['page']}")
    excerpt = (chunk.get("content") or "").strip()
    if excerpt.lower().startswith(title.lower()):
        excerpt = excerpt[len(title):].lstrip(". ").strip()
    if len(excerpt) > 320:
        excerpt = excerpt[:317].rstrip() + "..."
    text_html = f'<div class="source-text">{excerpt}</div>' if show_text and excerpt else ""
    return (
        f'<div class="source"><div class="source-title">{title}</div>'
        f'<div class="source-meta">{" &middot; ".join(bits)}</div>{text_html}</div>'
    )


def refusal_parts(answer: str) -> tuple[str, str]:
    """Split the pipeline's refusal into (partial answer, rest)."""
    partial = ""
    body = answer or ""
    marker = "Partial answer (low confidence):"
    if body.startswith(marker):
        partial, _, body = body.partition("\n\n---\n")
        partial = partial[len(marker):].strip()
    cut = body.find("What I found:")
    if cut != -1:
        body = body[:cut]
    return partial, body.strip()


def render_result(data: dict, elapsed: float) -> None:
    is_confident = bool(data.get("is_confident", True))
    answer = data.get("answer", "") or ""
    chunks = data.get("context_chunks") or []
    citations = data.get("citations") or []
    conf = data.get("confidence") or {}
    composite = float(conf.get("composite", 0.0))

    if is_confident:
        st.markdown('<div class="label">Answer</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="answer">{answer}</div>', unsafe_allow_html=True)

        if chunks:
            st.markdown('<div class="label">Where this came from</div>', unsafe_allow_html=True)
            st.markdown(source_block(chunks[0], 1), unsafe_allow_html=True)

        word, css = confidence_words(composite)
        st.markdown(
            f'<div class="conf-line"><span class="conf-word {css}">{word} confidence</span>'
            f'<span class="conf-note">{composite:.2f} out of 1.00, from how well the passages matched '
            f"the question, how many claims had a source behind them, and how completely the answer "
            f"covered the question.</span></div>",
            unsafe_allow_html=True,
        )

        with st.expander("Check the answer"):
            retrieval = float(conf.get("retrieval_confidence", 0.0))
            coverage = float(conf.get("citation_coverage", 0.0))
            completeness = float(conf.get("answer_completeness", 0.0))
            st.markdown(
                f'<div class="muted">Passages matched the question: {retrieval:.2f}. '
                f"Claims with a source behind them: {coverage:.2f}. "
                f"How completely the answer covered the question: {completeness:.2f}.<br><br>"
                f"Answered in {elapsed:.1f}s.</div>",
                unsafe_allow_html=True,
            )
            if citations:
                supported = sum(1 for c in citations if c.get("supported"))
                st.markdown(
                    f'<div class="muted">{supported} of {len(citations)} claims checked against '
                    f"their source passage.</div>",
                    unsafe_allow_html=True,
                )
                for cit in citations:
                    flag = "supported" if cit.get("supported") else "not supported"
                    st.markdown(
                        f'<div class="muted">&middot; [{cit.get("citation_id")}] {flag}: '
                        f'"{cit.get("claim", "")}"</div>',
                        unsafe_allow_html=True,
                    )
            if len(chunks) > 1:
                st.markdown('<div class="label">Other passages it read</div>', unsafe_allow_html=True)
                for i, chunk in enumerate(chunks[1:], start=2):
                    st.markdown(source_block(chunk, i, show_text=False), unsafe_allow_html=True)
        return

    # Refusal: say plainly what happened, keep it calm, show what it did find.
    partial, body = refusal_parts(answer)
    if not chunks:
        st.markdown('<div class="label">No answer</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="refusal">Nothing in your documents matches this question.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="muted">Add the document that covers it under "Add documents" below, '
            "then ask again.</div>",
            unsafe_allow_html=True,
        )
        return

    st.markdown('<div class="label">No answer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="refusal">I could not answer this from your documents. '
        "The passages below were the closest match, and none of them covered the question.</div>",
        unsafe_allow_html=True,
    )
    if partial:
        st.markdown('<div class="label">Partial answer, not confirmed</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="answer">{partial}</div>', unsafe_allow_html=True)

    word, css = confidence_words(composite)
    st.markdown(
        f'<div class="conf-line"><span class="conf-word {css}">{word} confidence</span>'
        f'<span class="conf-note">{composite:.2f} out of 1.00, below the 0.30 it needs before '
        f"it will answer.</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="label">Closest passages</div>', unsafe_allow_html=True)
    for i, chunk in enumerate(chunks[:3], start=1):
        st.markdown(source_block(chunk, i), unsafe_allow_html=True)


# --- page ---------------------------------------------------------------

st.markdown("# Document search")
st.markdown(
    '<p class="lede">Ask a question about the documents in this workspace. The answer is written '
    "only from those passages, and it shows the one it came from. If the documents do not cover "
    "the question, it says so instead of guessing.</p>",
    unsafe_allow_html=True,
)

reachable, indexed, model_up = service_state()
if not reachable:
    st.markdown(
        '<div class="muted">The search service is not running. Start it with '
        "<code>uvicorn src.api.main:app</code>, then reload this page.</div>",
        unsafe_allow_html=True,
    )

with st.form("ask", clear_on_submit=False):
    question = st.text_input(
        "Question",
        placeholder="What do you want to know?",
        label_visibility="collapsed",
        key="question",
    )
    submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

if submitted and question.strip():
    if not reachable:
        st.markdown('<div class="muted">The search service is not running, so nothing was sent.</div>',
                    unsafe_allow_html=True)
    elif indexed == 0:
        st.markdown(
            '<div class="muted">No documents are indexed yet. Add one under "Add documents" below.</div>',
            unsafe_allow_html=True,
        )
    else:
        settings = st.session_state.get("settings", {})
        payload = {
            "question": question.strip(),
            "retrieval_mode": settings.get("mode", "hybrid"),
            "use_reranker": settings.get("reranker", True),
            "dense_weight": settings.get("dense", 0.7),
            "sparse_weight": settings.get("sparse", 0.3),
        }
        started = time.time()
        try:
            with st.spinner("Reading the documents..."):
                resp = httpx.post(f"{API_BASE}/v1/ask", json=payload, timeout=REQUEST_TIMEOUT)
            elapsed = time.time() - started
            if resp.status_code == 200:
                st.session_state["last_result"] = resp.json()
                st.session_state["last_elapsed"] = elapsed
            else:
                detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
                st.markdown(f'<div class="muted">The search service answered with an error: {detail}</div>',
                            unsafe_allow_html=True)
        except Exception as exc:  # service died mid-request
            st.markdown(
                f'<div class="muted">The request did not finish: {exc}. Is the model server running?</div>',
                unsafe_allow_html=True,
            )

if "last_result" in st.session_state:
    st.divider()
    render_result(st.session_state["last_result"], st.session_state.get("last_elapsed", 0.0))

st.divider()

# --- settings -----------------------------------------------------------
with st.expander("Search settings"):
    st.markdown(
        '<div class="muted">These change how the passages are found. The defaults are what the '
        "evaluation numbers were measured with.</div>",
        unsafe_allow_html=True,
    )
    mode = st.radio("Search", ["hybrid", "dense", "sparse"], horizontal=True, index=0,
                    format_func=lambda m: {"hybrid": "Hybrid (vectors + keywords)",
                                           "dense": "Vectors only",
                                           "sparse": "Keywords only"}[m])
    reranker = st.toggle("Second scoring pass over the top passages", value=True)
    dense_weight, sparse_weight = 0.7, 0.3
    if mode == "hybrid":
        st.markdown('<div class="muted">How much each list counts.</div>', unsafe_allow_html=True)
        dense_weight = st.slider("Vectors", 0.0, 1.0, 0.7, 0.05)
        sparse_weight = round(1.0 - dense_weight, 2)
        st.markdown(f'<div class="muted">Keywords: {sparse_weight:.2f}</div>', unsafe_allow_html=True)
    st.session_state["settings"] = {
        "mode": mode, "reranker": reranker, "dense": dense_weight, "sparse": sparse_weight,
    }

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="muted">Clearing removes every indexed document.</div>', unsafe_allow_html=True)
    confirm = st.checkbox("I want to clear the knowledge base")
    if st.button("Clear documents", disabled=not confirm):
        try:
            resp = httpx.post(f"{API_BASE}/v1/clear", timeout=60.0)
            resp.raise_for_status()
            st.session_state.pop("last_result", None)
            st.success("Knowledge base cleared.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not clear the knowledge base: {exc}")

# --- add documents ------------------------------------------------------
with st.expander("Add documents"):
    st.markdown(
        '<div class="muted">PDF, Markdown, HTML and plain text. Text is split into passages, '
        "embedded on this machine and added to both indexes.</div>",
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Choose files", type=["pdf", "md", "txt", "html", "htm"], accept_multiple_files=True,
        label_visibility="collapsed",
    )
    strategy = st.selectbox(
        "How to split the text",
        ["recursive", "fixed_size", "semantic"],
        format_func=lambda s: {"recursive": "By headings and paragraphs (recommended)",
                               "fixed_size": "Fixed length blocks",
                               "semantic": "Where the topic changes"}[s],
    )
    if uploaded:
        st.markdown(
            f'<div class="muted">{len(uploaded)} file(s): '
            + ", ".join(f.name for f in uploaded) + "</div>",
            unsafe_allow_html=True,
        )
    if st.button("Add to index", disabled=not uploaded, type="primary"):
        progress = st.progress(0.0)
        added = 0
        for i, file in enumerate(uploaded or [], start=1):
            try:
                files = {"file": (file.name, file.getvalue(), file.type or "application/octet-stream")}
                resp = httpx.post(
                    f"{API_BASE}/v1/upload",
                    files=files,
                    data={"chunking_strategy": strategy},
                    timeout=300.0,
                )
                if resp.status_code == 200:
                    added += 1
                else:
                    st.markdown(f'<div class="muted">{file.name}: {resp.text}</div>',
                                unsafe_allow_html=True)
            except Exception as exc:
                st.markdown(f'<div class="muted">{file.name}: {exc}</div>', unsafe_allow_html=True)
            progress.progress(i / max(len(uploaded), 1))
        if added:
            st.success(f"Added {added} file(s).")
            st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Or load a batch from the bundled enterprise benchmark set '
        "(Confluence, GitHub, Slack, Gmail, Jira).</div>",
        unsafe_allow_html=True,
    )
    batch = st.selectbox("Batch size", [25, 50, 100, 250], index=0)
    batch_strategy = st.selectbox(
        "Split for the batch", ["recursive", "fixed_size", "semantic"], key="batch_strategy",
        format_func=lambda s: {"recursive": "By headings and paragraphs",
                               "fixed_size": "Fixed length blocks",
                               "semantic": "Where the topic changes"}[s],
    )
    if st.button("Load batch"):
        try:
            with st.spinner(f"Loading {batch} documents..."):
                resp = httpx.post(
                    f"{API_BASE}/v1/ingest",
                    json={"max_docs": batch, "chunking_strategy": batch_strategy},
                    timeout=600.0,
                )
            if resp.status_code == 200:
                data = resp.json()
                st.success(f"Added {data.get('documents', 0)} documents as {data.get('chunks_indexed', 0)} passages.")
                st.rerun()
            else:
                st.markdown(f'<div class="muted">{resp.text}</div>', unsafe_allow_html=True)
        except Exception as exc:
            st.markdown(f'<div class="muted">{exc}</div>', unsafe_allow_html=True)

# --- documents ----------------------------------------------------------
with st.expander("Documents in the index"):
    if not reachable:
        st.markdown('<div class="muted">The search service is not running.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="muted">{indexed} passages indexed.</div>', unsafe_allow_html=True)
        try:
            resp = httpx.get(f"{API_BASE}/v1/documents", timeout=30.0)
            if resp.status_code == 200:
                docs = resp.json().get("documents", [])
                if docs:
                    st.dataframe(
                        [{"Document": d.get("title", ""), "Type": d.get("source_type", ""),
                          "Characters": d.get("char_count", 0)} for d in docs],
                        use_container_width=True, hide_index=True,
                    )
                else:
                    st.markdown('<div class="muted">No documents yet.</div>', unsafe_allow_html=True)
        except Exception as exc:
            st.markdown(f'<div class="muted">{exc}</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="muted" style="margin-top:2.5rem">Everything runs on this machine. '
    "Answers come from the model you started locally; nothing is sent to a cloud service.</div>",
    unsafe_allow_html=True,
)
