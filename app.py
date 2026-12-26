"""Streamlit front-end for the Week 02 Data Retrieval Pipeline.   Run:  streamlit run app.py"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import streamlit as st

from rag.chunking import CHUNKING_STRATEGIES
from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.query_processor import QUERY_MODES
from rag.reranker import RERANK_MODES
from rag.store import MetadataFilter, VectorStore

st.set_page_config(page_title="RAG Data Retrieval Pipeline", page_icon="🔎", layout="wide")
BASE = Settings.from_env()


@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    return VectorStore(Path(index_dir), dim)


@st.cache_resource(show_spinner=False)
def get_client(api_key: str, embed_model: str, gen_model: str, dim: int) -> GeminiClient:
    return GeminiClient(replace(BASE, api_key=api_key, embed_model=embed_model, gen_model=gen_model, embed_dim=dim))


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            page = f" · page {s['page']}" if s.get("page") else ""
            ranks = f"dense #{s['dense_rank'] or '–'} · bm25 #{s['bm25_rank'] or '–'}"
            st.markdown(f"**[{s['n']}] {s['source']}**{page} (`chunk#{s['chunk_id']}`)  \n`score {s['score']}` · {ranks}")
            st.caption(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))
            st.divider()


def render_trace(trace: dict) -> None:
    with st.expander("📊 Retrieval Trace & Telemetry"):
        st.json(trace)


ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])

try:
    store = get_store(str(BASE.index_dir), BASE.embed_dim)
except ValueError as e:
    st.error(str(e))
    st.stop()

api_key = BASE.api_key
gen_model = BASE.gen_model
client = get_client(api_key, BASE.embed_model, gen_model, BASE.embed_dim) if api_key else None

with st.sidebar:
    st.title("🔎 Retrieval Pipeline")
    if not client:
        st.warning("Set GEMINI_API_KEY in .env to ingest and chat.")

    st.subheader("📥 Ingest documents")
    files = st.file_uploader(
        "PDF, DOCX, TXT, MD",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )
    with st.expander("Ingestion & metadata"):
        strategy = st.selectbox("Chunking strategy", CHUNKING_STRATEGIES, index=CHUNKING_STRATEGIES.index(BASE.chunking_strategy))
        tenant_in = st.text_input("Tenant", "default")
        tags_in = st.text_input("Tags (comma-separated)", "")
        force = st.checkbox("Force re-ingest unchanged files", False)

    if st.button("Ingest", type="primary", disabled=not (files and client), use_container_width=True):
        cfg = replace(BASE, api_key=api_key, chunking_strategy=strategy)
        ingestor = IngestionPipeline(store, client, cfg)
        BASE.uploads_dir.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0)
        tags = [t.strip() for t in tags_in.split(",") if t.strip()]
        log = []
        for f in files:
            dest = BASE.uploads_dir / Path(f.name).name
            dest.write_bytes(f.getbuffer())
            try:
                res = ingestor.ingest_path(
                    dest,
                    force=force,
                    tenant=tenant_in or "default",
                    tags=tags,
                    progress=lambda stage, frac, n=f.name: bar.progress(min(max(frac, 0.0), 1.0), text=f"{n}: {stage}"),
                )
                log.append(f"{'✅' if res.status == 'ingested' else '⏭️'} {res.name}: {res.status} ({res.n_chunks} chunks)")
            except Exception as e:
                log.append(f"❌ {f.name}: {e}")
        ss.ingest_log = log
        ss.uploader_key += 1
        st.rerun()

    for line in ss.ingest_log:
        st.caption(line)

    st.subheader("🗂️ Indexed documents")
    stats = store.stats()
    st.caption(f"{stats['documents']} docs · {stats['chunks']} chunks · dim {stats['dim']}")
    docs = store.list_documents()
    for d in docs:
        c1, c2 = st.columns([5, 1])
        c1.markdown(
            f"**{d['name']}**  \n<small>{d['n_chunks']} chunks · tenant={d.get('tenant','default')}</small>",
            unsafe_allow_html=True,
        )
        if c2.button("🗑", key=f"del_{d['doc_id']}", help="Delete from index"):
            store.delete_document(d["name"])
            (BASE.uploads_dir / d["name"]).unlink(missing_ok=True)
            st.rerun()

    st.subheader("🔎 Retrieval pipeline")
    query_mode = st.selectbox("Query processing", QUERY_MODES, index=QUERY_MODES.index(BASE.query_mode))
    top_k = st.slider("Top-K chunks", 1, 15, BASE.top_k)
    alpha = st.slider("Dense ↔ BM25 weight", 0.0, 1.0, BASE.alpha, 0.05)
    fusion = st.selectbox("Fusion", ["rrf", "weighted"])
    rerank_mode = st.selectbox("Reranker", RERANK_MODES, index=RERANK_MODES.index(BASE.rerank_mode))
    min_score = st.slider("Min confidence score", 0.0, 0.9, float(BASE.min_score), 0.05)
    max_ctx = st.slider("Context budget (chars)", 1000, 12000, BASE.max_context_chars, 500)

    with st.expander("Metadata filters"):
        flt_types = st.multiselect("Doc types", sorted({d.get("doc_type", "") for d in docs if d.get("doc_type")}))
        flt_tenant = st.text_input("Filter tenant", "")
        flt_docs = st.multiselect("Filter documents", [d["name"] for d in docs])

    rewrite = st.checkbox("Rewrite follow-ups (+1 LLM call)", True)
    if st.button("Clear chat", use_container_width=True):
        ss.messages = []
        st.rerun()

st.header("RAG Data Retrieval Pipeline")
st.caption("Query normalization/expansion · metadata filtering · hybrid FAISS + BM25 · reranking · context assembly · trace telemetry")

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])
        if m.get("trace"):
            render_trace(m["trace"])

has_docs = stats["chunks"] > 0
if not has_docs:
    st.info("No documents indexed yet. Upload files in the sidebar or run `python ingest.py data/sample`.")

question = st.chat_input("Ask a question about your documents…", disabled=not (client and has_docs))
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            cfg = replace(BASE, api_key=api_key, gen_model=gen_model)
            rag = RAGPipeline(store, client, cfg)
            flt = MetadataFilter(
                doc_names=flt_docs,
                doc_types=flt_types,
                tenant=flt_tenant.strip() or None,
            )
            with st.spinner("Retrieving…"):
                search_q = rag.condense_question(question, history) if rewrite else question
                res = rag.retrieve_with_trace(
                    search_q,
                    top_k=top_k,
                    alpha=alpha,
                    fusion=fusion,
                    query_mode=query_mode,
                    rerank_mode=rerank_mode,
                    filters=flt if flt.is_active() else None,
                    min_score=min_score,
                    max_context_chars=max_ctx,
                )
            if search_q != question:
                st.caption(f"🔍 Searched for: *{search_q}*")
            answer = st.write_stream(rag.stream_answer(question, res, history))
            sources = res.context.citations
            trace_dict = asdict(res.trace)
            render_sources(sources)
            render_trace(trace_dict)
            ss.messages.append({"role": "assistant", "content": answer, "sources": sources, "trace": trace_dict})
        except Exception as e:
            st.error(f"Request failed: {e}")
