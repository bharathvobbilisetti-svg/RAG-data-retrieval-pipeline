#!/usr/bin/env python
"""CLI retrieval & RAG query tool.

Examples:
    python query.py "How does hybrid retrieval work?" --top-k 5 --rerank heuristic --trace
    python query.py "error E-4021" --alpha 0.2 --doc-type md --retrieve-only
    python query.py "Explain vector search" --query-mode expand --rerank llm
"""
from __future__ import annotations

import argparse
import sys

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.pipeline import RAGPipeline
from rag.query_processor import QUERY_MODES
from rag.reranker import RERANK_MODES
from rag.store import MetadataFilter, VectorStore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", help="User query")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None, help="1.0 = dense only, 0.0 = BM25 only")
    ap.add_argument("--fusion", choices=["rrf", "weighted"], default=None)
    ap.add_argument("--query-mode", choices=QUERY_MODES, default=None, help="Query processing mode")
    ap.add_argument("--rerank", choices=RERANK_MODES, default=None, help="Reranking mode")
    ap.add_argument("--doc-type", action="append", default=[], help="Filter by doc type (e.g. md, pdf)")
    ap.add_argument("--doc-name", action="append", default=[], help="Filter by document name")
    ap.add_argument("--tenant", default=None, help="Filter by tenant")
    ap.add_argument("--tag", action="append", default=[], help="Filter by tag")
    ap.add_argument("--min-score", type=float, default=None, help="Low-confidence score threshold")
    ap.add_argument("--max-context-chars", type=int, default=None, help="Context character budget")
    ap.add_argument("--trace", action="store_true", help="Print retrieval telemetry trace")
    ap.add_argument("--retrieve-only", action="store_true", help="Skip LLM answer generation")
    args = ap.parse_args()

    s = Settings.from_env()
    store = VectorStore(s.index_dir, s.embed_dim)
    if store.stats()["chunks"] == 0:
        print("Index is empty. Run: python ingest.py data/sample")
        return 1

    flt = MetadataFilter(
        doc_names=args.doc_name,
        doc_types=args.doc_type,
        tenant=args.tenant,
        tags=args.tag,
    )
    rag = RAGPipeline(store, GeminiClient(s), s)
    res = rag.retrieve_with_trace(
        args.question,
        top_k=args.top_k,
        alpha=args.alpha,
        fusion=args.fusion,
        query_mode=args.query_mode,
        rerank_mode=args.rerank,
        filters=flt if flt.is_active() else None,
        min_score=args.min_score,
        max_context_chars=args.max_context_chars,
    )

    if not args.retrieve_only:
        print("\n--- Answer ---")
        for chunk in rag.stream_answer(args.question, res):
            print(chunk, end="", flush=True)
        print()

    print("\n--- Sources ---")
    if not res.hits:
        print(f"(no hits: {res.trace.empty_reason})")
    for c in res.context.citations:
        page = f" p.{c['page']}" if c.get("page") else ""
        print(
            f"[{c['n']}] {c['source']}{page} (chunk#{c['chunk_id']})  "
            f"score={c['score']}  dense#{c['dense_rank']}  bm25#{c['bm25_rank']}  rerank={c['rerank_score']}"
        )
        print("   ", c["text"][:200].replace("\n", " ") + ("..." if len(c["text"]) > 200 else ""))

    if args.trace:
        print("\n--- Retrieval Trace ---")
        print(res.trace.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
