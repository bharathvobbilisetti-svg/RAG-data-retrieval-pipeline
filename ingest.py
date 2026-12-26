#!/usr/bin/env python
"""CLI ingestion with chunking strategies and metadata tagging.

Examples:
    python ingest.py data/sample --strategy recursive --tenant team-a --tags rag,docs
    python ingest.py --list
    python ingest.py --delete rag_overview.md
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from rag.chunking import CHUNKING_STRATEGIES
from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline
from rag.store import VectorStore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Files or folders to ingest")
    ap.add_argument("--force", action="store_true", help="Re-ingest unchanged files")
    ap.add_argument("--list", action="store_true", help="List indexed documents")
    ap.add_argument("--delete", metavar="NAME", help="Delete a document by name")
    ap.add_argument("--strategy", choices=CHUNKING_STRATEGIES, help="Chunking strategy")
    ap.add_argument("--chunk-size", type=int, help="Target chunk size in chars (fixed / recursive)")
    ap.add_argument("--chunk-overlap", type=int, help="Chunk overlap in chars (fixed / recursive)")
    ap.add_argument("--tenant", default="default", help="Tenant / workspace scope for metadata filtering")
    ap.add_argument("--source", default=None, help="Optional source label")
    ap.add_argument("--tags", default="", help="Comma-separated metadata tags")
    args = ap.parse_args()

    s = Settings.from_env()
    store = VectorStore(s.index_dir, s.embed_dim)

    if args.list:
        for d in store.list_documents():
            print(
                f"{d['name']:40s} [{d.get('doc_type','') or '-':4s}] tenant={d.get('tenant','default'):10s} "
                f"{d['n_chunks']:4d} chunks  tags={d.get('tags','')}"
            )
        print(store.stats())
        return 0

    if args.delete:
        print("Deleted." if store.delete_document(args.delete) else "Not found.")
        return 0

    if not args.paths:
        ap.print_help()
        return 1

    overrides = {}
    if args.strategy is not None:
        overrides["chunking_strategy"] = args.strategy
    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    if overrides:
        s = replace(s, **overrides)

    files: list[Path] = []
    for p in map(Path, args.paths):
        if p.is_dir():
            files += [f for f in sorted(p.rglob("*")) if f.suffix.lower() in SUPPORTED_EXTENSIONS]
        elif p.exists():
            files.append(p)
        else:
            print(f"! not found: {p}")

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    pipeline = IngestionPipeline(store, GeminiClient(s), s)
    for f in files:
        print(f"-> {f}")
        try:
            res = pipeline.ingest_path(f, force=args.force, tenant=args.tenant, source=args.source, tags=tags)
            print(f"   {res.status}: {res.n_chunks} chunks")
        except Exception as e:
            print(f"   ERROR: {e}")

    print(store.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
