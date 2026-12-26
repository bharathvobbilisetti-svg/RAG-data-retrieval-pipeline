#!/usr/bin/env python
"""Run retrieval evaluation against a gold-set JSON file.

Examples:
    python eval.py
    python eval.py --gold data/eval/gold_set.json --top-k 5 --rerank heuristic --alpha 0.5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.config import Settings
from rag.evaluation import evaluate_retriever
from rag.gemini_client import GeminiClient
from rag.query_processor import QUERY_MODES
from rag.reranker import RERANK_MODES
from rag.retrieval import HybridRetriever
from rag.store import VectorStore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="data/eval/gold_set.json", help="Path to gold-set JSON")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--fusion", choices=["rrf", "weighted"], default=None)
    ap.add_argument("--query-mode", choices=QUERY_MODES, default=None)
    ap.add_argument("--rerank", choices=RERANK_MODES, default=None)
    ap.add_argument("--min-score", type=float, default=0.0)
    args = ap.parse_args()

    s = Settings.from_env()
    store = VectorStore(s.index_dir, s.embed_dim)
    client = GeminiClient(s)
    retriever = HybridRetriever(store, client, s)

    summary = evaluate_retriever(
        retriever,
        Path(args.gold),
        k=args.top_k,
        alpha=args.alpha,
        fusion=args.fusion,
        query_mode=args.query_mode,
        rerank_mode=args.rerank,
        min_score=args.min_score,
    )

    print(f"=== Retrieval Evaluation (k={summary.k}, cases={summary.total_cases}) ===")
    print(f"Recall@{summary.k}:      {summary.mean_recall:.4f}")
    print(f"MRR:           {summary.mrr:.4f}")
    print(f"nDCG@{summary.k}:        {summary.mean_ndcg:.4f}")
    print(f"Hit Rate:      {summary.hit_rate:.4f}")
    print(f"Fallback Acc:  {summary.fallback_accuracy:.4f}")
    print(f"Mean Latency:  {summary.mean_latency_ms:.2f} ms\n")

    for i, c in enumerate(summary.cases, 1):
        status = "PASS" if (c.hit and c.fallback_ok) else "FAIL"
        print(
            f"[{i}] {status} | Recall={c.recall_at_k:.2f} MRR={c.mrr:.2f} nDCG={c.ndcg_at_k:.2f} "
            f"| {c.latency_ms:.1f}ms | {c.query}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
