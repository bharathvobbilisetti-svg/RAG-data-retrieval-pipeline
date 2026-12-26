# RAG Data Retrieval Pipeline (Week 02)

Complete local-first **Data Retrieval Pipeline** built on Gemini embeddings, FAISS, SQLite, and BM25.

## Pipeline Stages

1. **Query Processing & Normalization** ([rag/query_processor.py](rag/query_processor.py))
   - Unicode NFKC normalization, smart-quote/dash cleanup, whitespace trimming.
   - Optional query expansion (`--query-mode expand`), HyDE (`--query-mode hyde`), and follow-up rewriting.
2. **Metadata Filtering & Scoping** ([rag/store.py](rag/store.py))
   - Pre-filters candidate chunks by `doc_name`, `doc_type`, `tenant`, `source`, `tags`, `page_min`/`page_max`, and `date_from`/`date_to`.
3. **Dense + Lexical Hybrid Retrieval** ([rag/retrieval.py](rag/retrieval.py))
   - Dense cosine search via FAISS (`IndexIDMap2` + `IndexFlatIP`) + sparse BM25 (`rank-bm25`), merged with **RRF** or **weighted min-max fusion**.
4. **Re-ranking** ([rag/reranker.py](rag/reranker.py))
   - `heuristic`: fast deterministic reranker combining fusion score, query-term coverage, heading match, and exact-phrase bonus.
   - `llm`: Gemini 0–10 batch relevance scoring with automatic fallback to `heuristic`.
5. **Context Assembly** ([rag/context_assembler.py](rag/context_assembler.py))
   - Deduplicates overlapping/near-duplicate chunks (Jaccard similarity + substring check), enforces character/token budgets, and formats numbered citations (`[1] source (page X) [chunk#id]`).
6. **Observability & Evaluation** ([rag/evaluation.py](rag/evaluation.py), [eval.py](eval.py))
   - Logs per-stage latency (`query_ms`, `filter_ms`, `dense_ms`, `bm25_ms`, `fusion_ms`, `rerank_ms`, `assembly_ms`, `total_ms`), candidate counts, chunk IDs, and low-confidence fallbacks to `data/logs/retrieval_traces.jsonl`.
   - Evaluates against a gold set (`data/eval/gold_set.json`) using **Recall@k**, **MRR**, **nDCG@k**, **Hit Rate**, and **Fallback Accuracy**.

## Quick Start

```powershell
# Run offline tests (no API key needed)
python tests/test_offline.py

# Ingest sample docs with metadata
python ingest.py data/sample --strategy recursive --tenant team-a --tags rag,docs

# Run retrieval with trace telemetry
python query.py "How does hybrid retrieval work?" --rerank heuristic --trace --retrieve-only

# Run gold-set evaluation
python eval.py --top-k 5 --rerank heuristic

# Launch Streamlit UI
streamlit run app.py
```
