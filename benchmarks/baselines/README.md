# Retrieval Baselines (MuSiQue-Full Open-Corpus)

Each subfolder contains the standalone runner for one baseline evaluated against **FlatDAG-RAG v3.2** on the exact same MuSiQue-Full Open-Corpus (`10,347` passages, `800 Answerable + 200 Unanswerable`, `seed=42`).

| Folder | Runner Script | Method | Saved Results |
| :--- | :--- | :--- | :--- |
| `bm25/` | `run_bm25.py` | Sparse lexical BM25 | `benchmarks/baselines/bm25/retrieval_musique.json` |
| `naive_dense_bge/` | `run_naive_dense.py` | Single-shot dense (`BAAI/bge-base-en-v1.5`) | `benchmarks/baselines/naive_dense_bge/retrieval_musique.json` |
| `hybrid_dense_bm25/` | `run_hybrid.py` | Single-shot `0.70 Dense + 0.30 BM25` | `benchmarks/baselines/hybrid_dense_bm25/retrieval_musique.json` |
| `dense_plus_ce/` | `run_dense_ce.py` | `BGE-base` Top-32 → `BAAI/bge-reranker-base` | `benchmarks/baselines/dense_plus_ce/retrieval_musique.json` |
| `hybrid_plus_ce/` | `run_hybrid_ce.py` | Hybrid Top-32 → `BAAI/bge-reranker-base` | `benchmarks/baselines/hybrid_plus_ce/retrieval_musique.json` |
| `linearrag/` | `run_linearrag.py` | Official LinearRAG (`all-mpnet-base-v2` + `en_core_web_trf`) | `benchmarks/baselines/linearrag/` |
| `g3rag/` | `run_g3rag.py` | Official **G³RAG** (arXiv 2026, cloned `deeplearning-LI/G3RAG`, `β=0.7, k=10, s=2`) | `benchmarks/baselines/g3rag/` |

## Usage (on Kaggle GPU with cached Stage 1+2 index)
```bash
python baselines/bm25/run_bm25.py --index /kaggle/input/notebooks/hongtrnghiu/biorag-stage1-indexing-musique/biorag_musique_index.pt
python baselines/naive_dense_bge/run_naive_dense.py --index /kaggle/input/notebooks/hongtrnghiu/biorag-stage1-indexing-musique/biorag_musique_index.pt
python baselines/hybrid_dense_bm25/run_hybrid.py --index /kaggle/input/notebooks/hongtrnghiu/biorag-stage1-indexing-musique/biorag_musique_index.pt
python baselines/dense_plus_ce/run_dense_ce.py --index /kaggle/input/notebooks/hongtrnghiu/biorag-stage1-indexing-musique/biorag_musique_index.pt
python baselines/hybrid_plus_ce/run_hybrid_ce.py --index /kaggle/input/notebooks/hongtrnghiu/biorag-stage1-indexing-musique/biorag_musique_index.pt
python baselines/linearrag/run_linearrag.py --out benchmarks/baselines/linearrag/retrieval_musique.json
```
