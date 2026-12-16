# FlatDAG-RAG: 6-Stage Modular Multi-Hop RAG

**FlatDAG-RAG** is a modular, 6-stage multi-hop Retrieval-Augmented Generation architecture designed for complex 2-hop, 3-hop, and 4-hop questions over open-domain corpora.

- **Zero-LLM-Token Offline Indexing (`98.4s` on Tesla T4 for `10,347` passages — `6.18×` faster than LinearRAG's `608.2s`)** with `1.57s` cached `.pt` reload.
- **Zero-Regex Few-Shot LLM DAG Decomposition (`Qwen/Qwen2.5-14B-Instruct`)** that decomposes nested and branching multi-hop questions into a multi-layer dependency DAG with `[SLOT_k]` placeholders — achieving **90–99%** of the Oracle-DAG upper bound without any dev-set regex heuristics.
- **Subquery-Only Iterative Retrieval + Bipartite Entity↔Passage PPR + Beam-2 Span Binding (`roberta-base-squad2`)** with Gram-Schmidt residualization (no gist penalty, no heuristic boost/penalty).
- **Multi-Subquery Cross-Encoder Reranking (`BAAI/bge-reranker-base`)** + **Stage 6 LLM Reader & Judge (`Qwen/Qwen2.5-14B-Instruct`, brief CoT, Top-5 passages)**.

---

## 1. 6-Stage Architecture (`FlatDAG/`)

| Stage | Module | Role |
| :---: | :--- | :--- |
| **1** | [`FlatDAG/stage1_indexing.py`](./FlatDAG/stage1_indexing.py) | Encodes passages & sentences (`BAAI/bge-base-en-v1.5`), extracts entities, builds the sparse BM25 matrix and bipartite Entity↔Passage graph (`GraphPassageIndexer`). |
| **2** | [`FlatDAG/stage2_clustering.py`](./FlatDAG/stage2_clustering.py) | Spherical K-Means macro-context clustering (`36` clusters, `MacroContextClusterer`). |
| **3** | [`FlatDAG/stage3_decompose.py`](./FlatDAG/stage3_decompose.py) | Zero-regex few-shot **`Qwen/Qwen2.5-14B-Instruct`** DAG decomposer (`LLMQuestionDecomposer`) with exact prompt/completion token tracking and JSON caching (`save_decomposed_plans` / `load_decomposed_plans`). |
| **4** | [`FlatDAG/stage4_retrieve_cycle.py`](./FlatDAG/stage4_retrieve_cycle.py) | Iterative DAG-scheduled retrieval (`0-CE`): hybrid passage + sentence MaxSim + BM25, 6-step bipartite PPR, Beam-2 `deepset/roberta-base-squad2` span binding, Gram-Schmidt residualization, and `Max + 0.24·Sec` cycle merging. |
| **5** | [`FlatDAG/stage5_rerank.py`](./FlatDAG/stage5_rerank.py) | Cross-Encoder reranking (`BAAI/bge-reranker-base`) over the Stage 4 candidate pool and all resolved DAG subqueries, with bridge-aware diverse selection and full retrieval metrics (`R@2`, `R@5`, `R@20`, `All@5`, `All@20`, `MRR`, `nDCG@5`, `Support F1@5`). |
| **6** | [`FlatDAG/stage6_llm_judge.py`](./FlatDAG/stage6_llm_judge.py) | Batched **`Qwen/Qwen2.5-14B-Instruct`** (4-bit NF4, brief 1–3 sentence CoT, Top-5 passages) Reader & Semantic Equivalence Judge (`EM`, `Token F1`, `Contain-Acc`, `LLM-Acc`, `Unanswerable Abstention`), with reusable Top-20 retrieval cache I/O. |
| **Core** | [`FlatDAG/pipeline.py`](./FlatDAG/pipeline.py), [`FlatDAG/types.py`](./FlatDAG/types.py) | Unified `FlatDAGPipeline` entrypoint, `.pt` index save/load, and hardware-agnostic encoders (`CUDA FP16` / `CPU` / `TPU XLA`). |

---

## 2. Benchmark Results (MuSiQue-Full Open-Corpus)

Evaluated on **MuSiQue-Full Open-Corpus** (`seed = 42`, **`10,347` unique passages**, **`800` Answerable** [`267` 2-hop, `266` 3-hop, `267` 4-hop] + **`200` Unanswerable**). All baselines follow [`benchmarks/baseline_evaluation_protocol.md`](./benchmarks/baseline_evaluation_protocol.md).

### Head-to-Head Comparison (Paper-Standard SOTA Metrics)

| System | R@2 | R@5 | R@20 | All@5 | All@20 | MRR | nDCG@5 | EM | F1 | LLM-Acc | Index (s) ↓ | Online Retr. (ms/q) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| G³RAG (Pure Diffusion, `β=0.7, s=2`) | 35.09% | 36.76% | 42.36% | 7.12% | 12.75% | 70.83% | 42.68% | — | — | — | 35.7 | 18.8 |
| BM25 (Sparse Lexical) | 32.94% | 43.88% | 57.49% | 8.50% | 20.50% | 75.32% | 47.20% | — | — | — | **1.3** | **0.7** |
| G³RAG (+CE Seed Filter) | 39.81% | 41.38% | 47.36% | 8.62% | 14.88% | 80.30% | 48.82% | — | — | — | 35.7 | 51.7 |
| Naive Dense RAG (`BGE-base`) | 37.94% | 48.01% | 64.74% | 13.38% | 30.00% | 74.78% | 49.69% | — | — | — | 35.1 | 0.9 |
| Hybrid RAG (`0.70 Dense + 0.30 BM25`) | 40.31% | 52.15% | 66.68% | 14.50% | 30.88% | 83.83% | 55.74% | — | — | — | 36.4 | 1.7 |
| Hybrid + Cross-Encoder (Single-Shot) | 40.31% | 52.52% | 66.75% | 16.12% | 31.37% | 84.27% | 56.53% | — | — | — | 36.4 | 107.4 |
| Dense + Cross-Encoder (Single-Shot) | 40.25% | 51.75% | 65.62% | 16.50% | 30.88% | 82.92% | 55.54% | — | — | — | 35.1 | 107.9 |
| Official LinearRAG (`mpnet + trf`) | 32.91% | 50.69% | 67.50% | 17.25% | 34.38% | 74.66% | 52.89% | 12.38% | 16.04% | 17.75% | 608.2 | — |
| **FlatDAG-RAG LLM-DAG (`0-CE`) (`-ours`)** | **45.55%** | **62.44%** | **82.30%** | **30.75%** | **58.75%** | **84.72%** | **63.52%** | — | — | — | **98.4** | — |
| **Full FlatDAG-RAG (`+CA1-CE`) (`-ours`)** | **49.75%** | **67.36%** | **83.44%** | **35.25%** | **59.88%** | **87.28%** | **68.30%** | **20.75%** | **26.92%** | **30.38%** | **98.4** | — |
| Oracle-DAG Upper Bound (`+CA1-CE`) | 51.89% | 70.11% | 84.65% | 39.00% | 62.88% | 90.02% | 71.55% | 20.88% | 27.39% | 30.63% | 98.4 | — |

> *Note:* `Online Retr. (ms/q)` measures **online retrieval + reranking latency only** (including live query encoding, **excluding** Stage 6 `Qwen/Qwen2.5-14B-Instruct` answer generation — matching the SOTA paper standard). Pipelines that used cached online stages (query NER / Stage 3 decomposition) are left blank (`—`).

### Key Findings
- **`2.04×` Official LinearRAG on `All@5` & `1.71×` on Stage 6 `LLM-Acc`:** Full FlatDAG-RAG achieves `35.25% All@5` (vs. `17.25%`) and `30.38% LLM-Acc Answerable` (vs. `17.75%`), with `35.70% LLM-Acc All` and `36.60% QA Abstention F1`.
- **99.2% of Oracle-DAG End-to-End QA Ceiling:** Zero-regex `Qwen2.5-14B` DAG decomposition reaches `90.4%` of Oracle `All@5` (`35.25%` vs. `39.00%`), `95.2%` of Oracle `All@20` (`59.88%` vs. `62.88%`), and `99.2%` of Oracle Stage 6 `LLM-Acc` (`30.38%` vs. `30.63%`).
- **Per-Hop Rank Compression (`10,347` passages):** Pulls **Hop-2** median rank from `28` (Raw Dense) → **`4`** (`7×` closer), **Hop-3** from `19` → **`8`**, and **Hop-4** from `43` → **`16`** (matching Oracle-DAG's exact Hop-4 Top-5/Top-20 hit rates of `28.35% / 56.19%`).
- **Cycle-Merge Ablation:** `Max + 0.24·Sec + Diverse Select` (`35.25% +CE All@5`) and zero-hyperparameter `Round-Robin` (`35.25%`) significantly outperform `Score Sum` (`33.75%`) and standard `RRF (k=60)` (`28.88%`), because multi-hop cycles target *disjoint* gold passages rather than consensus duplicates.

---

## 3. Repository Layout

```text
├── FlatDAG/                              # 6-stage modular FlatDAG-RAG package
│   ├── stage1_indexing.py               # Stage 1: embeddings, BM25, Entity↔Passage graph
│   ├── stage2_clustering.py             # Stage 2: spherical K-Means clustering
│   ├── stage3_decompose.py              # Stage 3: zero-regex few-shot LLM DAG decomposer
│   ├── stage4_retrieve_cycle.py         # Stage 4: iterative DAG retrieval + PPR + span binding
│   ├── stage5_rerank.py                 # Stage 5: Cross-Encoder reranking + retrieval metrics
│   ├── stage6_llm_judge.py              # Stage 6: Qwen2.5-14B CoT Reader & Judge + cache I/O
│   ├── pipeline.py                      # FlatDAGPipeline orchestrator + .pt index save/load
│   └── types.py                         # Dataclasses & hardware-agnostic encoders
├── benchmarks/
│   ├── dashboard/result_table.html      # Interactive 7-tab dark Chart.js benchmark dashboard
│   ├── baseline_evaluation_protocol.md  # Mandatory official-code, backbone & timing rules
│   ├── biorag/                          # Stage-organized FlatDAG-RAG JSON results (stage1..stage6)
│   └── baselines/                       # One folder per baseline with {src/, results/}
│       ├── bm25/
│       ├── naive_dense_bge/
│       ├── hybrid_dense_bm25/
│       ├── dense_plus_ce/
│       ├── hybrid_plus_ce/
│       ├── g3rag/                       # Includes cloned deeplearning-LI/G3RAG
│       └── linearrag/                   # Includes official DEEP-PolyU/LinearRAG
├── papers/
│   ├── sota_rag_eval_survey.md          # Audit of 8 verified-code SOTA non-agentic RAG papers
│   └── *.pdf                            # Local copies of all 8 surveyed papers
├── experiments/                         # Additional Stage 3 decomposer experiments
├── scripts/                             # Training scripts (e.g. Flan-T5 decomposer)
├── kaggle_reuse_guide.md                # Reusable Kaggle kernel links, slugs & mount snippets
└── requirements.txt
```

---

## 4. Quickstart

### Installation
```bash
git clone https://github.com/VicePlr/bio-rag-slop.git
cd bio-rag-slop
pip install -r requirements.txt
```

### Interactive Benchmark Dashboard
Open [`benchmarks/dashboard/result_table.html`](./benchmarks/dashboard/result_table.html) directly in any browser (self-contained HTML with sortable Overview table, `Compare vs:` delta selector, per-stage charts, Cycle-Merge & Penalty sweeps, Stage 6 QA analysis, and Per-Hop Rank Box Plots).

### Reusing Cached Kaggle Artifacts
See [`kaggle_reuse_guide.md`](./kaggle_reuse_guide.md) for direct links and `kernel_sources` snippets to mount the cached Stage 1+2 index (`biorag_musique_index.pt`), Stage 3 LLM-DAGs (`musique_stage3_decomposed_dags.json`), and Top-20 retrieval caches without recomputing.

### Minimal Python Usage
```python
from FlatDAG-RAG import (
    FlatDAGPipeline,
    NeuralSpanBinderBeam2,
    StaticShapeBiEncoder,
    StaticShapeCrossEncoder,
    detect_accelerators,
    load_decomposed_plans,
)

nn_device, nn_dtype, use_xla, graph_device, _ = detect_accelerators()
eng = FlatDAGPipeline(
    device=graph_device,
    enable_v32_4hop_dag=True,
    pure_subquery_only=True,
    enable_penalty=False,
    enable_boost=False,
    enable_trap_penalty=False,
)
loaded = eng.load_index("biorag_musique_index.pt")
plans = load_decomposed_plans("musique_stage3_decomposed_dags.json")

embedder = StaticShapeBiEncoder("BAAI/bge-base-en-v1.5", nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)
binder = NeuralSpanBinderBeam2("deepset/roberta-base-squad2", nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)
traces_0ce = eng.retrieve_batch(loaded["examples"], loaded["q_embs"], embedder=embedder, span_binder=binder, precomputed_plans=plans)

ce = StaticShapeCrossEncoder("BAAI/bge-reranker-base", max_length=256, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)
traces_ce = eng.rerank_with_cross_encoder(ce, loaded["examples"], traces_0ce, {}, top_k_eval=20)
```
