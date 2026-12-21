# FlatDAG-RAG: Graph-Free Query-Side DAG Retrieval for Multi-Hop QA

**FlatDAG-RAG** is a modular, **5-stage, graph-free, cluster-free, zero-wordlist** multi-hop Retrieval-Augmented Generation architecture designed for 2-hop, 3-hop, and 4-hop open-corpus question answering.

- **Zero-LLM-Token Offline Indexing (`73.0–104.5 s` on Tesla T4 — `>100×` faster than OpenIE Graph-RAG baselines):** No corpus-side knowledge graph, no OpenIE LLM calls, no K-Means clustering, and no PPR matrices — only dense passage/sentence embeddings (`BAAI/bge-base-en-v1.5`), stopword-free Okapi BM25, and title lookup.
- **Query-Side Multi-Hop DAG Decomposition:** Decomposes complex questions into topological `[SLOT_k]` sub-question DAGs using either a zero-shot few-shot LLM (`LLMQuestionDecomposer`) or a lightweight fine-tuned 780M seq2seq planner (`FlanT5QuestionDecomposer`).
- **Strictly 1-DAG-Node-Per-Cycle Flat Hybrid Retrieval + Beam-2 Extractive Span Binding:** Resolves one DAG node per retrieval cycle using `0.70 · Dense + 0.30 · BM25`, corpus-IDF-weighted span overlap, and `deepset/roberta-base-squad2` Beam-2 span binding.
- **Strong 3-Benchmark Gains:** Across **MuSiQue-Full**, **2WikiMultiHopQA**, and **HotpotQA** (1,000 queries each), **FlatDAG-RAG (0-CE)** reaches **`66.03%` Macro All@5** (`+8.70%` over Official HippoRAG 2, `+12.36%` over Official GFM-RAG, `+17.08%` over Official LinearRAG), and **FlatDAG-RAG (+CA1-CE)** reaches **`69.78%` Macro All@5 / `85.04%` Macro Recall@5**.

---

## 1. 5-Stage Architecture (`FlatDAG/`)

| Stage | Module | Role |
| :---: | :--- | :--- |
| **1** | [`FlatDAG/stage1_indexing.py`](./FlatDAG/stage1_indexing.py) | Flat hybrid indexing (`FlatPassageIndexer`): `BAAI/bge-base-en-v1.5` passage & sentence embeddings, stopword-free Okapi BM25, and title-only lookup (zero graph, zero clustering). |
| **2** | [`FlatDAG/stage2_decompose.py`](./FlatDAG/stage2_decompose.py) | Query-side DAG decomposition (`DAGPlan` / `DAGSubGoal`) via `LLMQuestionDecomposer` (zero-shot `Qwen2.5-7B/14B-Instruct`) or `FlanT5QuestionDecomposer` (fine-tuned `google/flan-t5-large`), with JSON plan caching. |
| **3** | [`FlatDAG/stage3_retrieve.py`](./FlatDAG/stage3_retrieve.py) | Strictly 1-DAG-node-per-cycle flat hybrid retrieval (`0-CE`): `0.70 · Dense + 0.30 · BM25`, sentence MaxSim, corpus-IDF-weighted span overlap, Beam-2 `deepset/roberta-base-squad2` span binding, and `Max + 0.24 · Sec` cycle merging. |
| **4** | [`FlatDAG/stage4_rerank.py`](./FlatDAG/stage4_rerank.py) | All-subgoal Cross-Encoder reranking (`BAAI/bge-reranker-base`, `max_length=256`) + bridge-aware Top-5/Top-20 selection and unified retrieval metrics (`R@2`, `R@5`, `R@20`, `All@5`, `All@20`, `MRR`, `nDCG@5`, `Support F1@5`). |
| **5** | [`FlatDAG/stage5_llm_judge.py`](./FlatDAG/stage5_llm_judge.py) | Batched CoT LLM Reader & Semantic Equivalence Judge (`EM`, `Token F1`, `Contain-Acc`, `LLM-Acc`, `Unanswerable Abstention`) + Top-20 retrieval cache I/O. |
| **Core** | [`FlatDAG/pipeline.py`](./FlatDAG/pipeline.py), [`FlatDAG/types.py`](./FlatDAG/types.py) | Unified `FlatDAGPipeline` (`FlatDAGProMax`) orchestrator, `.pt` index save/load, and hardware-agnostic encoders (`CUDA FP16` / `CPU` / `TPU XLA`). |

---

## 2. Main 3-Benchmark Retrieval Results

Evaluated under a unified open-corpus protocol (`seed = 42`, see [`benchmarks/baseline_evaluation_protocol.md`](./benchmarks/baseline_evaluation_protocol.md)) on:
- **MuSiQue-Full:** 1,000 queries (800 Answerable [267 2-hop, 266 3-hop, 267 4-hop] + 200 Unanswerable), `10,347` passages.
- **2WikiMultiHopQA:** 1,000 stratified queries (4 types), `6,403` passages.
- **HotpotQA:** 1,000 stratified queries (500 bridge, 500 comparison), `9,603` passages.

### Table 1: 3-Benchmark Open-Corpus Summary (**Bold** = best, <u>underlined</u> = second-best)

| Method | MuSiQue All@5 | MuSiQue R@5 | 2Wiki All@5 | 2Wiki R@5 | Hotpot All@5 | Hotpot R@5 | Macro All@5 | Macro R@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Unstructured Retrieval (0-CE)* | | | | | | | | |
| BM25 (Sparse) | 8.50% | 43.88% | 36.20% | 59.35% | 61.20% | 76.25% | 35.30% | 59.83% |
| Naive Dense (`BGE-base`) | 13.38% | 48.01% | 43.10% | 68.78% | 83.10% | 91.20% | 46.53% | 69.33% |
| Hybrid (`0.70 Dense + 0.30 BM25`) | 14.50% | 52.15% | 43.60% | 68.72% | 83.30% | 91.35% | 47.13% | 70.74% |
| *Unstructured + Cross-Encoder (+CE)* | | | | | | | | |
| Dense + CE (`bge-reranker-base`) | 16.50% | 51.75% | 43.90% | 69.65% | 88.60% | 93.80% | 49.67% | 71.73% |
| Hybrid + CE (`bge-reranker-base`) | 16.12% | 52.52% | 43.30% | 69.32% | <u>90.30%</u> | <u>94.85%</u> | 49.91% | 72.23% |
| *Graph-RAG Baselines (Official Code)* | | | | | | | | |
| G³RAG (Pure, `β=0.7`) | 7.12% | 36.76% | 30.80% | 47.30% | 64.50% | 74.80% | 34.14% | 52.95% |
| G³RAG (+CE Seed) | 8.62% | 41.38% | 32.60% | 50.10% | 74.90% | 82.95% | 38.71% | 58.14% |
| Official LinearRAG (`mpnet + trf`) | 17.25% | 48.03% | 61.30% | 78.60% | 68.30% | 81.95% | 48.95% | 69.53% |
| Official GFM-RAG (`GFM-RAG-8M`) | 16.50% | 44.56% | 67.00% | 83.85% | 77.50% | 85.85% | 53.67% | 71.42% |
| Official HippoRAG 2 (`BGE + Qwen7B`) | 22.50% | 52.34% | 64.60% | 84.95% | 84.90% | 91.80% | 57.33% | 76.36% |
| *Ours — Graph-Free Query-Side DAG* | | | | | | | | |
| **FlatDAG-RAG (0-CE)** | <u>37.88%</u> | **68.51%** | <u>71.60%</u> | <u>86.83%</u> | 88.60% | 93.85% | <u>66.03%</u> | <u>83.06%</u> |
| **FlatDAG-RAG (+CA1-CE)** | **38.75%** | **68.51%** | **76.50%** | **89.75%** | **94.10%** | **96.85%** | **69.78%** | **85.04%** |

### Offline Indexing Cost Comparison (Tesla T4)

| Method | MuSiQue (`10,347` docs) | 2Wiki (`6,403` docs) | HotpotQA (`9,603` docs) |
| :--- | :---: | :---: | :---: |
| Official HippoRAG 2 (OpenIE + KG) | 11,221.8 s | ~17,007.0 s | 11,239.2 s |
| Official GFM-RAG 8M (OpenIE + KG + PyG) | 10,804.4 s | 9,545.5 s | 13,710.4 s |
| Official LinearRAG (`mpnet + spaCy trf`) | 608.2 s | 279.9 s | 413.7 s |
| **FlatDAG-RAG (Graph-Free Flat Index)** | **96.8 s** | **73.0 s** | **104.5 s** |

---

## 3. Repository Layout

```text
├── FlatDAG/                              # Clean 5-stage graph-free FlatDAG-RAG package
│   ├── stage1_indexing.py               # Stage 1: FlatPassageIndexer (dense + BM25 + title lookup)
│   ├── stage2_decompose.py              # Stage 2: LLMQuestionDecomposer & FlanT5QuestionDecomposer
│   ├── stage3_retrieve.py               # Stage 3: Strictly 1-node/cycle retrieval + Beam-2 span binder
│   ├── stage4_rerank.py                 # Stage 4: Cross-Encoder reranking + unified metrics
│   ├── stage5_llm_judge.py              # Stage 5: CoT Reader & Semantic Judge + Top-20 cache I/O
│   ├── pipeline.py                      # FlatDAGPipeline / FlatDAGProMax orchestrator
│   └── types.py                         # Dataclasses & hardware-agnostic encoders
├── benchmarks/
│   ├── dashboard/result_table.html      # Interactive research-paper dashboard (booktabs tables & charts)
│   ├── baseline_evaluation_protocol.md  # Official-code, unified backbone & latency protocol
│   ├── flatdag/                         # Stage-organized FlatDAG-RAG & ablation JSON results
│   └── baselines/                       # Official cloned code + saved results per baseline
│       ├── bm25/ | naive_dense_bge/ | hybrid_dense_bm25/ | dense_plus_ce/ | hybrid_plus_ce/
│       ├── g3rag/                       # Official deeplearning-LI/G3RAG
│       ├── linearrag/                   # Official DEEP-PolyU/LinearRAG
│       ├── hipporag2/                   # Official OSU-NLP-Group/HippoRAG (3/3 complete)
│       └── gfm_rag/                     # Official RManLuo/gfm-rag v2.0.0 (3/3 complete)
├── colab/                               # Google Colab GPU runner notebook & setup guide
├── papers/                              # 8 surveyed SOTA non-agentic RAG papers + audit report
├── kaggle_reuse_guide.md                # Reusable Kaggle kernel slugs & mount snippets
└── requirements.txt
```

---

## 4. Quickstart

### Installation
```bash
git clone https://github.com/VicePlr/FlatDAG-RAG.git
cd FlatDAG-RAG
pip install -r requirements.txt
```

### Interactive Benchmark Dashboard
Open [`benchmarks/dashboard/result_table.html`](./benchmarks/dashboard/result_table.html) directly in any browser (self-contained HTML with research-paper `booktabs` tables, **bold** best / <u>underlined</u> second-best highlighting, benchmark switcher, optional reference-delta view, all 7 ablation studies, and Per-Hop Rank Box Plots).

### Google Colab GPU Runner
Open [`colab/FlatDAG_Colab_Runner.ipynb`](./colab/FlatDAG_Colab_Runner.ipynb) directly in Google Colab:
- https://colab.research.google.com/github/VicePlr/FlatDAG-RAG/blob/main/colab/FlatDAG_Colab_Runner.ipynb

### Minimal Python Usage
```python
import numpy as np
import torch
from FlatDAG import (
    FlatDAGPipeline,
    NeuralSpanBinderBeam2,
    StaticShapeBiEncoder,
    StaticShapeCrossEncoder,
    load_decomposed_plans,
    load_musique_subset,
    split_passage_sentences,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
examples, corpus = load_musique_subset({}, max_samples=1000, unanswerable_ratio=0.20, seed=42)

bi = StaticShapeBiEncoder("BAAI/bge-base-en-v1.5", nn_device=device, nn_dtype=torch.float16, use_xla=False)
doc_embs = bi.encode([f"{p.title}: {p.text}" for p in corpus], batch_size=128, max_length=256)
passage_sents = [split_passage_sentences(p.text, p.title) for p in corpus]
all_sents, sent_spans = [], []
for s_list in passage_sents:
    st = len(all_sents)
    all_sents.extend(s_list)
    sent_spans.append((st, len(all_sents)))
sent_embs = bi.encode(all_sents, batch_size=256, max_length=128).astype(np.float16)

eng = FlatDAGPipeline(device=device, strict_one_node_per_cycle=True, w_dense=0.70, w_sparse=0.30)
eng.index_corpus(corpus, doc_embs, sent_embs, sent_spans, passage_sentences=passage_sents)

q_embs = bi.encode([ex.question for ex in examples], batch_size=128, max_length=128)
plans = load_decomposed_plans("musique_stage2_decomposed_dags.json")
binder = NeuralSpanBinderBeam2(nn_device=device, nn_dtype=torch.float16, use_xla=False)
traces_0ce = eng.retrieve_batch(examples, q_embs, embedder=bi, span_binder=binder, precomputed_plans=plans)

ce = StaticShapeCrossEncoder("BAAI/bge-reranker-base", max_length=256, nn_device=device, nn_dtype=torch.float16, use_xla=False)
traces_ce = eng.rerank_with_cross_encoder(ce, examples, traces_0ce, {}, top_k_eval=20)
```
