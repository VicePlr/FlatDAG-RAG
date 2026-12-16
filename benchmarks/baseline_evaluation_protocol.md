# Baseline Evaluation Protocol & Implementation Rules

This guide defines the mandatory standards for adding, running, and comparing any baseline against **FlatDAG-RAG** in this repository.

---

## 1. Strict Official-Code Rule
- **Clone the authors' official repository** into `benchmarks/baselines/<baseline_name>/src/<OfficialRepo>/` (remove nested `.git/` so it stays cleanly tracked without submodule breakage).
- **Use the paper's exact algorithm and MuSiQue hyperparameters** (e.g., G³RAG: `β = 0.7`, `k = 10`, `s = 2`, `sim_min = 0.1`, `sim_max = 0.7`; LinearRAG: `max_iterations = 3`, `iteration_threshold = 0.4`, `damping = 0.5`, `passage_node_weight = 0.05`).
- Only optimize pure engineering bottlenecks (e.g., replacing an `O(n²)` Python loop with mathematically identical vectorized PyTorch/NumPy) — **never** alter the paper's scoring formulas or skip core stages.

---

## 2. Unified Backbone & Dataset Rule (Apples-to-Apples Fairness)
Every baseline must be evaluated on the **exact same dataset, corpus, and neural backbones**:

| Component | Standardized Backbone / Setting | Notes |
| :--- | :--- | :--- |
| **Dataset & Corpus** | **MuSiQue-Full Open-Corpus** (`seed = 42`, `10,347` unique passages, `800 Answerable + 200 Unanswerable`) | Shared across all baselines and FlatDAG-RAG |
| **Bi-Encoder (Dense)** | `BAAI/bge-base-en-v1.5` | If a paper's official default differs (e.g. LinearRAG's `all-mpnet-base-v2`), label it explicitly in the table and also run with `BGE-base` when comparing pure architecture |
| **Cross-Encoder (Optional)** | `BAAI/bge-reranker-base` (`max_length = 256`) | Used for single-shot rerank baselines (`Dense+CE`, `Hybrid+CE`), `G³RAG +CE Seed`, and FlatDAG-RAG Stage 5 |
| **Stage 6 Reader & Judge** | `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4, brief 1–3 sentence CoT, `max_new_tokens = 160`, **Top-5 passages**) | Reuses each baseline's saved Top-20 retrieval cache JSON |

---

## 3. Strict Timing & Latency Accounting Rule
Always split latency into **two strictly defined numbers** measured on the same hardware (**Kaggle Tesla T4 GPU**):

1. **Offline Indexing Time (`Index (s) ↓`):**
   - Cold build from raw passages (`10,347` passages) — **must include** passage encoding, tokenization/NER, graph construction, and BM25/clustering where applicable.
   - Never report cached `.pt` reload time as offline indexing time.
   - Also record **Offline LLM Indexing Tokens** (`0` for zero-token methods).

2. **Online Retrieval Latency (`Online (ms/q) ↓`):**
   - Must include **every online retrieval stage** per query: **online query encoding** + query NER/clue/decomposition (if used) + graph walk/diffusion/PPR + retrieval-stage reranking/filtering.
   - **Excludes** Stage 6 final LLM answer generation (shared across all pipelines).
   - **Rule:** If a run used precomputed query embeddings or cached Stage 3 decompositions, leave `Online (ms/q) ↓` blank (`—`) in `result_table.html` until a full uncached online timing run is completed.

---

## 4. Standardized Metrics & Folder Layout
- **Unified per-baseline folder:** `benchmarks/baselines/<baseline_name>/`
  - `src/` — official cloned repo + `run_<baseline>.py`
  - `results/` — `retrieval_musique.json` (required) and `stage6_llm_judge_musique.json` (when Stage 6 QA is run)
- **Required Metrics (aligned with [sota_rag_eval_survey.md](../papers/sota_rag_eval_survey.md)):**
  - **Retrieval:** `Recall@2`, `Recall@5`, `Recall@20`, `All@5`, `All@20`, `MRR`, `nDCG@5`, `Support F1@5`
  - **QA / Stage 6:** `Answer EM`, `Token F1`, `Contain-Acc`, `LLM-Acc Answerable`, `LLM-Acc All`, `Unanswerable Abstain Acc`, `QA Abstention F1`
  - **Efficiency:** `Index (s) ↓`, `Online (ms/q) ↓`, `Index LLM Tokens`
