# Kaggle Reusable Notebook Outputs Guide (FlatDAG-RAG & Baselines)

This guide lists every persistent Kaggle kernel under account **`hongtrnghiu`** whose saved outputs can be mounted directly via `kernel_sources` in new Kaggle notebooks — eliminating redundant indexing, LLM decomposition, and retrieval runs.

> **Important (2026 Kaggle Containers):** Mounted `kernel_sources` appear under `/kaggle/input/notebooks/hongtrnghiu/<slug>/...` (or `/kaggle/input/<slug>/...`). Always resolve mounted files dynamically with `Path("/kaggle/input").rglob("<filename>")`.

---

## 1. Reusable Kaggle Outputs Inventory

### A. Stage 1–2 Corpus Index & Stage 3 Decomposed DAGs
| Kernel Slug & Link | Output File(s) | What It Contains | Runtime Saved |
| :--- | :--- | :--- | :--- |
| [`hongtrnghiu/biorag-stage1-indexing-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-stage1-indexing-musique) | `biorag_musique_index.pt` (`157.6 MB`)<br>`indexing_timing_report.json` | Complete MuSiQue-Full Open-Corpus index (`10,347` passages, `36,942` sentences, `BGE-base` embeddings, BM25 sparse matrix, Entity↔Passage graph, `36` K-Means macro clusters, `1,000` queries + `q_embs`). | **~98.4s → 1.57s** (`62.7×` faster reload) |
| [`hongtrnghiu/biorag-stage3-decompose-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-stage3-decompose-musique) | `musique_stage3_decomposed_dags.json`<br>`stage3_decompose_report.json` | Zero-regex few-shot **`Qwen/Qwen2.5-14B-Instruct`** decomposed DAG plans for all `1,000` MuSiQue-Full queries (`98.39%` valid JSON, `97.0%` decomposed). | **~3.66 hours** (`13,177s`) saved every run |

### B. Reusable Top-20 Retrieval Caches (Mount Directly for Any Stage 6 LLM Reader/Judge)
| Kernel Slug & Link | Output File | System Cached | Retrieval Score (`All@5` / `All@20`) |
| :--- | :--- | :--- | :---: |
| [`hongtrnghiu/biorag-llm-dag-retrieval-cache-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-llm-dag-retrieval-cache-musique) | `biorag_llm_dag_retrieved_top20_musique.json` | **Full FlatDAG-RAG LLM-DAG (`+CA1-CE`)** | `35.38%` / `60.00%` |
| [`hongtrnghiu/biorag-oracle-dag-retrieval-cache-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-oracle-dag-retrieval-cache-musique) | `biorag_oracle_dag_retrieved_top20_musique.json` | **Oracle-DAG FlatDAG-RAG (`+CA1-CE`)** | `39.00%` / `62.88%` |
| [`hongtrnghiu/linearrag-retrieval-cache-musique`](https://www.kaggle.com/code/hongtrnghiu/linearrag-retrieval-cache-musique) | `linearrag_retrieved_top20_musique.json` | **Official LinearRAG** (`all-mpnet-base-v2` + `en_core_web_trf`) | `17.25%` / `34.38%` |

### C. Completed Evaluation & Analysis Kernels (Reference Outputs)
| Kernel Slug & Link | Output File | Purpose |
| :--- | :--- | :--- |
| [`hongtrnghiu/biorag-llm-dag-stage6-qwen14b-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-llm-dag-stage6-qwen14b-musique) | `v3_2_llm_dag_stage6_qwen14b_musique.json` | Stage 6 `Qwen/Qwen2.5-14B-Instruct` (CoT) QA & Judge for FlatDAG-RAG (`30.38%` LLM-Acc Ans) |
| [`hongtrnghiu/biorag-oracle-stage6-qwen14b-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-oracle-stage6-qwen14b-musique) | `v3_2_oracle_dag_stage6_qwen14b_musique.json` | Stage 6 `Qwen/Qwen2.5-14B-Instruct` (CoT) QA & Judge for Oracle-DAG (`30.63%` LLM-Acc Ans) |
| [`hongtrnghiu/linearrag-stage6-qwen14b-musique`](https://www.kaggle.com/code/hongtrnghiu/linearrag-stage6-qwen14b-musique) | `linearrag_stage6_qwen14b_musique.json` | Stage 6 `Qwen/Qwen2.5-14B-Instruct` (CoT) QA & Judge for LinearRAG (`17.75%` LLM-Acc Ans) |
| [`hongtrnghiu/biorag-stage4-penalty-sweep-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-stage4-penalty-sweep-musique) | `stage4_penalty_weight_sweep_musique.json` | 16-config Stage 4 `w_lex` / `w_macro` penalty weight sweep (0-CE) |
| [`hongtrnghiu/biorag-stage4-cycle-merge-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-stage4-cycle-merge-musique) | `stage4_cycle_merge_comparison_musique.json` | 7-strategy Stage 4 cycle-merge comparison (Current vs. RRF vs. Score Sum vs. Round-Robin) |
| [`hongtrnghiu/biorag-per-hop-ranks-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-per-hop-ranks-musique) | `per_hop_rank_distributions_musique.json` | Exact full-corpus (`1..10,347`) per-hop (`Hop 1`–`Hop 4`) rank distributions |
| [`hongtrnghiu/biorag-tier1-baselines-musique`](https://www.kaggle.com/code/hongtrnghiu/biorag-tier1-baselines-musique) | `tier1_baselines_musique.json` | Tier 1 baselines (`BM25`, `Naive Dense`, `Hybrid`, `Dense+CE`, `Hybrid+CE`) on MuSiQue-Full |

---

## 2. How to Reuse These Outputs in a New Kaggle Notebook

### Step 1: Declare `kernel_sources` in `kernel-metadata.json`
```json
{
  "id": "hongtrnghiu/my-new-experiment",
  "title": "my-new-experiment",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "kernel_sources": [
    "hongtrnghiu/biorag-stage1-indexing-musique",
    "hongtrnghiu/biorag-stage3-decompose-musique"
  ]
}
```

### Step 2: Load Cached Index + Stage 3 DAGs (for Stage 4/5 Experiments)
```python
from pathlib import Path
from FlatDAG-RAG import FlatDAGPipeline, load_decomposed_plans

idx_path = next(Path("/kaggle/input").rglob("biorag_musique_index.pt"))
dag_path = next(Path("/kaggle/input").rglob("musique_stage3_decomposed_dags.json"))

eng = FlatDAGPipeline(device="cuda", enable_v32_4hop_dag=True, pure_subquery_only=True,
                        enable_penalty=False, enable_boost=False, enable_trap_penalty=False)
loaded = eng.load_index(idx_path)
ms_exs, q_embs = loaded["examples"], loaded["q_embs"]
plans = load_decomposed_plans(dag_path)
```

### Step 3: Load Cached Top-20 Retrieval Output (for New Stage 6 Readers/Judges)
```python
from pathlib import Path
from FlatDAG-RAG import LLMReaderJudge, evaluate_cached_retrieval_with_llm_judge

cache_path = next(Path("/kaggle/input").rglob("biorag_llm_dag_retrieved_top20_musique.json"))
judge = LLMReaderJudge(model_name="Qwen/Qwen2.5-14B-Instruct", load_in_4bit=True)
cache, qa_overall, qa_hop_bd, qa_sub_bd, _ = evaluate_cached_retrieval_with_llm_judge(
    cache_path=cache_path, judge=judge, top_k=5, reader_batch_size=8, judge_batch_size=16, max_new_tokens=160
)
```

---

## 3. Running Kaggle CLI Locally with `.env`

Store your tokens in the gitignored `.env` file at the project root:
```dotenv
KAGGLE_API_TOKEN=KGAT_...
KAGGLE_USERNAME=hongtrnghiu
HF_TOKEN=hf_...
```

Load `.env` in PowerShell and push / check / download any kernel:
```powershell
Get-Content .env | ForEach-Object {
    if ($_ -match '^([^#][^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), 'Process')
    }
}
.\.venv\Scripts\kaggle.exe kernels push -p .\path\to\kernel_dir
.\.venv\Scripts\kaggle.exe kernels status hongtrnghiu/<slug>
.\.venv\Scripts\kaggle.exe kernels output hongtrnghiu/<slug> -p .\out --force
```
