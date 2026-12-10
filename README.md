# Bio-RAG: Brain-Inspired Context-Gated Hierarchical Multi-Hop RAG (`v3.2`)

**Full Bio-RAG v3.2 (`4-Hop Multi-Root DAG + Beam-2 dlPFC + Uncapped Crisp CA1`)** is a zero-LLM-decomposition, neuroscience-grounded retrieval architecture modeled after the mammalian **Prefrontal–Hippocampal Theta Loop** (`vHPC → BA44/45 → dlPFC/mPFC ↔ DG/CA3 → CA1 → Subiculum → dACC`).

Without calling any generative LLM during indexing or retrieval, **Full Bio-RAG v3.2** decomposes nested compositional and multi-branch `2-Hop`, `3-Hop`, and `4-Hop` questions into a **Multi-Root Directed Acyclic Graph (DAG)**, binds intermediate bridge answers across synchronized **Theta cycles (`c = 1..5`)**, projects out visited semantic subspaces via **multi-hop Gram-Schmidt orthogonalization**, and scores **all** resolved atomic sub-goals in an **Uncapped Crisp `CA1` Cross-Encoder + Protected Subiculum** readout.

---

## 1. Where to Find & Use `Full Bio-RAG v3.2`

| File / Path | Role in the Repository |
| :--- | :--- |
| **[`bio_inspired_rag_v3_2.py`](./bio_inspired_rag_v3_2.py)** | **Primary Entrypoint — Full Bio-RAG v3.2 (`4-Hop Multi-Root DAG + Uncapped Crisp CA1`)**. Contains `BioInspiredRAGV32`, `build_dag_plan_v32` (`BA44/45` Multi-Root DAG decomposer), `NeuralSpanBinderBeam2` (`dlPFC` Beam-2 Top-3 SQuAD-2.0 span binder), Multi-Hop Gram-Schmidt `mPFC` controller, Frontier-Seeded `CA3` PPR, and Uncapped Crisp `CA1` + Protected Subiculum readout. |
| [`bio_inspired_rag_v3_1.py`](./bio_inspired_rag_v3_1.py) | Hardware-agnostic static-shape encoders (`StaticShapeBiEncoder`, `StaticShapeCrossEncoder`, `detect_accelerators` supporting **CUDA FP16**, **CPU**, and **TPU v5e XLA BF16**) required by `v3.2`. |
| [`bio_inspired_rag_v2.py`](./bio_inspired_rag_v2.py) | Core hippocampal memory substrates (`VentralHippocampusV2`, `DorsalHippocampusV2` with `DG` sentence granules + `CA3` bipartite entity-passage graph, `Passage`, `QAExample`, `dACC` abstention metrics, and zero-leakage Open-Corpus loaders) required by `v3.2`. |
| [`benchmarks/bio_inspired_rag_v3_2/bio_rag_results_table.html`](./benchmarks/bio_inspired_rag_v3_2/bio_rag_results_table.html) | **Interactive Dark-Themed `MuSiQue` Benchmark Dashboard** (`Full Bio-RAG v3.2` vs. `Official LinearRAG` across `Overall`, `2hop`, `3hop1`, `3hop2`, `4hop1`, `4hop2`, `4hop3`). |
| [`benchmarks/bio_inspired_rag_v3_2/bio_rag_v3_2_results.json`](./benchmarks/bio_inspired_rag_v3_2/bio_rag_v3_2_results.json) | Raw verified Tesla T4 GPU evaluation metrics and real solved `3-Hop` / `4-Hop` DAG traces for `Bio-RAG v3.2`. |
| [`benchmarks/bio_inspired_rag_v3_2/linearrag_musique_comparison.json`](./benchmarks/bio_inspired_rag_v3_2/linearrag_musique_comparison.json) | Head-to-head `MuSiQue-Full` Open-Corpus (`10,347` passages) sub-topology comparison metrics (`Full Bio-RAG v3.2` vs. `Official LinearRAG`). |

### Key Classes & Methods in [`bio_inspired_rag_v3_2.py`](./bio_inspired_rag_v3_2.py)

* **`BioInspiredRAGV32(device, enable_v32_4hop_dag=True, num_macro_clusters=36)`**
  * `.index_corpus(passages, doc_embs, sent_embs_fp16, doc_sent_spans, sent_entities, passage_sentences)` — Builds the `DG` sentence-granule index, `CA3` bipartite Title-Entity `↔` Passage graph, sparse BM25 index, and unsupervised `vHPC` spherical macro-clusters.
  * `.retrieve_batch(examples, q_vecs_np, embedder, span_binder, top_k_eval=20)` — Runs **Stage 1 (`0-CE` Fast Mode, `~5.7–28.5 ms/q`)**: `BA44/45` Multi-Root DAG decomposition + up to 5 synchronized `dlPFC/mPFC ↔ DG/CA3` Theta cycles, returning `List[RetrievalTraceV32]`.
  * `.apply_ca1_v32_cross_encoder(ce_model, examples, base_traces, ce_pair_cache, top_k_eval=20)` — Runs **Stage 2 (`Full Bio-RAG v3.2 + Uncapped Crisp CA1`)**: scores all resolved DAG sub-queries + parallel Layer-1 roots with `BAAI/bge-reranker-base`, applies DAG-resonant Subiculum working-memory selection, and computes `dACC` abstention predictions (`trace.abstain_predicted`, `trace.evidence_confidence`).

---

## 2. Quickstart Guide

### Installation

```bash
git clone https://github.com/VicePlr/bio-rag.git
cd bio-rag
pip install -r requirements.txt
```

Models are downloaded automatically from HuggingFace on first run (~1.9 GB total, zero LLM API keys required):
* **Bi-Encoder (`vHPC` / `DG`):** `BAAI/bge-base-en-v1.5` (110M)
* **Working-Memory Extractive Span Binder (`dlPFC`):** `deepset/roberta-base-squad2` (125M)
* **Comparator Cross-Encoder (`CA1`):** `BAAI/bge-reranker-base` (278M)

### A. Python API — Run `Full Bio-RAG v3.2` on Your Own Corpus

```python
import numpy as np
import torch

from bio_inspired_rag_v2 import (
    Passage,
    QAExample,
    canonical_passage_hash,
    extract_entities_for_dhpc,
    split_passage_sentences,
)
from bio_inspired_rag_v3_1 import StaticShapeBiEncoder, StaticShapeCrossEncoder
from bio_inspired_rag_v3_2 import BioInspiredRAGV32, NeuralSpanBinderBeam2

# 1. Select accelerator (CUDA FP16 if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32

# 2. Build your document corpus as Passage objects
raw_docs = [
    ("Brian Nobles", "Brian Nobles is an American author and Roman Catholic."),
    ("Martin Luther", "Luther was a German priest who wanted to reform and address the Roman Catholic Church."),
    ("Invocavit Sermons", "Luther returned to Wittenberg and preached a sermon on Marian devotion before his death."),
    ("Wittenberg", "Wittenberg is a town located in Saxony-Anhalt, Germany."),
]

passages = [
    Passage(
        doc_id=canonical_passage_hash(title, text),
        title=title,
        text=text,
        env_id="custom",
        valid_envs={"custom"},
    )
    for title, text in raw_docs
]

# 3. Split passages into Dentate Gyrus (DG) sentence granules & extract CA3 entities
all_sent_texts, doc_sent_spans, sent_entities, passage_sentences = [], [], [], []
for p in passages:
    sents = split_passage_sentences(p.text, max_sents=8)
    passage_sentences.append(sents)
    s0 = len(all_sent_texts)
    for s in sents:
        all_sent_texts.append(f"{p.title}: {s}")
        _, body_ents = extract_entities_for_dhpc("", s)
        sent_entities.append(body_ents)
    doc_sent_spans.append((s0, len(all_sent_texts)))

# 4. Load neural modules (Bi-Encoder, dlPFC Beam-2 Span Binder, CA1 Cross-Encoder)
embedder = StaticShapeBiEncoder("BAAI/bge-base-en-v1.5", nn_device=device, nn_dtype=dtype, use_xla=False)
span_binder = NeuralSpanBinderBeam2("deepset/roberta-base-squad2", nn_device=device, nn_dtype=dtype, use_xla=False)
ca1_reranker = StaticShapeCrossEncoder("BAAI/bge-reranker-base", max_length=256, nn_device=device, nn_dtype=dtype, use_xla=False)

# 5. Encode corpus & index into BioInspiredRAGV32
doc_embs = embedder.encode(
    [f"{p.title}: {p.text}" for p in passages],
    batch_size=128,
    max_length=512,
    normalize_embeddings=True,
)
sent_embs_fp16 = embedder.encode(
    all_sent_texts,
    batch_size=256,
    max_length=96,
    normalize_embeddings=True,
).astype(np.float16)

rag = BioInspiredRAGV32(
    device=device,
    enable_v32_4hop_dag=True,
    num_macro_clusters=min(36, len(passages)),
)
rag.index_corpus(passages, doc_embs, sent_embs_fp16, doc_sent_spans, sent_entities, passage_sentences)

# 6. Query with a 4-Hop compositional question
question = (
    "Where is the district that the person who wanted to reform and address "
    "Brian Nobles's religion preached a sermon on Marian devotion before his death located?"
)
examples = [
    QAExample(
        qid="q_demo_4hop",
        dataset="Custom",
        env_id="custom",
        question=question,
        answers=["Saxony-Anhalt"],
        is_answerable=True,
        question_type="4hop",
        num_hops=4,
        gold_doc_ids=set(),
    )
]
q_embs = embedder.encode([ex.question for ex in examples], batch_size=32, max_length=96, normalize_embeddings=True)

# Stage A: Fast 0-CE Multi-Root 4-Hop DAG Retrieval
traces_0ce = rag.retrieve_batch(examples, q_embs, embedder=embedder, span_binder=span_binder, top_k_eval=20)

# Stage B: Full Bio-RAG v3.2 (+ Uncapped Crisp CA1 Cross-Encoder + Protected Subiculum + dACC)
ce_cache = {}
traces_full = rag.apply_ca1_v32_cross_encoder(
    ca1_reranker, examples, traces_0ce, ce_pair_cache=ce_cache, top_k_eval=20
)

trace = traces_full[0]
print("Theta Cycles Executed:", trace.cycles_executed)
print("Instantiated DAG Sub-Queries:")
for step_i, subq in enumerate(trace.instantiated_subqueries, 1):
    print(f"  {step_i}. {subq}")
print("dACC Abstain?:", trace.abstain_predicted, "| Confidence:", round(trace.evidence_confidence, 3))
print("\nTop Retrieved Passages:")
for rank, sp in enumerate(trace.final_passages[:5], 1):
    print(f"  [{rank}] {sp.passage.title} (score={sp.net_score:.3f}): {sp.passage.text}")
```

### B. Reproduce Full Multi-Hop Benchmark (`MuSiQue-Full`, `HotpotQA`, `2WikiMultiHopQA`)

```bash
# Run Full Bio-RAG v3.2 Open-Corpus benchmark (0-CE and +Uncapped Crisp CA1)
python bio_inspired_rag_v3_2.py \
  --samples_per_dataset 1000 \
  --seed 42 \
  --output_dir ./benchmarks/bio_inspired_rag_v3_2
```

---

## 3. Brain-Inspired Architecture of `Full Bio-RAG v3.2`

### End-to-End Circuit Topology (`vHPC → BA44/45 → dlPFC/mPFC ↔ DG/CA3 → CA1 → Subiculum → dACC`)

```mermaid
flowchart TD
    Q["Input Multi-Hop Question Q0"] --> VHPC["1. Ventral Hippocampus (vHPC)<br/>Macro-Gist Spherical Clusters + Cholinergic ACh Regime Switch"]
    VHPC --> BA["2. Broca's Area (BA44/45 v3.2)<br/>Zero-LLM Atomic Innermost-First Multi-Root DAG Peeler<br/>(4hop1 Linear · 4hop2 Y-Chain · 4hop3 Parallel 2-Root Merge)"]

    BA --> LOOP_START["Synchronized Theta Loop (Cycles c = 1 .. 5)"]

    subgraph THETA["Prefrontal – Dorsal Hippocampal Theta Oscillatory Loop"]
        LOOP_START --> DG["3A. Dentate Gyrus (DG) + Sparse BM25<br/>Sentence-Granule MaxSim (~96k FP16 vectors) + VIP+ Entity Disinhibition"]
        DG --> CA3["3B. Frontier-Seeded CA3 Associative Graph<br/>Title-Entity ↔ Passage PPR with 0.30x Locked-Anchor Dampening"]
        CA3 --> DLPFC["4. Dorsolateral PFC (dlPFC — roberta-base-squad2)<br/>Per-DAG-Node Isolated Top-3 Window · Beam-2 Span Extraction + High-IDF Fallback"]
        DLPFC --> MPFC["5. Medial PFC (mPFC Inhibitory Controller)<br/>Multi-Hop Gram-Schmidt Orthogonal Projection out of span(u_1..u_c)<br/>+ Decaying Q0 Gravity (0.50→0.32→0.18) + Trap Distractor Suppression"]
        MPFC -->|"Instantiate ready child DAG nodes [SLOT_k]"| DG
    end

    MPFC -->|"Top-28 Multi-Cycle Candidate Pool"| CA1["6. Hippocampal CA1 Comparator (bge-reranker-base)<br/>Uncapped All-Subgoal Crisp Cross-Encoder Scoring<br/>max(CE(Q0, P), max_j CE(q_j, P)) across ALL Layer-1..L Sub-Queries"]
    CA1 --> SUB["7. Subiculum Working-Memory Combiner<br/>Title-Diversified Greedy Slot Allocation<br/>+0.55 DAG Sub-Goal Resonance · +0.35 Causal Bridge Link"]
    SUB --> DACC["8. Dorsal Anterior Cingulate Cortex (dACC)<br/>Cross-Entailment + Chain-Completeness Conflict Monitor<br/>(Online Abstention on Broken / Counterfactual Chains)"]
    DACC --> OUT["Final Ranked Evidence Set (Top-5 / Top-20) + Verified Reasoning Trace"]
```

### Neuroscience-to-Module Mapping

| Biological Brain Region | Computational Function in Brain | `Full Bio-RAG v3.2` Implementation (`bio_inspired_rag_v3_2.py`) |
| :--- | :--- | :--- |
| **Ventral Hippocampus (`vHPC`) + Cholinergic `ACh` Switch** | Coarse macro-situational gist representation & encoding vs. retrieval mode switching | `VentralHippocampusV2`: Unsupervised spherical K-Means macro-field clustering + syntactic `ACh` regime routing (`single_bridge`, `deep_multi_hop`, `direct_comparison`, `bridge_comparison`). |
| **Broca's Area (`BA44/45`)** | Hierarchical syntactic parsing of nested relative, possessive, and coordinate clauses | `build_dag_plan_v32`: Zero-LLM **Atomic Innermost-First Multi-Root DAG Peeler**. Peels innermost possessives, noun-noun compounds (*"the Southeast Library designer"*), contact relatives, and genitives before outer clauses; builds topological DAGs up to **5 nodes / 5 layers** (`91.8%` `4-Hop` coverage) without aborting on embedded comparatives (*"larger than"*, *"between"*). |
| **Dentate Gyrus (`DG`)** | High-dimensional pattern separation to prevent lexical overlap interference | `DorsalHippocampusV2`: Sentence-granule `MaxSim` over `~96,000` FP16 sentence embeddings fused with corpus-IDF BM25 and `VIP+` interneuron target disinhibition. |
| **Hippocampal `CA3`** | Auto-associative recurrent graph completion across linked episodes | **Frontier-Seeded `CA3` Bipartite PPR**: Personalized PageRank over Title-Entity `↔` Passage edges with **`0.30×` locked-anchor dampening**, forcing diffusion mass out of solved Hop-1/2 anchors into newly discovered Hop-3/4 frontier entities. |
| **Dorsolateral PFC (`dlPFC`)** | Active working-memory variable binding & multi-hypothesis maintenance | `NeuralSpanBinderBeam2` (`deepset/roberta-base-squad2`): Evaluates **per-DAG-node isolated Top-3 passage windows** with SQuAD-2.0 `[CLS]` no-answer margin calibration, maintaining **Beam-2** distinct answer spans (`primary` + `secondary` continuation) plus High-IDF `CA3` entity fallback on deep hops. |
| **Medial PFC (`mPFC`)** | Top-down inhibitory control & suppression of already-visited or intruding memories | **Multi-Hop Gram-Schmidt Residualization** (`_gram_schmidt_residual`): Projects `Q_0` orthogonally out of the full orthonormal basis `span(u_1, ..., u_c)` of all locked anchors (`0.48 → 0.72`), decays `Q_0` gravity (`0.50 → 0.32 → 0.18`), and actively penalizes non-bridging trap distractors. |
| **Hippocampal `CA1`** | Precision match/mismatch comparator comparing `PFC` predictions against `CA3` recall | `apply_ca1_v32_cross_encoder` (`BAAI/bge-reranker-base`): **Uncapped Crisp All-Subgoal Readout**. Removes `[:2]` sub-query caps and scores crisp atomic resolved sub-queries (`q_1 ... q_L`) + parallel Layer-1 roots so Hop-3/Hop-4 evidence receives strong positive entailment logits (`0.72 * z_CA1 + 0.28 * z_syn`). |
| **Subiculum & `dACC`** | Multi-episode output gating (`Subiculum`) & conflict / missing-link abstention (`dACC`) | `_subiculum_select_v32`: Locks distinct title slots with `+0.55` verified sub-goal resonance and `+0.35` causal bridge bonuses. **`dACC`** fuses top distinct cross-entailment logits with chain completeness to abstain on counterfactual unanswerable queries. |

---

## 4. Why 4-Hop Fails in Standard Graph/Iterative RAG — And How `v3.2` Solves It

Standard single-vector iterative RAG and static Personalized PageRank suffer compounding attenuation on `4-Hop` chains (`0.7^4 ≈ 24%` recall ceiling):
1. **Disguised Comparative Abort & Double-Hop Collapse:** `4-Hop` questions often embed *"between X and Y"* or *"larger than"* inside an intermediate clause and pack two hops into one relative clause. `BA44/45 v3.2` peels innermost atomic NPs first and executes **parallel Layer-1 roots** simultaneously on `4hop2` (`(#1+#2)→#3→#4`) and `4hop3` (`(#1→#2)+#3→#4`).
2. **Rank-1 `Q_0` Gravity Snap-Back:** Subtracting only the latest hop (`v3.1`) lets Cycle 3 snap back to Cycle 1's passage, and `Q_0` lexical gravity drowns out Hop-3/4 bridges that share zero tokens with `Q_0`. `v3.2` maintains a full **Gram-Schmidt basis `U_c = [u_1..u_c]`**, decays `Q_0` weight to `0.18` by Cycle 3+, and dampens locked anchors (`0.30×`) in `CA3` PPR.
3. **`CA1` Cross-Encoder Eviction of Hop-3/4 Passages:** Scoring `CE(Q_0, P_4)` gives strongly negative logits because Hop-4 evidence answers the **resolved atomic sub-question `q_4`**, not the uninstantiated 40-word surface question `Q_0`. Scoring **uncapped crisp resolved sub-queries `CE(q_j, P)`** across all DAG nodes turns `CA1` from a bottleneck into a massive multi-hop amplifier (**`3.15×` `4-Hop All@5`** and **`+11.62%` `4-Hop All@20`**).

### Real Verified `MuSiQue` 4-Hop Execution Traces (`Full Bio-RAG v3.2`)

* **Linear 4-Hop (`4hop1__570103_49925_13759_736921` — 4 Theta Cycles, All 4 Gold Passages Retrieved):**
  * **Question:** *"Where is the district that the person who wanted to reform and address Brian Nobles's religion preached a sermon on Marian devotion before his death located?"*
  * `Cycle 1`: *"What is Brian Nobles's religion?"* → binds **`Roman Catholic`** (`conf=0.843`)
  * `Cycle 2`: *"Who is the person who wanted to reform and address Roman Catholic?"* → binds **`Luther`** (`conf=0.758`)
  * `Cycle 3`: *"What is the district that Luther preached a sermon on Marian devotion before his death?"* → binds **`Wittenberg`**
  * `Cycle 4`: *"Where is Wittenberg located?"* → retrieves **`Wittenberg` (`Saxony-Anhalt`)**

* **Parallel 2-Root Branched 4-Hop (`4hop3__577443_88460_30152_20999` — 4 Theta Cycles, All 4 Gold Passages Retrieved):**
  * **Question:** *"How were people from whom new coins were a proclamation of independence by the Somali Muslim Ajuran Empire expelled from the natural boundary between Thailand and Tham Pha's country?"*
  * `Layer 1 (Parallel Roots)`:
    * `Root A`: *"What is Tham Pha's country?"* → binds **`Laos`** (`conf=0.964`)
    * `Root B`: *"What is people from whom new coins were a proclamation of independence by the Somali Muslim Ajuran Empire?"* → binds **`the Portuguese`**
  * `Layer 2`: *"What is the natural boundary between Thailand and Laos?"* → binds **`Myanmar`** (`conf=0.835`)
  * `Layer 3 (Converged Final Root)`: *"How were the Portuguese expelled from Myanmar?"* → retrieves final historical expulsion passage!

---

## 5. Verified Open-Corpus Benchmark Results (Zero Label Leakage, Seed = 42)

### A. `MuSiQue-Full` Open-Corpus Progression (`10,347` Unique Passages; `N = 1,000` Queries)

Split composition (`seed=42`): **`800 Answerable`** (`2-Hop: 267` · `3-Hop: 266` [`3hop1: 205, 3hop2: 61`] · `4-Hop: 267` [`4hop1: 166, 4hop2: 44, 4hop3: 57`]) + **`200 Unanswerable`** (counterfactual missing-hop queries evaluated on `dACC` Abstention AUROC).

| Architecture Stage | Tier | Overall `All@5 / All@20` | `2-Hop` `All@5 / All@20` | `3-Hop` `All@5 / All@20` | `4-Hop` `All@5 / All@20` | Overall `Rec@20` | Latency (`ms/q`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Flat Hybrid Baseline (Dense + BM25) | `0-CE` | `14.25% / 34.00%` | `35.58% / 67.42%` | `7.14% / 29.32%` | `0.00% / 5.24%` | `66.16%` | `1.14` |
| 2. Bio-RAG v1 (`vHPC → mPFC → CA3 + Theta`) | `0-CE` | `17.38% / 40.75%` | `43.07% / 75.66%` | `8.65% / 39.10%` | `0.37% / 7.49%` | `70.66%` | `3.92` |
| 3. Bio-RAG v2 (`+ACh + DG 96k + Subiculum + dACC`) | `0-CE` | `23.25% / 48.25%` | `54.68% / 84.64%` | `13.53% / 47.37%` | `1.50% / 12.73%` | `76.19%` | `8.41` |
| 4. Bio-RAG v3.1 Mode B (`dlPFC SQuAD-2.0`, 1-Chain) | `0-CE` | `24.12% / 52.50%` | `56.93% / 88.76%` | `14.66% / 51.13%` | `0.75% / 17.60%` | `78.52%` | `19.64` |
| **5. Bio-RAG v3.2 (`4-Hop Multi-Root DAG + Beam-2`)** | **`0-CE`** | **`23.25% / 56.75%`** | `56.18% / 88.39%` | `12.41% / 55.64%` | **`1.12% / 26.22%`** | **`81.27%`** | `28.55` |
| 6. Bio-RAG v2 + `CA1` Cross-Encoder | `+CA1` | `27.38% / 48.12%` | `62.55% / 84.64%` | `16.92% / 46.99%` | `2.62% / 12.73%` | `76.22%` | `74.91` |
| 7. Bio-RAG v3.1 Mode B + `CA1` Cross-Encoder | `+CA1` | `29.12% / 51.62%` | `66.29% / 87.27%` | `18.42% / 51.50%` | `2.62% / 16.10%` | `78.52%` | `116.82` |
| **8. Full Bio-RAG v3.2 (`4-Hop DAG + Uncapped Crisp CA1`)** | **`+CA1`** | **`32.12% / 58.88%`** | **`68.16% / 87.27%`** | **`19.92% / 61.65%`** | **`8.24% / 27.72%`** | **`82.08%`** | `265.17` |

> Open [`benchmarks/bio_inspired_rag_v3_2/bio_rag_results_table.html`](./benchmarks/bio_inspired_rag_v3_2/bio_rag_results_table.html) in any browser for the interactive dark-themed `MuSiQue` comparison dashboard (`Full Bio-RAG v3.2` vs. `Official LinearRAG`).

### B. Head-to-Head vs. Official `LinearRAG` on `MuSiQue-Full` Open-Corpus (`10,347` Passages; `N = 1,000`)

Evaluated on the exact same `10,347`-passage `MuSiQue-Full` Open-Corpus split (`seed=42`, `800 Answerable` + `200 Unanswerable`) using Official `LinearRAG` (`src/LinearRAG.py`, `spacy_model="en_core_web_trf"`, `max_iterations=5`, `passage_ratio=2.0`, `iteration_threshold=0.1`, `top_k_sentence=4`, `damping=0.5`, `100.0%` `igraph` `prpack` equivalence):

| System / Configuration | Tier | Overall `All@5 / All@20` | `2-Hop` `All@5 / All@20` | `3-Hop` `All@5 / All@20` | `4-Hop` `All@5 / All@20` | `4hop1` (`166`) `All@5 / @20` | `4hop2` (`44`) `All@5 / @20` | `4hop3` (`57`) `All@5 / @20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LinearRAG` (Matched `BGE-base` + `en_core_web_trf`) | `0-CE` | `14.00% / 35.50%` | `36.33% / 67.04%` | `5.64% / 30.08%` | `0.00% / 9.36%` | `0.00% / 9.64%` | `0.00% / 6.82%` | `0.00% / 10.53%` |
| `LinearRAG` + Coref + Multi-Scale Wave (`BGE-base`) | `0-CE` | `13.63% / 37.12%` | `37.08% / 69.66%` | `3.76% / 32.71%` | `0.00% / 8.99%` | `0.00% / 9.04%` | `0.00% / 4.55%` | `0.00% / 12.28%` |
| **Official Paper `LinearRAG` (`all-mpnet-base-v2` + `en_core_web_trf`)** | `0-CE` | `17.25% / 41.62%` | `45.69% / 71.91%` | `6.02% / 42.11%` | `0.00% / 10.86%` | `0.00% / 7.23%` | `0.00% / 6.82%` | `0.00% / 24.56%` |
| **`Bio-RAG v3.2` (`4-Hop Multi-Root DAG + Beam-2`)** | **`0-CE`** | **`23.25% / 56.75%`** | **`56.18% / 88.39%`** | **`12.41% / 55.64%`** | **`1.12% / 26.22%`** | **`0.60% / 21.69%`** | **`0.00% / 11.36%`** | **`3.51% / 52.63%`** |
| `LinearRAG` (Matched `BGE-base`) + `CA1` Cross-Encoder | `+CA1` | `20.50% / 37.88%` | `51.31% / 68.54%` | `10.15% / 34.21%` | `0.00% / 10.86%` | `0.00% / 12.05%` | `0.00% / 6.82%` | `0.00% / 10.53%` |
| **`Full Bio-RAG v3.2` (`4-Hop DAG + Uncapped Crisp CA1`)** | **`+CA1`** | **`32.12% / 58.88%`** | **`68.16% / 87.27%`** | **`19.92% / 61.65%`** | **`8.24% / 27.72%`** | **`9.04% / 23.49%`** | **`0.00% / 15.91%`** | **`12.28% / 52.63%`** |

* **800-Query Win / Tie / Loss Audit (`Full Bio-RAG v3.2` vs. Official `LinearRAG`):**
  * **`All@5`**: **`+14.87%`** (`145 Wins` · `26 Losses` · `629 Ties`) — solves `22` `4-Hop` chains in Top-5 vs. **`0`** for all `LinearRAG` variants.
  * **`All@20`**: **`+17.26%`** (`197 Wins` · `60 Losses` · `543 Ties`), including **`+28.07% All@20`** on parallel 2-root `4hop3` (`52.63%` vs. `24.56%`) and **`3.25× All@20`** on deep linear `4hop1` (`23.49%` vs. `7.23%`).
  * **Indexing Efficiency**: `Bio-RAG v3.2` indexes `10,347` passages in **`~30s`** without SpaCy Transformer NER (`LinearRAG` `en_core_web_trf` indexing takes **`608.2s`**).

### C. Cross-Dataset Open-Corpus Summary (`HotpotQA`, `2WikiMultiHopQA`, `MuSiQue-Full`)

| Benchmark (`N = 1,000` each) | Unique Passages | `Bio-RAG v3.2 (0-CE)` `All@5 / All@20` | **`Full Bio-RAG v3.2 (+ Uncapped Crisp CA1)` `All@5 / All@20`** | `Recall@20` (`+CA1`) | `MRR` (`+CA1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HotpotQA** (Open-Corpus) | `9,603` | `89.90% / 98.70%` | **`95.00% / 99.00%`** | `99.35%` | `97.52%` |
| **2WikiMultiHopQA** (Open-Corpus) | `6,403` | `71.00% / 81.20%` | **`73.70% / 82.20%`** | `92.75%` | `96.65%` |
| **MuSiQue-Full** (2/3/4-Hop + Unans) | `10,347` | `23.25% / 56.75%` | **`32.12% / 58.88%`** | `82.08%` | `84.89%` |
| **3-Dataset Macro-Average** | `26,311` (union) | **`61.38% / 78.88%`** | **`66.94% / 80.03%`** | **`91.39%`** | **`93.02%`** |

---

## 6. License

Released under the [MIT License](./LICENSE.txt).
