# SOTA Non-Agentic Multi-Hop RAG: Benchmarks, Metrics, Readers, Judges & Code (2024–2026)

This survey audits **8 state-of-the-art non-agentic multi-hop / Graph RAG papers (2024–2026)** that all have **verified, publicly released official code** and downloaded local PDFs. Every benchmark, metric, query-processing step, reader setting, judge protocol, and latency convention below is verified against the cited **1-based PDF page numbers**.

---

## 1. Executive Summary: What SOTA Papers Actually Use

### A. Most Common Benchmarks (Datasets)
| Benchmark Category | Dataset | Frequency | Typical Protocol |
| :--- | :--- | :---: | :--- |
| **Core Multi-Hop QA** | **MuSiQue** | **8 / 8 (100%)** | 1,000 dev queries (HippoRAG curated corpus: ~11,656 passages) |
| **Core Multi-Hop QA** | **HotpotQA** | **8 / 8 (100%)** | 1,000 dev queries (~9,221 passages) |
| **Core Multi-Hop QA** | **2WikiMultiHopQA** | **7 / 8 (88%)** | 1,000 dev queries (~6,119 passages; omitted only by KET-RAG) |
| **Domain / Sense-Making** | **GraphRAG-Bench (`Medical`)** | 1 / 8 (13%) | LinearRAG |
| **Single-Hop / Long-Context** | **NQ, PopQA, NarrativeQA, LV-Eval** | 1 / 8 (13%) | HippoRAG 2 (plus Appendix E generality tests in SiReRAG) |
| **Open-Ended Long-Form** | **RAG-QA Arena** | 1 / 8 (13%) | KET-RAG (pairwise win-rate evaluation) |

> **Takeaway:** **MuSiQue + HotpotQA + 2WikiMultiHopQA** (1,000 dev queries each) is the universal standard benchmark trio, with **MuSiQue** repeatedly highlighted as the hardest test of true multi-hop reasoning.

---

### B. Most Common Evaluation Metrics
| Metric Category | Metric | Frequency | Papers Using It |
| :--- | :--- | :---: | :--- |
| **QA / Generation** | **Exact Match (EM)** | **7 / 8 (88%)** | HippoRAG, HippoRAG 2 (App. C), HopRAG, GFM-RAG, SiReRAG, KET-RAG, G³RAG |
| **QA / Generation** | **Token / Word F1** | **7 / 8 (88%)** | All except LinearRAG |
| **QA / Generation** | **LLM-as-a-Judge (`GPT-Acc` / Win Rate)** | **2 / 8 (25%)** | LinearRAG (H/M/W); KET-RAG (RAG-QA Arena only) |
| **QA / Generation** | **Contain-Match Accuracy (`Contain-Acc`)** | **1 / 8 (13%)** | LinearRAG |
| **Retrieval** | **Passage `Recall@5` / Evidence Recall** | **5 / 8 (63%)** | HippoRAG, HippoRAG 2, GFM-RAG, LinearRAG, G³RAG |
| **Retrieval** | **Passage `Recall@2`** | **3 / 8 (38%)** | HippoRAG, HippoRAG 2 (App. C), GFM-RAG |
| **Retrieval (Specialized)** | `HitAnswer@5`, `Support F1`, `Coverage`, `Context Relevance` | 1 / 8 each | G³RAG, HopRAG, KET-RAG, LinearRAG |
| **Efficiency** | Indexing time / USD cost & Query latency | **6 / 8 (75%)** | HippoRAG, HippoRAG 2, HopRAG, SiReRAG, KET-RAG, LinearRAG, G³RAG |

---

### C. Most Common Reader & LLM Judge Setup
- **Most frequent Reader:** **`GPT-4o-mini`** (3/8 papers in main experiments: GFM-RAG, KET-RAG, LinearRAG, plus alternate in HippoRAG 2), followed by **`GPT-4o`** (HopRAG, SiReRAG) and **`Llama-3.3-70B-Instruct`** (HippoRAG 2, G³RAG).
- **Most frequent Context Budget:** **Top-5 passages** (5/8 papers: HippoRAG, HippoRAG 2, GFM-RAG, LinearRAG, G³RAG), with `K=20` in HopRAG / SiReRAG and a 12k-token cap in KET-RAG.
- **LLM-as-a-Judge Pairing:** **`GPT-4o-mini` → `GPT-4o-mini`** is the only explicitly confirmed Reader–Judge pairing ([LinearRAG, PDF p. 8](./LinearRAG_2026.pdf#page=8); also used by [KET-RAG, PDF pp. 6–7](./KETRAG_2025.pdf#page=6) on RAG-QA Arena). Six of the eight papers rely solely on string/token metrics (EM, F1) without an LLM answer judge on H/M/W.

---

### D. Query Decomposition & Online Query Processing
| Online Query Strategy | Frequency | Papers & Exact Model / Method |
| :--- | :---: | :--- |
| **No Decomposition — Raw Query Embedding (Dense)** | **5 / 8 (63%)** | **HippoRAG 2** (`NV-Embed-v2` query-to-triple matching + `Llama-3.3-70B` triple filter), **GFM-RAG** (`all-mpnet-base-v2` query embedding + entity linking), **SiReRAG** (dense cosine similarity), **KET-RAG** (dense similarity to KG/keyword nodes), **G³RAG** (dense seeds + LLM seed filter) |
| **No Decomposition — Query NER / Entity Linking** | **2 / 8 (25%)** | **HippoRAG** (`GPT-3.5-turbo-1106` LLM NER), **LinearRAG** (`spaCy en_core_web_trf` NER + query embedding) |
| **Offline Pseudo-Queries (Not Query Decomposition)** | **1 / 8 (13%)** | **HopRAG** (`GPT-4o-mini` generates pseudo-queries on *corpus edges* offline; raw query guides online BFS edge selection) |
| **Explicit Dependency-DAG Sub-Question Decomposition** | **0 / 8 (0%)** | None of the 8 surveyed non-agentic papers decompose queries into a multi-layer dependency DAG with intermediate slot binding (this is unique to **FlatDAG-RAG Stage 3**). |

---

### E. How SOTA Papers Measure Latency & Efficiency
Efficiency is almost universally split into **Offline Indexing** vs. **Online Retrieval Latency** (excluding final QA answer generation):

| Measurement Dimension | Standard Practice Across the 8 Papers | Examples & PDF Citations |
| :--- | :--- | :--- |
| **Offline Indexing** | Total wall-clock time (`s`/`min`) **including** passage embedding + graph build, plus LLM indexing tokens / USD cost and index RAM/VRAM. | **HippoRAG 2** (App. F p. 16), **KET-RAG** (USD token cost, §5.3–6.1 pp. 5–7), **LinearRAG** (Table 2 p. 9), **G³RAG** (Table 2 p. 8, Table 11 p. 17) |
| **Online Retrieval Latency (`s/q` or `ms/q`)** | Wall-clock time covering **all online retrieval stages** (query embedding + query NER + graph walk/diffusion + retrieval-stage reranking/filtering), **excluding** final LLM answer generation. | **HippoRAG** (App. G p. 28), **HippoRAG 2** (App. F p. 16), **GFM-RAG** (§4.4/Table 3 p. 8), **LinearRAG** (Table 2 p. 9), **G³RAG** (Table 11 p. 17) |
| **End-to-End Inference (`TPQ`)** | Includes final QA answer generation (`average time to answer a query`). | **SiReRAG** (`TPQ` & `TPER`, §5.3 p. 7) — only paper in this sample using end-to-end QA time as its headline latency metric |
| **Online LLM Cost Proxy** | When retrieval calls an LLM, papers also report **online retrieval tokens or LLM call counts** per query (excluding final QA). | **HopRAG** (traversal LLM calls, §4 p. 8), **LinearRAG** (Table 2 p. 9) |

---

## 2. Paper-by-Paper Audit (Verified Official Code Only)

**Legend:** `H` = HotpotQA, `M` = MuSiQue, `W` = 2WikiMultiHopQA. **Not reported** means the inspected PDF does not state that setting. Models used strictly for indexing or retrieval filtering do not count as an answer judge.

| Paper, Venue, Code & Local PDF | Benchmarks & Retrieval Method | Query Decomposition / Processing | Retrieval & Efficiency Metrics | Reader, Context & Decoding | QA Metrics & LLM Answer Judge |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HippoRAG** · NeurIPS 2024 · [Code](https://github.com/OSU-NLP-Group/HippoRAG) · [arXiv](https://arxiv.org/pdf/2405.14831v3) · [PDF](./HippoRAG_2024.pdf) | **H / M / W** (1k dev each). OpenIE phrase KG + synonym edges; query-entity PPR projected to passages (single-step). *§2.2 pp. 4–5, §3.1 p. 5* | **None (Query NER only).** `GPT-3.5-turbo-1106` extracts named entities from the raw query to seed PPR. *Fig. 2 p. 4, §2.2 p. 5* | `Recall@2`, `Recall@5`, online cost/time. *§3.3 p. 5, Table 2 p. 6, App. G p. 28* | **GPT-3.5-turbo-1106** (`temp=0`), **Top-5 passages**, 1-shot **CoT** prompt. Max tokens not reported. *§3.4 p. 6, App. H p. 29* | **EM, F1**. LLM Judge: **Not reported**. *§3.3 p. 5, Table 4 p. 7* |
| **HippoRAG 2** · ICML 2025 · [Code](https://github.com/OSU-NLP-Group/HippoRAG) · [arXiv](https://arxiv.org/pdf/2502.14802v2) · [PDF](./HippoRAG2_2025.pdf) | **H / M / W** + **NQ, PopQA, NarrativeQA, LV-Eval**. Passage+phrase graph, query-triple matching, LLM recognition-memory filter + PPR. *§3 pp. 3–5, §4.1 p. 6* | **None (Raw Query Embedding + Triple Filter).** Replaces query NER with dense `NV-Embed-v2` query-to-triple matching + `Llama-3.3-70B` triple filter. *§3 p. 5* | `Recall@5` (main), `Recall@2/@5` (App. C), index time & `s/q`. *§4.3 p. 6, App. C & F pp. 16–17* | **Llama-3.3-70B-Instruct** (main) & **GPT-4o-mini** (alt.), **Top-5 passages**, 1-shot **CoT** (`temp=0`). Max tokens not reported. *§4.4 p. 6, Table 2 p. 7* | **Token F1** (main), **EM** (App. C). LLM Judge: **Not reported** (LLM filter is retrieval-only). *§4.3 p. 6, App. C p. 13* |
| **HopRAG** · Findings of ACL 2025 · [Code](https://github.com/LIU-Hao-2002/HopRAG) · [Official](https://aclanthology.org/2025.findings-acl.97.pdf) · [PDF](./HopRAG_2025.pdf) | **H / M / W** (1k dev each). Passage graph with LLM pseudo-query edges + bounded BFS traversal & helpfulness pruning (`GPT-4o-mini`). *§3 pp. 3–5, §4.1 p. 5* | **None online (Offline Pseudo-Queries).** Raw query matches passage/pseudo-query edges; `GPT-4o-mini` selects edges during BFS. *§3 pp. 3–5* | Supporting-passage **Retrieval F1** (ablations), traversal LLM call counts, latency. *Tables 1–4 pp. 6–7, App. A.3 p. 12* | **GPT-4o** & **GPT-3.5-turbo** (separate main tables), **Top-20 passages**, `temp=0.1`, `max_tokens=2048`. Prompt style not reported. *§4.1 p. 6, App. A.4 p. 12* | **EM, F1**. LLM Judge: **Not reported**. *§4.1 p. 6, App. A.3 p. 12* |
| **GFM-RAG** · NeurIPS 2025 · [Code](https://github.com/RManLuo/gfm-rag) · [arXiv](https://arxiv.org/pdf/2502.01113v3) · [PDF](./GFMRAG_2025.pdf) | **H / M / W**. Query-conditioned 6-layer GNN over KG index mapping entities to documents (single-step main setting). *§§3.1–3.3 pp. 4–6, §4.1 p. 7* | **None (Raw Query Embedding).** Encodes raw query with `all-mpnet-base-v2` + entity linking to initialize GNN message passing. *§3.2 pp. 4–5* | `Recall@2`, `Recall@5`, retrieval efficiency. *§4.1 p. 7, Tables 1 & 3 p. 8* | **GPT-4o-mini**, **Top-5 documents**. Prompt style, temp, max tokens not reported. *§4.3 p. 7, Table 2 p. 8* | **EM, F1**. LLM Judge: **Not reported**. *§4.1 p. 7, Table 2 p. 8* |
| **SiReRAG** · ICLR 2025 · [Code](https://github.com/SalesforceAIResearch/SiReRAG) · [arXiv](https://arxiv.org/pdf/2412.06206v2) · [PDF](./SiReRAG_2025.pdf) | **H / M / W** (1k dev each; extra datasets in App. E). Dual similarity-summary + entity-linked proposition trees flattened into one dense pool. *§4 pp. 5–7, §5.1 p. 7* | **None (Raw Query Embedding).** Direct dense similarity search over flattened pool of chunks, propositions, and summaries. *§4 p. 6* | Omitted in main table (heterogeneous node types); **TPQ** & time-pool efficiency ratio. *§5.3 pp. 7–8* | **GPT-4o**, **Top-20 nodes** (chunks/propositions/summaries), **direct brief-answer prompt**. Temp/max tokens not reported. *§5.4 p. 8, §6.4 p. 10* | **EM, F1**. LLM Judge: **Not reported**. *§5.3 p. 7* |
| **KET-RAG** · KDD 2025 · [Code](https://github.com/waetr/KET-RAG) · [arXiv](https://arxiv.org/pdf/2502.09304v2) · [PDF](./KETRAG_2025.pdf) | **H / M** + **RAG-QA Arena**. Core-chunk KG skeleton + keyword–text bipartite graph retrieved under shared token budget. *§§4.1, 5 pp. 4–6, §6.1 p. 6* | **None (Raw Query Embedding).** Cosine similarity from raw query embedding to KG entities and keyword nodes. *§5 p. 5* | Answer-in-context **Coverage**, indexing **USD cost**, query latency. *§6.1 p. 6, Tables 2–3 pp. 7–8* | **GPT-4o-mini**, **12,000-token context cap** (variable chunks/graph items). Prompt style/temp/max tokens not reported. *§4.1 p. 4, §6.1 pp. 6–7* | **EM, Word F1, BERTScore** (H/M); **Pairwise Win Rate** (Arena). Judge: **Not reported** for H/M; **GPT-4o-mini** pairwise on Arena. *§6.1 pp. 6–7* |
| **LinearRAG** · ICLR 2026 · [Code](https://github.com/DEEP-PolyU/LinearRAG) · [arXiv v4](https://arxiv.org/pdf/2510.10114v4) · [PDF](./LinearRAG_2026.pdf) | **H / M / W** + **GraphRAG-Bench (`Medical`)**. Relation-free Entity–Sentence–Passage Tri-Graph + semantic propagation + PPR. *§§3.1–3.2 pp. 4–6, §4.1 p. 7* | **None (Lightweight Query NER).** `spaCy (en_core_web_trf)` extracts query entities + `all-mpnet-base-v2` raw query embedding. *§3.1–3.2 pp. 5–6* | **Context Relevance**, **Evidence Recall** (GraphRAG-Bench), indexing & retrieval time. *§4.1 p. 8, Table 2 p. 9, App. E.1 pp. 16–17* | **GPT-4o-mini**, **Top-5 passages** (upstream code: CoT `Thought:`→`Answer:`, `temp=0`, `max_tokens=2000`). *§4.1 pp. 7–8* | **Contain-Acc, GPT-Acc**. Judge: **GPT-4o-mini** (same as reader; binary `correct`/`incorrect` on pred vs. gold). *§4.1 p. 8* |
| **G³RAG** · arXiv 2026 (v2) · [Code](https://github.com/deeplearning-LI/G3RAG) · [arXiv v2](https://arxiv.org/pdf/2609.19622v2) · [PDF](./G3RAG_2026.pdf) | **H / M / W** (1k dev each). Zero-token embedding-geometry document graph + hub degree penalty + single controlled diffusion step from LLM-filtered seeds. *§4 pp. 4–6, §5.1 p. 6* | **None (Raw Query Dense Seeds + LLM Seed Filter).** Explicitly avoids iterative query decomposition; uses dense query seeds filtered by an LLM. *§4 pp. 4–6, §5.3 p. 9* | `Recall@5`, **`HitAnswer@5`**, index build time/memory & `ms/q`. *§5.1 p. 6, Tables 1–2 pp. 7–8, Table 11 p. 17* | **Llama-3.3-70B**, **Top-5 documents**, HippoRAG 2 CoT template. Temp/max tokens not reported. *§5.1 p. 6, App. A p. 14* | **F1** (main), **EM** (additional). LLM Judge: **Not reported** (LLM is seed-filter only). *§5.1 p. 6, Table 1 p. 7* |

---

## 3. Inclusion & Scope Notes

- **Verified-code requirement:** Only papers with publicly released official source code are included.
- **Non-agentic definition:** Includes fixed graph walks, bounded retrieval algorithms, and one-shot LLM filtering/planning calls where the pipeline prescribes the retrieval steps. HippoRAG and GFM-RAG are audited in their standalone settings (excluding optional IRCoT loops).
- **Versions:** LinearRAG uses the ICLR 2026 venue label with the November 2025 arXiv v4 PDF; G³RAG uses arXiv v2.
