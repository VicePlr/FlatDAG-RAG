# SOTA Non-Agentic Multi-Hop RAG: Benchmarks, Metrics, Readers & LLM Judges (2024–2026)

This survey audits **10 state-of-the-art non-agentic multi-hop / Graph RAG papers (2024–2026)** directly from their downloaded local PDFs. Every benchmark, metric, reader setting, and judge protocol below is verified against the cited **1-based PDF page numbers**.

---

## 1. Executive Summary: What SOTA Papers Actually Use

### A. Most Common Benchmarks (Datasets)
| Benchmark Category | Dataset | Frequency | Typical Protocol |
| :--- | :--- | :---: | :--- |
| **Core Multi-Hop QA** | **MuSiQue** | **10 / 10 (100%)** | 1,000 dev queries (HippoRAG curated corpus: ~11,656 passages) |
| **Core Multi-Hop QA** | **HotpotQA** | **10 / 10 (100%)** | 1,000 dev queries (~9,221 passages) |
| **Core Multi-Hop QA** | **2WikiMultiHopQA** | **9 / 10 (90%)** | 1,000 dev queries (~6,119 passages; omitted only by KET-RAG) |
| **Domain / Sense-Making** | **GraphRAG-Bench (`Medical`, `Novel`)** | 2 / 10 (20%) | LinearRAG (`Medical`), HyperSU (`Medical` + `Novel`, 4 task types) |
| **Single-Hop / Long-Context** | **NQ, PopQA, NarrativeQA, LV-Eval** | 1 / 10 (10%) | HippoRAG 2 (plus Appendix E generality tests in SiReRAG) |
| **Open-Ended Long-Form** | **RAG-QA Arena** | 1 / 10 (10%) | KET-RAG (pairwise win-rate evaluation) |

> **Takeaway:** **MuSiQue + HotpotQA + 2WikiMultiHopQA** (1,000 dev queries each) is the universal standard benchmark trio for non-agentic multi-hop RAG, with **MuSiQue** repeatedly highlighted as the hardest test of true multi-hop reasoning.

---

### B. Most Common Evaluation Metrics
| Metric Category | Metric | Frequency | Papers Using It |
| :--- | :--- | :---: | :--- |
| **QA / Generation** | **Token / Word F1** | **9 / 10 (90%)** | All except LinearRAG |
| **QA / Generation** | **Exact Match (EM)** | **8 / 10 (80%)** | HippoRAG, HippoRAG 2 (App. C), HopRAG, GFM-RAG, SiReRAG, KET-RAG, ZoomRAG, G³RAG |
| **QA / Generation** | **LLM-as-a-Judge (`GPT-Acc` / Win Rate)** | **3 / 10 (30%)** | LinearRAG, HyperSU (H/M/W); KET-RAG (RAG-QA Arena only) |
| **QA / Generation** | **Contain-Match Accuracy (`Contain-Acc`)** | **2 / 10 (20%)** | LinearRAG, HyperSU |
| **Retrieval** | **Passage `Recall@5` / Evidence Recall** | **7 / 10 (70%)** | HippoRAG, HippoRAG 2, GFM-RAG, LinearRAG, ZoomRAG, HyperSU, G³RAG |
| **Retrieval** | **Passage `Recall@2`** | **3 / 10 (30%)** | HippoRAG, HippoRAG 2 (App. C), GFM-RAG |
| **Retrieval (Specialized)** | `HitAnswer@5`, `Support F1`, `Coverage`, `Context Relevance`, `MAP@5` | 1–2 / 10 | G³RAG, HopRAG, KET-RAG, LinearRAG, HyperSU |
| **Efficiency** | Indexing time / USD cost & Query latency | **6 / 10 (60%)** | HippoRAG, HopRAG, SiReRAG, KET-RAG, LinearRAG, ZoomRAG, G³RAG |

> **Takeaway:** **EM + Token F1** (for QA) and **Recall@5** (for retrieval) are the dominant headline metrics. Note that our **Bio-RAG** evaluation already covers **Recall@2/@5/@20**, **All@5/@20** (stricter than Recall@5), **MRR**, **nDCG@5**, **Support F1@5**, **EM**, **Token F1**, and **LLM-Acc**.

---

### C. Most Common Reader & LLM Judge Setup
- **Most frequent Reader:** **`GPT-4o-mini`** (5/10 papers in main experiments, plus alternate in HippoRAG 2), followed by **`GPT-4o`** (HopRAG, SiReRAG) and **`Llama-3.3-70B-Instruct`** (HippoRAG 2, G³RAG).
- **Most frequent Context Budget:** **Top-5 passages** (6/10 papers: HippoRAG, HippoRAG 2, GFM-RAG, LinearRAG, HyperSU, G³RAG), with `K=10` in ZoomRAG and `K=20` in HopRAG / SiReRAG.
- **LLM-as-a-Judge Pairing:** **`GPT-4o-mini` → `GPT-4o-mini`** is the only explicitly confirmed Reader–Judge pairing on H/M/W ([LinearRAG, PDF p. 8](./LinearRAG_2026.pdf#page=8); also used by [KET-RAG, PDF pp. 6–7](./KETRAG_2025.pdf#page=6) on RAG-QA Arena). Eight of the ten papers rely solely on string/token metrics (EM, F1) without an LLM answer judge on H/M/W.

---

## 2. Paper-by-Paper Audit

**Legend:** `H` = HotpotQA, `M` = MuSiQue, `W` = 2WikiMultiHopQA. **Not reported** means the inspected PDF does not state that setting. Models used strictly for indexing or retrieval filtering do not count as an answer judge.

| Paper, Venue & Local PDF | Benchmarks & Retrieval Method | Retrieval & Efficiency Metrics | Reader, Context & Decoding | QA Metrics & LLM Answer Judge |
| :--- | :--- | :--- | :--- | :--- |
| **HippoRAG** · NeurIPS 2024 · [Venue](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6ddc001d07ca4f319af96a3024f6dbd1-Abstract-Conference.html) · [arXiv](https://arxiv.org/pdf/2405.14831v3) · [PDF](./HippoRAG_2024.pdf) | **H / M / W** (1k dev each). OpenIE phrase KG + synonym edges; query-entity PPR projected to passages (single-step). *§2.2 pp. 4–5, §3.1 p. 5* | `Recall@2`, `Recall@5`. *§3.3 p. 5, Table 2 p. 6* | **GPT-3.5-turbo-1106** (`temp=0`), **Top-5 passages**, 1-shot **CoT** prompt. Max tokens not reported. *§3.4 p. 6, App. H p. 29* | **EM, F1**. LLM Judge: **Not reported**. *§3.3 p. 5, Table 4 p. 7* |
| **HippoRAG 2** · ICML 2025 · [Venue](https://proceedings.mlr.press/v267/gutierrez25a.html) · [arXiv](https://arxiv.org/pdf/2502.14802v2) · [PDF](./HippoRAG2_2025.pdf) | **H / M / W** + **NQ, PopQA, NarrativeQA, LV-Eval**. Passage+phrase graph, query-triple matching, LLM recognition-memory filter + PPR. *§3 pp. 3–5, §4.1 p. 6* | `Recall@5` (main), `Recall@2/@5` (App. C). *§4.3 p. 6, Tables 8–9 pp. 16–17* | **Llama-3.3-70B-Instruct** (main) & **GPT-4o-mini** (alt.), **Top-5 passages**, 1-shot **CoT** (`temp=0`). Max tokens not reported. *§4.4 p. 6, Table 2 p. 7* | **Token F1** (main), **EM** (App. C). LLM Judge: **Not reported** (LLM filter is retrieval-only). *§4.3 p. 6, App. C p. 13* |
| **HopRAG** · Findings of ACL 2025 · [Venue](https://aclanthology.org/2025.findings-acl.97/) · [Official](https://aclanthology.org/2025.findings-acl.97.pdf) · [PDF](./HopRAG_2025.pdf) | **H / M / W** (1k dev each). Passage graph with LLM pseudo-query edges + bounded BFS traversal & helpfulness pruning (`GPT-4o-mini`). *§3 pp. 3–5, §4.1 p. 5* | Supporting-passage **Retrieval F1** (ablations), traversal LLM call counts, latency. *Tables 1–4 pp. 6–7, App. A.3 p. 12* | **GPT-4o** & **GPT-3.5-turbo** (separate main tables), **Top-20 passages**, `temp=0.1`, `max_tokens=2048`. Prompt style not reported. *§4.1 p. 6, App. A.4 p. 12* | **EM, F1**. LLM Judge: **Not reported**. *§4.1 p. 6, App. A.3 p. 12* |
| **GFM-RAG** · NeurIPS 2025 · [Venue](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33ca0b1102b54c191a9a45a05adafaf4-Abstract-Conference.html) · [arXiv](https://arxiv.org/pdf/2502.01113v3) · [PDF](./GFMRAG_2025.pdf) | **H / M / W**. Query-conditioned 6-layer GNN over KG index mapping entities to documents (single-step main setting). *§§3.1–3.3 pp. 4–6, §4.1 p. 7* | `Recall@2`, `Recall@5`, retrieval efficiency. *§4.1 p. 7, Tables 1 & 3 p. 8* | **GPT-4o-mini**, **Top-5 documents**. Prompt style, temp, max tokens not reported. *§4.3 p. 7, Table 2 p. 8* | **EM, F1**. LLM Judge: **Not reported**. *§4.1 p. 7, Table 2 p. 8* |
| **SiReRAG** · ICLR 2025 · [arXiv](https://arxiv.org/pdf/2412.06206v2) · [PDF](./SiReRAG_2025.pdf) | **H / M / W** (1k dev each; extra datasets in App. E). Dual similarity-summary + entity-linked proposition trees flattened into one dense pool. *§4 pp. 5–7, §5.1 p. 7* | Omitted in main table (heterogeneous node types); **time/query** & time-pool efficiency ratio. *§5.3 pp. 7–8* | **GPT-4o**, **Top-20 nodes** (chunks/propositions/summaries), **direct brief-answer prompt**. Temp/max tokens not reported. *§5.4 p. 8, §6.4 p. 10* | **EM, F1**. LLM Judge: **Not reported**. *§5.3 p. 7* |
| **KET-RAG** · KDD 2025 · [arXiv](https://arxiv.org/pdf/2502.09304v2) · [PDF](./KETRAG_2025.pdf) | **H / M** + **RAG-QA Arena**. Core-chunk KG skeleton + keyword–text bipartite graph retrieved under shared token budget. *§§4.1, 5 pp. 4–6, §6.1 p. 6* | Answer-in-context **Coverage**, indexing **USD cost**, query latency. *§6.1 p. 6, Tables 2–3 pp. 7–8* | **GPT-4o-mini**, **12,000-token context cap** (variable chunks/graph items). Prompt style/temp/max tokens not reported. *§4.1 p. 4, §6.1 pp. 6–7* | **EM, Word F1, BERTScore** (H/M); **Pairwise Win Rate** (Arena). Judge: **Not reported** for H/M; **GPT-4o-mini** pairwise on Arena. *§6.1 pp. 6–7* |
| **LinearRAG** · ICLR 2026 · [OpenReview](https://openreview.net/pdf?id=mCtfkypdm6) · [arXiv v4](https://arxiv.org/pdf/2510.10114v4) · [PDF](./LinearRAG_2026.pdf) | **H / M / W** + **GraphRAG-Bench (`Medical`)**. Relation-free Entity–Sentence–Passage Tri-Graph + semantic propagation + PPR. *§§3.1–3.2 pp. 4–6, §4.1 p. 7* | **Context Relevance**, **Evidence Recall** (GraphRAG-Bench), indexing & retrieval time. *§4.1 p. 8, Table 2 p. 8, App. E.1 pp. 16–17* | **GPT-4o-mini**, **Top-5 passages** (upstream code: CoT `Thought:`→`Answer:`, `temp=0`, `max_tokens=2000`). *§4.1 pp. 7–8* | **Contain-Acc, GPT-Acc**. Judge: **GPT-4o-mini** (same as reader; binary `correct`/`incorrect` on pred vs. gold). *§4.1 p. 8* |
| **ZoomRAG** · Findings of ACL 2026 · [Venue](https://aclanthology.org/2026.findings-acl.1643/) · [Official](https://aclanthology.org/2026.findings-acl.1643.pdf) · [PDF](./ZoomRAG_2026.pdf) | **H / M / W** (1k dev each). Two-step global document random walk + local chunk random walk with semantic & temporal links. *§3 pp. 3–5, §5 p. 6* | **Evidence Recall**, retrieval time per query. *§5 pp. 7–8, Tables 1–2* | **GPT-4o-mini** (main; **GPT-4o** in App. F), **Top-10 chunks**, **CoT** with separate reasoning & short-answer fields. *§5 p. 7, App. F–G pp. 15–20* | **EM, Token F1**. LLM Judge: **Not reported**. *§5 p. 7* |
| **HyperSU** · Findings of EMNLP 2026 · [Venue](https://aclanthology.org/2026.findings-emnlp.1058/) · [Official v2](https://aclanthology.org/2026.findings-emnlp.1058v2.pdf) · [PDF](./HyperSU_2026.pdf) | **H / M / W** (1k each) + **GraphRAG-Bench (`Medical`, `Novel`)**. Source-grounded semantic-unit hyperedges + clue-seeded bidirectional expansion. *§4 pp. 3–6, §5.1 p. 6* | `Recall@5`, `MAP@5` (H/M/W); **Context Recall & Relevance** (GraphRAG-Bench). *§5.1 p. 6, App. E & G pp. 19–24* | **GPT-4o-mini**, **Top-5 passages**, `temp=0`. Final reader prompt style/max tokens not reported. *§5.1 pp. 6–7, App. C pp. 14–15* | **Contain-Acc, GPT-Acc, Token F1** (H/M/W); **ACC, ROUGE-L, Coverage, Faithfulness** (GraphRAG-Bench). Judge model **Not reported** for H/M/W (binary `correct`/`incorrect` pred+gold only, App. C.5 p. 15). |
| **G³RAG** · arXiv 2026 (v2) · [arXiv v2](https://arxiv.org/pdf/2609.19622v2) · [PDF](./G3RAG_2026.pdf) | **H / M / W** (1k dev each). Zero-token embedding-geometry document graph + hub degree penalty + single controlled diffusion step from LLM-filtered seeds. *§4 pp. 4–6, §5.1 p. 6* | `Recall@5`, **`HitAnswer@5`** (tracks answer-bearing doc), index build time/memory. *§5.1 p. 6, Table 1 p. 7* | **Llama-3.3-70B**, **Top-5 documents**, HippoRAG 2 CoT template. Temp/max tokens not reported. *§5.1 p. 6, App. A p. 14* | **F1** (main), **EM** (additional). LLM Judge: **Not reported** (LLM is seed-filter only). *§5.1 p. 6, Table 1 p. 7* |

---

## 3. Inclusion & Scope Notes

- **Non-agentic definition:** Includes fixed graph walks, bounded retrieval algorithms, and one-shot LLM filtering/planning calls where the pipeline prescribes the retrieval steps. HippoRAG and GFM-RAG are audited in their standalone settings (excluding optional IRCoT loops).
- **Excluded:** *Relink* (LLM dynamically decides when to stop iterative search) and the original *LightRAG* paper (evaluated on Agriculture/CS/Legal/Mix under a different protocol; LightRAG is reproduced on H/M/W inside several papers above).
- **Versions:** LinearRAG uses the ICLR 2026 venue label with the November 2025 arXiv v4 PDF; G³RAG uses arXiv v2.
