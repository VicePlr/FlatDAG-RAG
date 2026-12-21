# BioRAG v3.2 (Preserved Graph + PPR + Clustering Architecture)

This folder preserves the full **BioRAG v3.2** 6-stage architecture (Entity↔Passage bipartite graph, 6-step Personalized PageRank, spaCy NER, and Stage 2 spherical K-Means macro clustering) from commit `474efb6` for future research and comparison against the streamlined graph-free `FlatDAG/` pipeline.

## Why Preserved
While the graph-free `FlatDAG/` pipeline achieves higher strict Top-5 precision (`38.75% All@5` vs. `36.88%`) and `~2×` faster offline indexing (`96.8s` vs. `183.7s`), **BioRAG v3.2 (spaCy NER + PPR, +CA1-CE)** achieves the highest **Top-20 multi-hop recall** on MuSiQue-Full:
- **All@20:** **`59.75%`** (vs. `58.38%` graph-free FlatDAG-RAG)
- **Recall@20:** **`82.73%`** (vs. `81.89%` graph-free FlatDAG-RAG)
- **All@5 / Recall@5:** `36.88% / 67.42%`

This indicates strong potential for future hybrid graph-diffusion work (e.g., cleaner entity linking or relation-aware diffusion) to push deep 3–4 hop recall even further.

## Saved Results
- Main MuSiQue-Full retrieval: `../benchmarks/flatdag/stage5_rerank/v3_2_llm_dag_musique.json`
- Best spaCy NER + PPR ablation: `../benchmarks/flatdag/stage4_retrieve/stage4_spacy_graph_ablation_musique.json`
- Stage 6 QA & LLM-Judge: `../benchmarks/flatdag/stage6_llm_judge/v3_2_llm_dag_stage6_judge_musique.json`
