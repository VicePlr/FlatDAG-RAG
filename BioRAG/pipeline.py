"""Bio-RAG v3.2 Orchestrator combining Stages 1-5 and benchmark runner."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .stage1_indexing import (
    GraphPassageIndexer,
    load_2wiki_subset,
    load_hotpotqa_subset,
    load_musique_subset,
)
from .stage2_clustering import MacroContextClusterer
from .stage4_retrieve_cycle import NeuralSpanBinderBeam2, RetrieveCycleMixin
from .stage5_rerank import RerankMixin, aggregate_metrics, score_v32_traces
from .types import (
    _PAREN_DISAMBIG_RE,
    Passage,
    RetrievalTraceV32,
    StaticShapeBiEncoder,
    StaticShapeCrossEncoder,
    _xla_mark_step,
    detect_accelerators,
    extract_passage_entities,
    normalize_answer,
    split_passage_sentences,
)


class BioInspiredRAGV32(RetrieveCycleMixin, RerankMixin):
    """
    Bio-RAG v3.2 5-Stage Multi-Hop Retrieval Pipeline:
      - Stage 1 (Indexing): Passage/sentence embeddings, sparse BM25, and Entity <-> Passage graph.
      - Stage 2 (Clustering): Unsupervised spherical k-means topic clustering and gist vectors.
      - Stage 3 (Decompose): Rule-based innermost-first multi-root DAG subquery planner.
      - Stage 4 (Retrieve Cycle): Multi-cycle hybrid retrieval, graph PPR, and Beam-2 span binding.
      - Stage 5 (Rerank): Bridge-aware diverse selection and all-subgoal cross-encoder reranking.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        enable_v32_4hop_dag: bool = True,
        pure_subquery_only: bool = True,
        enable_penalty: bool = True,
        enable_boost: bool = True,
        num_macro_clusters: int = 48,
        suppression_weight: float = 0.45,
        decomposer: Optional[Any] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_v32_4hop_dag = enable_v32_4hop_dag
        self.pure_subquery_only = pure_subquery_only
        self.enable_penalty = enable_penalty
        self.enable_boost = enable_boost
        self.suppression_weight = suppression_weight if enable_penalty else 0.0
        self.clusterer = MacroContextClusterer(num_macro_clusters=num_macro_clusters)
        self.indexer = GraphPassageIndexer(device=self.device, mode="graph")
        self.ent_display: Dict[str, str] = {}
        self.passage_sentences: List[List[str]] = []
        # Optional learned Stage-3 decomposer exposing `plan_batch(questions) -> List[DAGPlanV32]`
        self.decomposer = decomposer

    def index_corpus(
        self,
        passages: List[Passage],
        precomputed_doc_embs: np.ndarray,
        precomputed_sent_embs_fp16: np.ndarray,
        doc_sent_spans: List[Tuple[int, int]],
        sent_entities: List[List[str]],
        passage_sentences: List[List[str]],
    ) -> None:
        """Run Stage 1 (graph/BM25/sentence indexing) and Stage 2 (unsupervised topic clustering)."""
        self.indexer.index_passages(
            passages,
            precomputed_doc_embs,
            precomputed_sent_embs_fp16=precomputed_sent_embs_fp16,
            doc_sent_spans=doc_sent_spans,
            sent_entities=sent_entities,
        )
        assert self.indexer.doc_embs_t is not None
        self.clusterer.fit_unsupervised_macro_fields(self.indexer.doc_embs_t)
        self.passage_sentences = passage_sentences

        # Cache surface-cased display names for normalized entities extracted from titles and body text
        self.ent_display.clear()
        proper_noun_re = re.compile(r"\b[A-Z][a-zA-Z0-9\-']*(?:\s+(?:of|the|de|von|van|and|&|in|[A-Z][a-zA-Z0-9\-']*))*\b")
        for passage in passages:
            clean_title = _PAREN_DISAMBIG_RE.sub("", passage.title).strip()
            norm_title = normalize_answer(clean_title)
            if norm_title and norm_title not in self.ent_display:
                self.ent_display[norm_title] = clean_title
            for match_text in proper_noun_re.findall(passage.text):
                norm_entity = normalize_answer(match_text)
                if norm_entity and len(norm_entity) >= 3 and norm_entity not in self.ent_display:
                    self.ent_display[norm_entity] = match_text.strip()


def _macro_summary(ds_map: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    keys = list(ds_map["HotpotQA"].keys())
    return {
        k: (
            ds_map["MuSiQue"][k]
            if k in ("Abstention F1 (%)", "Abstention AUROC (%)")
            else round(float(np.mean([ds_map[d][k] for d in ("HotpotQA", "2WikiMultiHopQA", "MuSiQue")])), 4 if k == "Delta_IM" else 2)
        )
        for k in keys
    }


def run_v32_benchmark_suite(
    samples_per_dataset: int = 1000,
    embed_model_name: str = "BAAI/bge-base-en-v1.5",
    reranker_model_name: str = "BAAI/bge-reranker-base",
    span_reader_model_name: str = "deepset/roberta-base-squad2",
    seed: int = 42,
    output_dir: str = "./bio_rag_v3_2_results",
    decomposer_path: Optional[str] = None,
    arrow_style: str = "whatis",
) -> Dict[str, Any]:
    nn_device, nn_dtype, use_xla, graph_device, hw_desc = detect_accelerators()
    print(f"[Bio-RAG v3.2 4-Hop DAG Suite] Hardware={hw_desc}", flush=True)
    decomposer = None
    if decomposer_path:
        from .learned_decompose import LearnedDecomposer

        decomposer = LearnedDecomposer(decomposer_path, device=nn_device, arrow_style=arrow_style)
        print(f"[Bio-RAG v3.2] Learned Stage-3 decomposer: {decomposer_path} (arrow_style={arrow_style})", flush=True)

    registry: Dict[str, Passage] = {}
    hp_exs, hp_corpus = load_hotpotqa_subset(registry, max_samples=samples_per_dataset, seed=seed)
    tw_exs, tw_corpus = load_2wiki_subset(registry, max_samples=samples_per_dataset, seed=seed)
    ms_exs, ms_corpus = load_musique_subset(registry, max_samples=samples_per_dataset, unanswerable_ratio=0.20, seed=seed)
    pooled_corpus = list(registry.values())

    dataset_examples = {"HotpotQA": hp_exs, "2WikiMultiHopQA": tw_exs, "MuSiQue": ms_exs}
    dataset_corpora = {"HotpotQA": hp_corpus, "2WikiMultiHopQA": tw_corpus, "MuSiQue": ms_corpus}
    corpus_sizes = {k: len(v) for k, v in dataset_corpora.items()}
    corpus_sizes["Pooled_All3"] = len(pooled_corpus)

    all_sent_texts: List[str] = []
    global_sent_spans: List[Tuple[int, int]] = []
    global_sent_ents: List[List[str]] = []
    global_passage_sents: List[List[str]] = []
    for p in pooled_corpus:
        sents = split_passage_sentences(p.text, max_sents=8)
        global_passage_sents.append(sents)
        s0 = len(all_sent_texts)
        for s_str in sents:
            all_sent_texts.append(f"{p.title}: {s_str}")
            _, s_ents = extract_passage_entities("", s_str)
            global_sent_ents.append(s_ents)
        global_sent_spans.append((s0, len(all_sent_texts)))

    t_enc = time.perf_counter()
    embedder = StaticShapeBiEncoder(embed_model_name, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)

    global_id_to_pos = {p.doc_id: idx for idx, p in enumerate(pooled_corpus)}
    pooled_embs = embedder.encode(
        [f"{p.title}: {p.text}" for p in pooled_corpus], batch_size=256, max_length=512, normalize_embeddings=True
    )
    q_embs_by_ds = {
        ds_name: embedder.encode([e.question for e in exs], batch_size=256, max_length=96, normalize_embeddings=True)
        for ds_name, exs in dataset_examples.items()
    }
    pooled_sent_embs_fp16 = embedder.encode(
        all_sent_texts, batch_size=512, max_length=96, normalize_embeddings=True
    ).astype(np.float16)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"[Bio-RAG v3.2] Encoded {len(pooled_corpus):,} docs + {len(all_sent_texts):,} sentences in {time.perf_counter() - t_enc:.2f}s", flush=True)

    print(f"[Bio-RAG v3.2] Loading Beam-2 Extractive Span Binder ({span_reader_model_name})...", flush=True)
    span_binder = NeuralSpanBinderBeam2(
        model_name=span_reader_model_name, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla
    )

    def _slice_corpus_sentences(sub_corpus: List[Passage]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], List[List[str]], List[List[str]]]:
        """Slice precomputed document and sentence embeddings for a single dataset corpus."""
        global_positions = [global_id_to_pos[passage.doc_id] for passage in sub_corpus]
        sent_chunks, spans, sent_ent_lists, passage_sent_lists = [], [], [], []
        cursor = 0
        for global_pos in global_positions:
            gs0, gs1 = global_sent_spans[global_pos]
            sent_chunks.append(pooled_sent_embs_fp16[gs0:gs1])
            spans.append((cursor, cursor + (gs1 - gs0)))
            sent_ent_lists.extend(global_sent_ents[gs0:gs1])
            passage_sent_lists.append(global_passage_sents[global_pos])
            cursor += gs1 - gs0
        return pooled_embs[global_positions], np.concatenate(sent_chunks, axis=0), spans, sent_ent_lists, passage_sent_lists

    variants = [
        "1_v3_2_4hop_dag_0ce",
        "2_v3_2_4hop_dag_ca1_ce",
    ]
    open_ablation: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in variants}
    pooled_ablation: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in variants}
    qtype_open: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"HotpotQA": {}, "2WikiMultiHopQA": {}, "MuSiQue": {}}
    dag_stats: Dict[str, Any] = {}

    open_traces_cache: Dict[str, List[RetrievalTraceV32]] = {}
    open_engines: Dict[str, BioInspiredRAGV32] = {}

    # PART A: Open-Corpus v3.2 4-Hop DAG Retrieval (0-Cross-Encoder)
    for ds_name, exs in dataset_examples.items():
        ds_corp = dataset_corpora[ds_name]
        sub_doc, sub_sent, sub_spans, sub_sents_e, sub_psents = _slice_corpus_sentences(ds_corp)
        eng = BioInspiredRAGV32(device=graph_device, enable_v32_4hop_dag=True, num_macro_clusters=36, decomposer=decomposer)
        eng.index_corpus(ds_corp, sub_doc, sub_sent, sub_spans, sub_sents_e, sub_psents)
        print(f"\n--- [Open-Corpus v3.2 4-Hop DAG] {ds_name} ({len(ds_corp):,} docs) ---", flush=True)

        trs = eng.retrieve_batch(exs, q_embs_by_ds[ds_name], embedder=embedder, span_binder=span_binder, top_k_eval=20, query_batch_size=128)
        agg, recs = score_v32_traces(exs, trs, pooled_mode=False)
        open_ablation["1_v3_2_4hop_dag_0ce"][ds_name] = agg
        open_traces_cache[ds_name] = trs
        qtypes = sorted({r["question_type"] for r in recs})
        qtype_open[ds_name]["1_v3_2_4hop_dag_0ce"] = {qt: aggregate_metrics([r for r in recs if r["question_type"] == qt]) for qt in qtypes}

        dag_stats[ds_name] = {
            "decomposed_pct": round(sum(1 for t in trs if t.is_decomposed) / max(1, len(trs)) * 100.0, 1),
            "ge3_node_dag_pct": round(sum(1 for t in trs if t.num_dag_nodes >= 3) / max(1, len(trs)) * 100.0, 1),
            "ge4_node_dag_pct": round(sum(1 for t in trs if t.num_dag_nodes >= 4) / max(1, len(trs)) * 100.0, 1),
            "mean_cycles_executed": round(float(np.mean([t.cycles_executed for t in trs])), 2),
        }
        if ds_name == "MuSiQue":
            t4 = [t for ex_i, t in zip(exs, trs) if ex_i.question_type == "4hop"]
            dag_stats["MuSiQue_4hop_only"] = {
                "count": len(t4),
                "decomposed_pct": round(sum(1 for t in t4 if t.is_decomposed) / max(1, len(t4)) * 100.0, 1),
                "ge3_node_dag_pct": round(sum(1 for t in t4 if t.num_dag_nodes >= 3) / max(1, len(t4)) * 100.0, 1),
                "ge4_node_dag_pct": round(sum(1 for t in t4 if t.num_dag_nodes >= 4) / max(1, len(t4)) * 100.0, 1),
                "mean_cycles_executed": round(float(np.mean([t.cycles_executed for t in t4])), 2),
            }
            h4_agg = qtype_open["MuSiQue"]["1_v3_2_4hop_dag_0ce"].get("4hop", {})
            h3_agg = qtype_open["MuSiQue"]["1_v3_2_4hop_dag_0ce"].get("3hop", {})
            print(f"  [MuSiQue 0-CE Breakdown] 3hop All@5/20={h3_agg.get('All@5 (%)')}%/{h3_agg.get('All@20 (%)')}% | 4hop All@5/20={h4_agg.get('All@5 (%)')}%/{h4_agg.get('All@20 (%)')}% (MeanCycles={h4_agg.get('Mean Theta Cycles')})", flush=True)

        print(f"  [1_v3_2_4hop_dag_0ce] All@5={agg['All@5 (%)']}% | All@20={agg['All@20 (%)']}% | MRR={agg['MRR (%)']}% | Lat={agg['Latency (ms/q)']}ms", flush=True)

        eng.indexer.doc_embs_t = None
        eng.indexer.sent_embs_t = None
        eng.indexer.bm25_doc_term_t = None
        eng.indexer.W_ep_t = None
        eng.indexer.W_pe_t = None
        open_engines[ds_name] = eng
        if graph_device.type == "cuda":
            torch.cuda.empty_cache()

    # PART B: Pooled 26,311-Doc Stress Corpus
    print("\n--- [Pooled 26,311-Doc Stress v3.2 4-Hop DAG] ---", flush=True)
    p_eng = BioInspiredRAGV32(device=graph_device, enable_v32_4hop_dag=True, num_macro_clusters=56, decomposer=decomposer)
    p_eng.index_corpus(pooled_corpus, pooled_embs, pooled_sent_embs_fp16, global_sent_spans, global_sent_ents, global_passage_sents)
    pooled_traces_cache: Dict[str, List[RetrievalTraceV32]] = {}

    for ds_name, exs in dataset_examples.items():
        trs = p_eng.retrieve_batch(exs, q_embs_by_ds[ds_name], embedder=embedder, span_binder=span_binder, top_k_eval=20, query_batch_size=128)
        agg, _ = score_v32_traces(exs, trs, pooled_mode=True)
        pooled_ablation["1_v3_2_4hop_dag_0ce"][ds_name] = agg
        pooled_traces_cache[ds_name] = trs
    pooled_ablation["1_v3_2_4hop_dag_0ce"]["Macro-Average"] = _macro_summary(pooled_ablation["1_v3_2_4hop_dag_0ce"])
    mac0 = pooled_ablation["1_v3_2_4hop_dag_0ce"]["Macro-Average"]
    print(f"  [Pooled 1_v3_2_4hop_dag_0ce] Macro All@5={mac0['All@5 (%)']}% | All@20={mac0['All@20 (%)']}%", flush=True)

    p_eng.indexer.doc_embs_t = None
    p_eng.indexer.sent_embs_t = None
    p_eng.indexer.bm25_doc_term_t = None
    p_eng.indexer.W_ep_t = None
    p_eng.indexer.W_pe_t = None
    del embedder
    del span_binder
    gc.collect()
    _xla_mark_step(use_xla)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # PART C: Stage 5 All-Subgoal Cross-Encoder Reranking
    print(f"\n--- [Stage 5 All-Subgoal Cross-Encoder Reranker] Loading {reranker_model_name} ---", flush=True)
    ce_model = StaticShapeCrossEncoder(
        reranker_model_name, max_length=256, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla
    )

    v32_pooled_recs: List[Dict[str, Any]] = []
    solved_4hop_examples: List[Dict[str, Any]] = []

    for ds_name, exs in dataset_examples.items():
        eng_o = open_engines[ds_name]
        ds_ce_cache: Dict[Tuple[str, int], float] = {}
        ce_trs = eng_o.rerank_with_cross_encoder(ce_model, exs, open_traces_cache[ds_name], ds_ce_cache, top_k_eval=20, ce_batch_size=512)
        agg_o, recs_o = score_v32_traces(exs, ce_trs, pooled_mode=False)
        open_ablation["2_v3_2_4hop_dag_ca1_ce"][ds_name] = agg_o
        qtypes = sorted({r["question_type"] for r in recs_o})
        qtype_open[ds_name]["2_v3_2_4hop_dag_ca1_ce"] = {qt: aggregate_metrics([r for r in recs_o if r["question_type"] == qt]) for qt in qtypes}
        print(f"  [Open 2_v3_2_4hop_dag_ca1_ce | {ds_name}] All@5={agg_o['All@5 (%)']}% | All@20={agg_o['All@20 (%)']}% | MRR={agg_o['MRR (%)']}% | Lat={agg_o['Latency (ms/q)']}ms", flush=True)

        if ds_name == "MuSiQue":
            h4_ce = qtype_open["MuSiQue"]["2_v3_2_4hop_dag_ca1_ce"].get("4hop", {})
            h3_ce = qtype_open["MuSiQue"]["2_v3_2_4hop_dag_ca1_ce"].get("3hop", {})
            h2_ce = qtype_open["MuSiQue"]["2_v3_2_4hop_dag_ca1_ce"].get("2hop", {})
            print(f"  [MuSiQue +Reranker Breakdown] 2hop All@5/20={h2_ce.get('All@5 (%)')}%/{h2_ce.get('All@20 (%)')}% | 3hop All@5/20={h3_ce.get('All@5 (%)')}%/{h3_ce.get('All@20 (%)')}% | 4hop All@5/20={h4_ce.get('All@5 (%)')}%/{h4_ce.get('All@20 (%)')}%", flush=True)
            for r_item in recs_o:
                if r_item["question_type"] in ("4hop", "3hop") and r_item["all_at_20"] == 1.0 and len(r_item["verified_slots"]) >= 2 and len(solved_4hop_examples) < 16:
                    solved_4hop_examples.append({
                        "qid": r_item["qid"],
                        "question_type": r_item["question_type"],
                        "all_at_5": r_item["all_at_5"],
                        "all_at_20": r_item["all_at_20"],
                        "num_dag_nodes": r_item["num_dag_nodes"],
                        "theta_cycles": r_item["theta_cycles"],
                        "question": r_item["question"],
                        "instantiated_subqueries": r_item["instantiated_subqueries"],
                        "verified_slots": r_item["verified_slots"],
                    })
        ds_ce_cache.clear()

    pooled_ce_cache: Dict[Tuple[str, int], float] = {}
    for ds_name, exs in dataset_examples.items():
        ce_trs_p = p_eng.rerank_with_cross_encoder(ce_model, exs, pooled_traces_cache[ds_name], pooled_ce_cache, top_k_eval=20, ce_batch_size=512)
        agg_p, recs_p = score_v32_traces(exs, ce_trs_p, pooled_mode=True)
        pooled_ablation["2_v3_2_4hop_dag_ca1_ce"][ds_name] = agg_p
        v32_pooled_recs.extend(recs_p)
    pooled_ablation["2_v3_2_4hop_dag_ca1_ce"]["Macro-Average"] = _macro_summary(pooled_ablation["2_v3_2_4hop_dag_ca1_ce"])
    pooled_ce_cache.clear()

    for v in variants:
        open_ablation[v]["Macro-Average"] = _macro_summary(open_ablation[v])

    print("\n================ FINAL BIO-RAG V3.2 SUMMARY ================", flush=True)
    for v in variants:
        mo, mp = open_ablation[v]["Macro-Average"], pooled_ablation[v]["Macro-Average"]
        print(f"==> [{v}] OPEN Macro All@5/20 = {mo['All@5 (%)']}% / {mo['All@20 (%)']}% | POOLED Macro All@5/20 = {mp['All@5 (%)']}% / {mp['All@20 (%)']}%", flush=True)

    failures = [r for r in v32_pooled_recs if r["failure_category"] != "None"]
    failure_counts = dict(Counter(r["failure_category"] for r in failures))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": hw_desc,
        "embed_model": embed_model_name,
        "reranker_model": reranker_model_name,
        "span_reader_model": span_reader_model_name,
        "samples_per_dataset": samples_per_dataset,
        "stage3_decomposer": decomposer_path or "rule_based_regex",
        "v3_2_dag_decomposition_stats": dag_stats,
        "corpus_sizes_unique_passages": corpus_sizes,
        "open_corpus_ablation": open_ablation,
        "pooled_stress_ablation": pooled_ablation,
        "question_type_breakdowns_open_corpus": qtype_open,
        "pooled_v3_2_failure_distribution": failure_counts,
        "solved_3_and_4hop_dag_examples": solved_4hop_examples,
    }
    (out_path / "bio_rag_v3_2_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Bio-RAG v3.2 (5-Stage Multi-Hop DAG Retrieval Pipeline).")
    parser.add_argument("--samples_per_dataset", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./bio_rag_v3_2_results")
    parser.add_argument("--decomposer_path", type=str, default=None, help="Fine-tuned seq2seq decomposer; default uses the rule-based planner.")
    parser.add_argument("--arrow_style", type=str, default="whatis", choices=["whatis", "concat"])
    args = parser.parse_args()
    run_v32_benchmark_suite(
        samples_per_dataset=args.samples_per_dataset,
        seed=args.seed,
        output_dir=args.output_dir,
        decomposer_path=args.decomposer_path,
        arrow_style=args.arrow_style,
    )
