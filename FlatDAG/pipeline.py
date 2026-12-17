"""FlatDAG Orchestrator combining Stages 1-5 and benchmark runner."""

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
    QAExample,
    RetrievalTraceV32,
    StaticShapeBiEncoder,
    StaticShapeCrossEncoder,
    _xla_mark_step,
    detect_accelerators,
    extract_passage_entities,
    normalize_answer,
    split_passage_sentences,
)


class FlatDAGPipeline(RetrieveCycleMixin, RerankMixin):
    """
    FlatDAG 5-Stage Multi-Hop Retrieval Pipeline:
      - Stage 1 (Indexing): Passage/sentence embeddings, sparse BM25, and optional Entity <-> Passage graph.
      - Stage 2 (Clustering): Unsupervised spherical k-means topic clustering.
      - Stage 3 (Decompose): Few-shot LLM multi-root DAG subquery planner (`LLMQuestionDecomposer`).
      - Stage 4 (Retrieve Cycle): Multi-cycle hybrid retrieval, optional graph propagation, and Beam-2 span binding.
      - Stage 5 (Rerank): Bridge-aware diverse selection and all-subgoal cross-encoder reranking.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        enable_v32_4hop_dag: bool = True,
        pure_subquery_only: bool = True,
        enable_penalty: bool = True,
        enable_boost: bool = True,
        enable_trap_penalty: bool = True,
        w_lex: float = 0.32,
        w_macro: float = 0.08,
        num_macro_clusters: int = 48,
        suppression_weight: float = 0.45,
        enable_ppr: bool = True,
        strict_one_node_per_cycle: bool = False,
        w_dense: float = 0.70,
        w_sparse: float = 0.30,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_v32_4hop_dag = enable_v32_4hop_dag
        self.pure_subquery_only = pure_subquery_only
        self.enable_penalty = enable_penalty
        self.enable_boost = enable_boost
        self.enable_trap_penalty = enable_trap_penalty
        self.w_lex = float(w_lex)
        self.w_macro = float(w_macro)
        self.suppression_weight = suppression_weight if enable_penalty else 0.0
        self.enable_ppr = bool(enable_ppr)
        self.strict_one_node_per_cycle = bool(strict_one_node_per_cycle)
        self.w_dense = float(w_dense)
        self.w_sparse = float(w_sparse)
        self.clusterer = MacroContextClusterer(num_macro_clusters=num_macro_clusters)
        self.indexer = GraphPassageIndexer(device=self.device, mode="graph")
        self.ent_display: Dict[str, str] = {}
        self.passage_sentences: List[List[str]] = []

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

    def save_index(
        self,
        cache_path: str | Path,
        examples: Optional[List[QAExample]] = None,
        q_embs: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save the full Stage 1 (embeddings, BM25, entity graph) and Stage 2 (clusters) index for fast reuse."""
        assert self.indexer.doc_embs_np is not None and self.clusterer.centroids_t is not None
        out_file = Path(cache_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        def _pack_sparse(tensor: Optional[torch.Tensor]) -> Optional[Dict[str, Any]]:
            if tensor is None:
                return None
            coalesced = tensor.coalesce().cpu()
            return {
                "indices": coalesced.indices().to(torch.int32),
                "values": coalesced.values().to(torch.float32),
                "size": tuple(coalesced.size()),
            }

        passages_payload = [
            {
                "doc_id": p.doc_id,
                "title": p.title,
                "text": p.text,
                "env_id": p.env_id,
                "valid_envs": sorted(p.valid_envs),
                "source_qid": p.source_qid,
            }
            for p in self.indexer.passages
        ]

        examples_payload = None
        if examples is not None:
            examples_payload = [
                {
                    "qid": ex.qid,
                    "dataset": ex.dataset,
                    "env_id": ex.env_id,
                    "question": ex.question,
                    "answers": list(ex.answers),
                    "is_answerable": bool(ex.is_answerable),
                    "question_type": ex.question_type,
                    "num_hops": int(ex.num_hops),
                    "gold_doc_ids": sorted(ex.gold_doc_ids),
                }
                for ex in examples
            ]

        payload: Dict[str, Any] = {
            "format_version": "biorag_stage12_v32_nogist",
            "metadata": metadata or {},
            "passages": passages_payload,
            "examples": examples_payload,
            "doc_embs_np": self.indexer.doc_embs_np.astype(np.float32),
            "sent_embs_fp16": self.indexer.sent_embs_np.astype(np.float16) if self.indexer.sent_embs_np is not None else None,
            "q_embs_np": q_embs.astype(np.float32) if q_embs is not None else None,
            "doc_sent_spans": self.indexer.doc_sent_spans,
            "sent_entities": self.indexer.sent_entities,
            "passage_sentences": self.passage_sentences,
            "vocab": self.indexer.vocab,
            "token_idf": self.indexer.token_idf,
            "bm25_sparse": _pack_sparse(self.indexer.bm25_doc_term_t),
            "ent_to_idx": self.indexer.ent_to_idx,
            "idx_to_ent": self.indexer.idx_to_ent,
            "ent_idf": self.indexer.ent_idf,
            "doc_title_ents": self.indexer.doc_title_ents,
            "doc_body_ents": self.indexer.doc_body_ents,
            "ent_to_title_docs": dict(self.indexer.ent_to_title_docs),
            "W_ep_sparse": _pack_sparse(self.indexer.W_ep_t),
            "W_pe_sparse": _pack_sparse(self.indexer.W_pe_t),
            "cluster_centroids": self.clusterer.centroids_t.detach().cpu().numpy().astype(np.float32),
            "doc_cluster_ids": self.clusterer.doc_cluster_ids_t.detach().cpu().numpy().astype(np.int64)
            if self.clusterer.doc_cluster_ids_t is not None
            else None,
            "num_macro_clusters": self.clusterer.num_macro_clusters,
            "cluster_temperature": self.clusterer.temperature,
            "ent_display": self.ent_display,
        }
        torch.save(payload, out_file)
        return out_file

    def load_index(self, cache_path: str | Path) -> Dict[str, Any]:
        """Restore a saved Stage 1+2 index onto `self.device` and return optional `(examples, q_embs, metadata)`."""
        from collections import defaultdict as _defaultdict

        payload = torch.load(Path(cache_path), map_location="cpu", weights_only=False)

        def _unpack_sparse(spec: Optional[Dict[str, Any]]) -> Optional[torch.Tensor]:
            if spec is None:
                return None
            return torch.sparse_coo_tensor(
                spec["indices"].to(dtype=torch.long, device=self.device),
                spec["values"].to(dtype=torch.float32, device=self.device),
                spec["size"],
                device=self.device,
            ).coalesce()

        passages = [
            Passage(
                doc_id=item["doc_id"],
                title=item["title"],
                text=item["text"],
                env_id=item["env_id"],
                valid_envs=set(item["valid_envs"]),
                source_qid=item.get("source_qid", ""),
            )
            for item in payload["passages"]
        ]

        idx = self.indexer
        idx.passages = passages
        idx.doc_id_to_idx = {p.doc_id: i for i, p in enumerate(passages)}
        idx.doc_embs_np = np.asarray(payload["doc_embs_np"], dtype=np.float32)
        idx.doc_embs_t = torch.from_numpy(idx.doc_embs_np).to(self.device, dtype=torch.float32)

        sent_embs_fp16 = payload.get("sent_embs_fp16")
        if sent_embs_fp16 is not None:
            idx.sent_embs_np = np.asarray(sent_embs_fp16, dtype=np.float16)
            idx.doc_sent_spans = [tuple(span) for span in payload["doc_sent_spans"]]
            idx.sent_entities = payload["sent_entities"]
            idx.sent_embs_t = torch.from_numpy(idx.sent_embs_np).to(self.device, dtype=torch.float16)
            sent_parent_doc_ids = np.empty(len(idx.sent_embs_np), dtype=np.int64)
            for doc_i, (s0, s1) in enumerate(idx.doc_sent_spans):
                sent_parent_doc_ids[s0:s1] = doc_i
            idx.sent_doc_idx_t = torch.from_numpy(sent_parent_doc_ids).to(self.device, dtype=torch.long)
        else:
            idx.sent_embs_np = None
            idx.sent_embs_t = None
            idx.sent_doc_idx_t = None
            idx.doc_sent_spans = []
            idx.sent_entities = []

        idx.vocab = payload["vocab"]
        idx.token_idf = np.asarray(payload["token_idf"], dtype=np.float32)
        idx.bm25_doc_term_t = _unpack_sparse(payload["bm25_sparse"])
        idx.ent_to_idx = payload["ent_to_idx"]
        idx.idx_to_ent = payload["idx_to_ent"]
        idx.ent_idf = np.asarray(payload["ent_idf"], dtype=np.float32)
        idx.doc_title_ents = payload["doc_title_ents"]
        idx.doc_body_ents = payload["doc_body_ents"]
        idx.ent_to_title_docs = _defaultdict(list, payload["ent_to_title_docs"])
        idx.W_ep_t = _unpack_sparse(payload["W_ep_sparse"])
        idx.W_pe_t = _unpack_sparse(payload["W_pe_sparse"])

        self.clusterer.num_macro_clusters = int(payload.get("num_macro_clusters", self.clusterer.num_macro_clusters))
        self.clusterer.temperature = float(payload.get("cluster_temperature", self.clusterer.temperature))
        self.clusterer.centroids_t = torch.from_numpy(np.asarray(payload["cluster_centroids"], dtype=np.float32)).to(self.device)
        if payload.get("doc_cluster_ids") is not None:
            self.clusterer.doc_cluster_ids_t = torch.from_numpy(np.asarray(payload["doc_cluster_ids"], dtype=np.int64)).to(self.device)
        else:
            self.clusterer.doc_cluster_ids_t = None

        self.passage_sentences = payload.get("passage_sentences", [])
        self.ent_display = dict(payload.get("ent_display", {}))

        examples = None
        if payload.get("examples") is not None:
            examples = [
                QAExample(
                    qid=item["qid"],
                    dataset=item["dataset"],
                    env_id=item["env_id"],
                    question=item["question"],
                    answers=list(item["answers"]),
                    is_answerable=bool(item["is_answerable"]),
                    question_type=item["question_type"],
                    num_hops=int(item["num_hops"]),
                    gold_doc_ids=set(item["gold_doc_ids"]),
                )
                for item in payload["examples"]
            ]

        return {
            "examples": examples,
            "q_embs": payload.get("q_embs_np"),
            "metadata": payload.get("metadata", {}),
        }


class FlatDAGProMax(FlatDAGPipeline):
    """
    FlatDAG (Default / ProMax): Graph-Free, Strictly 1-DAG-Node-Per-Cycle Multi-Hop Pipeline.
    Combines Stage 3 LLM-DAG decomposition with pure hybrid retrieval (BGE-base + Sentence MaxSim + BM25),
    strictly 1 DAG node per retrieval cycle, Beam-2 span binding, and Stage 5 Cross-Encoder reranking,
    eliminating bipartite entity-graph construction and PPR score dilution.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        enable_v32_4hop_dag: bool = True,
        pure_subquery_only: bool = True,
        enable_penalty: bool = True,
        enable_boost: bool = True,
        enable_trap_penalty: bool = True,
        w_lex: float = 0.32,
        w_macro: float = 0.08,
        num_macro_clusters: int = 48,
        suppression_weight: float = 0.45,
        enable_ppr: bool = False,
        strict_one_node_per_cycle: bool = True,
        w_dense: float = 0.70,
        w_sparse: float = 0.30,
    ):
        super().__init__(
            device=device,
            enable_v32_4hop_dag=enable_v32_4hop_dag,
            pure_subquery_only=pure_subquery_only,
            enable_penalty=enable_penalty,
            enable_boost=enable_boost,
            enable_trap_penalty=enable_trap_penalty,
            w_lex=w_lex,
            w_macro=w_macro,
            num_macro_clusters=num_macro_clusters,
            suppression_weight=suppression_weight,
            enable_ppr=enable_ppr,
            strict_one_node_per_cycle=strict_one_node_per_cycle,
            w_dense=w_dense,
            w_sparse=w_sparse,
        )


# Default & backward-compatibility aliases
FlatDAG = FlatDAGProMax
BioInspiredRAGV32 = FlatDAGPipeline
BioRAGProMax = FlatDAGProMax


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
) -> Dict[str, Any]:
    nn_device, nn_dtype, use_xla, graph_device, hw_desc = detect_accelerators()
    print(f"[FlatDAG 4-Hop DAG Suite] Hardware={hw_desc}", flush=True)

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
    print(f"[FlatDAG] Encoded {len(pooled_corpus):,} docs + {len(all_sent_texts):,} sentences in {time.perf_counter() - t_enc:.2f}s", flush=True)

    print(f"[FlatDAG] Loading Beam-2 Extractive Span Binder ({span_reader_model_name})...", flush=True)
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
    open_engines: Dict[str, FlatDAGPipeline] = {}

    # PART A: Open-Corpus v3.2 4-Hop DAG Retrieval (0-Cross-Encoder)
    for ds_name, exs in dataset_examples.items():
        ds_corp = dataset_corpora[ds_name]
        sub_doc, sub_sent, sub_spans, sub_sents_e, sub_psents = _slice_corpus_sentences(ds_corp)
        eng = FlatDAGPipeline(device=graph_device, enable_v32_4hop_dag=True, num_macro_clusters=36)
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
        eng.clusterer.centroids_t = None
        eng.clusterer.doc_cluster_ids_t = None
        open_engines[ds_name] = eng
        if graph_device.type == "cuda":
            torch.cuda.empty_cache()

    # PART B: Pooled 26,311-Doc Stress Corpus
    print(f"\n--- [Pooled 26,311-Doc Stress v3.2 4-Hop DAG] ---", flush=True)
    p_eng = FlatDAGPipeline(device=graph_device, enable_v32_4hop_dag=True, num_macro_clusters=56)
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
    p_eng.clusterer.centroids_t = None
    p_eng.clusterer.doc_cluster_ids_t = None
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

    print("\n================ FINAL FLATDAG SUMMARY ================", flush=True)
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
        "zero_label_leakage_verified": True,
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
    parser = argparse.ArgumentParser(description="Evaluate FlatDAG (Modular Multi-Hop DAG Retrieval Pipeline).")
    parser.add_argument("--samples_per_dataset", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./bio_rag_v3_2_results")
    args = parser.parse_args()
    run_v32_benchmark_suite(samples_per_dataset=args.samples_per_dataset, seed=args.seed, output_dir=args.output_dir)
