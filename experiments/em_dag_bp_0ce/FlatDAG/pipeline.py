"""FlatDAG Orchestrator combining Stages 1-4 (Indexing -> Decompose -> Retrieve -> Rerank) and benchmark runner."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .stage1_indexing import (
    FlatPassageIndexer,
    load_2wiki_subset,
    load_hotpotqa_subset,
    load_musique_subset,
)
from .stage3_retrieve import NeuralSpanBinderBeam2, RetrieveCycleMixin
from .stage4_rerank import RerankMixin, aggregate_metrics, score_traces
from .types import (
    _PAREN_DISAMBIG_RE,
    Passage,
    QAExample,
    RetrievalTrace,
    StaticShapeBiEncoder,
    StaticShapeCrossEncoder,
    _xla_mark_step,
    detect_accelerators,
    normalize_answer,
    split_passage_sentences,
)


class FlatDAGPipeline(RetrieveCycleMixin, RerankMixin):
    """
    FlatDAG-RAG: Graph-Free, Strictly 1-DAG-Node-Per-Cycle Multi-Hop Retrieval Pipeline:
      - Stage 1 (Flat Indexing): Dense passage/sentence embeddings, sparse BM25, and title lookup (zero graph).
      - Stage 2 (Decompose): Few-shot LLM query-side DAG planner (`LLMQuestionDecomposer`).
      - Stage 3 (Retrieve): Strictly 1-DAG-node-per-cycle flat hybrid retrieval + Beam-2 extractive span binding.
      - Stage 4 (Rerank): Bridge-aware diverse selection and all-subgoal Cross-Encoder reranking.
      - Stage 5 (Reader & Judge): CoT LLM Reader & Semantic Equivalence Judge (`stage5_llm_judge`).
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        strict_one_node_per_cycle: bool = True,
        w_dense: float = 0.70,
        w_sparse: float = 0.30,
        **_legacy_kwargs: Any,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.strict_one_node_per_cycle = bool(strict_one_node_per_cycle)
        self.w_dense = float(w_dense)
        self.w_sparse = float(w_sparse)
        self.indexer = FlatPassageIndexer(device=self.device)
        self.ent_display: Dict[str, str] = {}
        self.passage_sentences: List[List[str]] = []

    def index_corpus(
        self,
        passages: List[Passage],
        precomputed_doc_embs: np.ndarray,
        precomputed_sent_embs_fp16: Optional[np.ndarray] = None,
        doc_sent_spans: Optional[List[Tuple[int, int]]] = None,
        sent_entities: Optional[List[List[str]]] = None,
        passage_sentences: Optional[List[List[str]]] = None,
    ) -> None:
        """Run Stage 1 flat hybrid indexing (dense, sentence MaxSim, BM25, and title lookup)."""
        self.indexer.index_passages(
            passages,
            precomputed_doc_embs,
            precomputed_sent_embs_fp16=precomputed_sent_embs_fp16,
            doc_sent_spans=doc_sent_spans,
            sent_entities=sent_entities,
        )
        self.passage_sentences = passage_sentences or []

        # Cache original surface casing for corpus titles (used if SQuAD2 abstains on a deep hop)
        self.ent_display.clear()
        for passage in passages:
            clean_title = _PAREN_DISAMBIG_RE.sub("", passage.title).strip()
            norm_title = normalize_answer(clean_title)
            if norm_title and norm_title not in self.ent_display:
                self.ent_display[norm_title] = clean_title
            full_norm = normalize_answer(passage.title)
            if full_norm and full_norm not in self.ent_display:
                self.ent_display[full_norm] = passage.title.strip()

    def save_index(
        self,
        cache_path: str | Path,
        examples: Optional[List[QAExample]] = None,
        q_embs: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save the Stage 1 flat hybrid index (embeddings, BM25, title lookup) for fast reuse."""
        assert self.indexer.doc_embs_np is not None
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

        examples_payload = (
            [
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
            if examples is not None
            else None
        )

        payload: Dict[str, Any] = {
            "format_version": "flatdag_stage1_flat_v1",
            "metadata": metadata or {},
            "passages": passages_payload,
            "examples": examples_payload,
            "doc_embs_np": self.indexer.doc_embs_np.astype(np.float32),
            "sent_embs_fp16": self.indexer.sent_embs_np.astype(np.float16) if self.indexer.sent_embs_np is not None else None,
            "q_embs_np": q_embs.astype(np.float32) if q_embs is not None else None,
            "doc_sent_spans": self.indexer.doc_sent_spans,
            "passage_sentences": self.passage_sentences,
            "vocab": self.indexer.vocab,
            "token_idf": self.indexer.token_idf,
            "bm25_sparse": _pack_sparse(self.indexer.bm25_doc_term_t),
            "ent_display": self.ent_display,
        }
        torch.save(payload, out_file)
        return out_file

    def load_index(self, cache_path: str | Path) -> Dict[str, Any]:
        """Restore a saved Stage 1 flat index (or legacy cache, ignoring obsolete graph/cluster fields)."""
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
            idx.sent_embs_t = torch.from_numpy(idx.sent_embs_np).to(self.device, dtype=torch.float16)
            parent_doc_ids = np.empty(len(idx.sent_embs_np), dtype=np.int64)
            for doc_i, (s0, s1) in enumerate(idx.doc_sent_spans):
                parent_doc_ids[s0:s1] = doc_i
            idx.sent_doc_idx_t = torch.from_numpy(parent_doc_ids).to(self.device, dtype=torch.long)
        else:
            idx.sent_embs_np = None
            idx.sent_embs_t = None
            idx.sent_doc_idx_t = None
            idx.doc_sent_spans = []

        idx.vocab = payload["vocab"]
        idx.token_idf = np.asarray(payload["token_idf"], dtype=np.float32)
        idx.bm25_doc_term_t = _unpack_sparse(payload["bm25_sparse"])
        idx._build_title_lookup(passages)

        self.passage_sentences = payload.get("passage_sentences", [])
        self.ent_display = dict(payload.get("ent_display", {}))

        examples = (
            [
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
            if payload.get("examples") is not None
            else None
        )

        return {
            "examples": examples,
            "q_embs": payload.get("q_embs_np"),
            "metadata": payload.get("metadata", {}),
        }


# Default & backward-compatibility aliases
FlatDAG = FlatDAGPipeline
FlatDAGProMax = FlatDAGPipeline
BioInspiredRAGV32 = FlatDAGPipeline
BioRAGProMax = FlatDAGPipeline


# ---------------------------------------------------------------------------
# Multi-Benchmark Evaluation Runner
# ---------------------------------------------------------------------------


def _macro_summary(ds_map: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    keys = list(ds_map["HotpotQA"].keys())
    return {
        k: (
            ds_map["MuSiQue"][k]
            if k in ("Abstention F1 (%)", "Abstention AUROC (%)")
            else round(
                float(np.mean([ds_map[d][k] for d in ("HotpotQA", "2WikiMultiHopQA", "MuSiQue")])),
                4 if k == "Delta_IM" else 2,
            )
        )
        for k in keys
    }


def run_benchmark_suite(
    samples_per_dataset: int = 1000,
    embed_model_name: str = "BAAI/bge-base-en-v1.5",
    reranker_model_name: str = "BAAI/bge-reranker-base",
    span_reader_model_name: str = "deepset/roberta-base-squad2",
    seed: int = 42,
    output_dir: str = "./flatdag_results",
) -> Dict[str, Any]:
    """Run FlatDAG-RAG (0-CE and +CA1-CE) across HotpotQA, 2WikiMultiHopQA, MuSiQue, and Pooled Stress."""
    nn_device, nn_dtype, use_xla, sparse_device, hw_desc = detect_accelerators()
    print(f"[FlatDAG-RAG Suite] Hardware={hw_desc}", flush=True)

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
    global_passage_sents: List[List[str]] = []
    for p in pooled_corpus:
        sents = split_passage_sentences(p.text, max_sents=8)
        global_passage_sents.append(sents)
        s0 = len(all_sent_texts)
        for s_str in sents:
            all_sent_texts.append(f"{p.title}: {s_str}")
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

    span_binder = NeuralSpanBinderBeam2(
        model_name=span_reader_model_name, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla
    )

    def _slice_corpus(sub_corpus: List[Passage]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], List[List[str]]]:
        positions = [global_id_to_pos[p.doc_id] for p in sub_corpus]
        sent_chunks, spans, p_sents = [], [], []
        cursor = 0
        for gpos in positions:
            gs0, gs1 = global_sent_spans[gpos]
            sent_chunks.append(pooled_sent_embs_fp16[gs0:gs1])
            spans.append((cursor, cursor + (gs1 - gs0)))
            p_sents.append(global_passage_sents[gpos])
            cursor += gs1 - gs0
        return pooled_embs[positions], np.concatenate(sent_chunks, axis=0), spans, p_sents

    variants = ["flatdag_0ce", "flatdag_ca1_ce"]
    open_results: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in variants}
    pooled_results: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in variants}
    qtype_open: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"HotpotQA": {}, "2WikiMultiHopQA": {}, "MuSiQue": {}}
    open_traces: Dict[str, List[RetrievalTrace]] = {}
    open_engines: Dict[str, FlatDAGPipeline] = {}

    # Stage 1-3: Open-Corpus 0-CE Retrieval
    for ds_name, exs in dataset_examples.items():
        ds_corp = dataset_corpora[ds_name]
        sub_doc, sub_sent, sub_spans, sub_psents = _slice_corpus(ds_corp)
        eng = FlatDAGPipeline(device=sparse_device)
        eng.index_corpus(ds_corp, sub_doc, sub_sent, sub_spans, passage_sentences=sub_psents)
        trs = eng.retrieve_batch(exs, q_embs_by_ds[ds_name], embedder=embedder, span_binder=span_binder, top_k_eval=20)
        agg, recs = score_traces(exs, trs, pooled_mode=False)
        open_results["flatdag_0ce"][ds_name] = agg
        open_traces[ds_name] = trs
        qtype_open[ds_name]["flatdag_0ce"] = {
            qt: aggregate_metrics([r for r in recs if r["question_type"] == qt])
            for qt in sorted({r["question_type"] for r in recs})
        }
        print(f"  [Open 0-CE | {ds_name}] All@5={agg['All@5 (%)']}% | All@20={agg['All@20 (%)']}% | MRR={agg['MRR (%)']}%", flush=True)
        eng.indexer.release_device_tensors()
        open_engines[ds_name] = eng
        if sparse_device.type == "cuda":
            torch.cuda.empty_cache()

    # Pooled Stress Corpus (0-CE)
    p_eng = FlatDAGPipeline(device=sparse_device)
    p_eng.index_corpus(pooled_corpus, pooled_embs, pooled_sent_embs_fp16, global_sent_spans, passage_sentences=global_passage_sents)
    pooled_traces: Dict[str, List[RetrievalTrace]] = {}
    for ds_name, exs in dataset_examples.items():
        trs = p_eng.retrieve_batch(exs, q_embs_by_ds[ds_name], embedder=embedder, span_binder=span_binder, top_k_eval=20)
        agg, _ = score_traces(exs, trs, pooled_mode=True)
        pooled_results["flatdag_0ce"][ds_name] = agg
        pooled_traces[ds_name] = trs
    pooled_results["flatdag_0ce"]["Macro-Average"] = _macro_summary(pooled_results["flatdag_0ce"])
    p_eng.indexer.release_device_tensors()

    del embedder, span_binder
    gc.collect()
    _xla_mark_step(use_xla)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 4: All-Subgoal Cross-Encoder Reranking
    ce_model = StaticShapeCrossEncoder(
        reranker_model_name, max_length=256, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla
    )
    pooled_recs_all: List[Dict[str, Any]] = []

    for ds_name, exs in dataset_examples.items():
        ce_cache: Dict[Tuple[str, int], float] = {}
        ce_trs = open_engines[ds_name].rerank_with_cross_encoder(ce_model, exs, open_traces[ds_name], ce_cache, top_k_eval=20)
        agg_o, recs_o = score_traces(exs, ce_trs, pooled_mode=False)
        open_results["flatdag_ca1_ce"][ds_name] = agg_o
        qtype_open[ds_name]["flatdag_ca1_ce"] = {
            qt: aggregate_metrics([r for r in recs_o if r["question_type"] == qt])
            for qt in sorted({r["question_type"] for r in recs_o})
        }
        print(f"  [Open +CA1-CE | {ds_name}] All@5={agg_o['All@5 (%)']}% | All@20={agg_o['All@20 (%)']}% | MRR={agg_o['MRR (%)']}%", flush=True)

    pooled_ce_cache: Dict[Tuple[str, int], float] = {}
    for ds_name, exs in dataset_examples.items():
        ce_trs_p = p_eng.rerank_with_cross_encoder(ce_model, exs, pooled_traces[ds_name], pooled_ce_cache, top_k_eval=20)
        agg_p, recs_p = score_traces(exs, ce_trs_p, pooled_mode=True)
        pooled_results["flatdag_ca1_ce"][ds_name] = agg_p
        pooled_recs_all.extend(recs_p)
    pooled_results["flatdag_ca1_ce"]["Macro-Average"] = _macro_summary(pooled_results["flatdag_ca1_ce"])

    for v in variants:
        open_results[v]["Macro-Average"] = _macro_summary(open_results[v])

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": hw_desc,
        "embed_model": embed_model_name,
        "reranker_model": reranker_model_name,
        "span_reader_model": span_reader_model_name,
        "samples_per_dataset": samples_per_dataset,
        "corpus_sizes_unique_passages": corpus_sizes,
        "open_corpus_results": open_results,
        "pooled_stress_results": pooled_results,
        "question_type_breakdowns_open_corpus": qtype_open,
        "pooled_failure_distribution": dict(Counter(r["failure_category"] for r in pooled_recs_all if r["failure_category"] != "None")),
    }
    (out_path / "flatdag_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# Backward-compatible alias
run_v32_benchmark_suite = run_benchmark_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FlatDAG-RAG (Graph-Free Multi-Hop DAG Retrieval Pipeline).")
    parser.add_argument("--samples_per_dataset", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./flatdag_results")
    args = parser.parse_args()
    run_benchmark_suite(samples_per_dataset=args.samples_per_dataset, seed=args.seed, output_dir=args.output_dir)
