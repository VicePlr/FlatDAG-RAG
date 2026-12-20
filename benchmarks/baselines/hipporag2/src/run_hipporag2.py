"""Official HippoRAG 2 (BAAI/bge-base-en-v1.5 + local vLLM OpenIE/Filter) baseline runner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent.parent.parent
for p in (str(SCRIPT_DIR), str(SCRIPT_DIR.parent.parent), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from FlatDAG import (
    aggregate_metrics,
    compute_mrr,
    compute_ndcg_at_k,
    compute_support_metrics,
    load_2wiki_subset,
    load_hotpotqa_subset,
    load_musique_subset,
)
from hipporag import HippoRAG
from hipporag.utils.config_utils import BaseConfig


def score_ranked_indices(examples, corpus, ranked_indices_list, latency_ms: float):
    """Compute unified retrieval metrics (All@5/@20, Recall@2/@5/@20, MRR, nDCG@5/@20, Support F1@5)."""
    records: List[Dict[str, Any]] = []
    for ex, idxs in zip(examples, ranked_indices_list):
        top2 = [corpus[i].doc_id for i in idxs[:2]]
        top5 = [corpus[i].doc_id for i in idxs[:5]]
        top20 = [corpus[i].doc_id for i in idxs[:20]]
        if ex.is_answerable and ex.gold_doc_ids:
            ng = len(ex.gold_doc_ids)
            rec2 = len(set(top2) & ex.gold_doc_ids) / ng
            rec5 = len(set(top5) & ex.gold_doc_ids) / ng
            rec20 = len(set(top20) & ex.gold_doc_ids) / ng
            all5 = 1.0 if ex.gold_doc_ids.issubset(set(top5)) else 0.0
            all20 = 1.0 if ex.gold_doc_ids.issubset(set(top20)) else 0.0
            mrr = compute_mrr(top20, ex.gold_doc_ids)
            ndcg5 = compute_ndcg_at_k(top20, ex.gold_doc_ids, k=5)
            ndcg20 = compute_ndcg_at_k(top20, ex.gold_doc_ids, k=20)
            _, sup_f1 = compute_support_metrics(top5, ex.gold_doc_ids)
        else:
            rec2 = rec5 = rec20 = all5 = all20 = mrr = ndcg5 = ndcg20 = sup_f1 = 0.0
        records.append({
            "qid": ex.qid,
            "question_type": ex.question_type,
            "subtopology": ex.qid.replace("musique_", "").split("__")[0] if ex.is_answerable else "unanswerable",
            "is_answerable": ex.is_answerable,
            "all_at_5": all5,
            "all_at_20": all20,
            "recall_at_2": rec2,
            "recall_at_5": rec5,
            "recall_at_20": rec20,
            "mrr": mrr,
            "ndcg_at_5": ndcg5,
            "ndcg_at_20": ndcg20,
            "support_f1_at_5": sup_f1,
            "cir_at_5": 0.0,
            "cir_at_20": 0.0,
            "dtr": 0.0,
            "oidr": 0.0,
            "delta_im": 0.0,
            "cycle_all5_lift": 0.0,
            "cycle_all20_lift": 0.0,
            "abstain_tp": 0,
            "abstain_fp": 0,
            "abstain_fn": 0,
            "evidence_confidence": 0.5,
            "theta_cycles": 1,
            "latency_ms": latency_ms,
        })
    overall = aggregate_metrics(records)
    qtype_bd = {
        qt: aggregate_metrics([r for r in records if r["question_type"] == qt])
        for qt in sorted({r["question_type"] for r in records})
        if any(r["question_type"] == qt for r in records)
    }
    sub_bd = {
        st: aggregate_metrics([r for r in records if r["subtopology"] == st])
        for st in ("2hop", "3hop1", "3hop2", "4hop1", "4hop2", "4hop3")
        if any(r["subtopology"] == st for r in records)
    }
    return overall, qtype_bd, sub_bd


def load_dataset(dataset: str, max_samples: int, seed: int):
    registry = {}
    if dataset == "musique":
        return load_musique_subset(registry, max_samples=max_samples, unanswerable_ratio=0.20, seed=seed)
    if dataset == "2wiki":
        return load_2wiki_subset(registry, max_samples=max_samples, seed=seed)
    if dataset == "hotpotqa":
        return load_hotpotqa_subset(registry, max_samples=max_samples, seed=seed)
    raise ValueError(f"Unknown dataset: {dataset}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Official HippoRAG 2 baseline.")
    parser.add_argument("--dataset", choices=["musique", "2wiki", "hotpotqa"], required=True)
    parser.add_argument("--llm_model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    parser.add_argument("--llm_base_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--embedding_model", default="Transformers/BAAI/bge-base-en-v1.5")
    parser.add_argument("--save_dir", default="./hipporag2_work")
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--embedding_batch_size", type=int, default=32)
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--cache_out", default=None, help="Optional Top-20 retrieval cache JSON path")
    parser.add_argument("--index_only", action="store_true", help="Only run offline indexing, save index + timing report, and skip online retrieval")
    parser.add_argument("--retrieve_only", action="store_true", help="Load existing pre-built index from --save_dir and run online retrieval only")
    parser.add_argument("--index_seconds", type=float, default=None, help="Recorded offline index_seconds to store in output JSON when using --retrieve_only")
    args = parser.parse_args()

    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    examples, corpus = load_dataset(args.dataset, max_samples=args.max_samples, seed=args.seed)
    print(f"[HippoRAG 2 | {args.dataset}] Loaded {len(examples):,} queries, {len(corpus):,} passages", flush=True)

    # Deduplicate passage strings uniquely while preserving doc index mapping
    passage_texts: List[str] = []
    text_to_doc_idx: Dict[str, int] = {}
    for idx, p in enumerate(corpus):
        cand = f"{p.title}: {p.text}"
        while cand in text_to_doc_idx:
            cand += " "
        passage_texts.append(cand)
        text_to_doc_idx[cand] = idx

    cfg = BaseConfig(
        save_dir=os.path.join(args.save_dir, args.dataset),
        llm_name=args.llm_model,
        llm_base_url=args.llm_base_url,
        embedding_model_name=args.embedding_model,
        embedding_batch_size=args.embedding_batch_size,
        retrieval_top_k=20,
        linking_top_k=5,
        max_new_tokens=512,
        openie_ner_max_tokens=512,
        openie_triple_max_tokens=1024,
        synonymy_edge_topk=2047,
        synonymy_edge_sim_threshold=0.8,
        damping=0.5,
        passage_node_weight=0.05,
        max_retry_attempts=3,
        openie_max_workers=args.max_workers,
    )

    t_idx0 = time.perf_counter()
    with HippoRAG(global_config=cfg) as hippo:
        if args.retrieve_only:
            t_load0 = time.perf_counter()
            hippo.prepare_retrieval_objects()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            load_sec = round(time.perf_counter() - t_load0, 2)
            index_sec = round(float(args.index_seconds), 2) if args.index_seconds is not None else 0.0
            print(
                f"[HippoRAG 2 | {args.dataset}] Loaded pre-built index in {load_sec:.2f}s "
                f"(recorded offline index_seconds={index_sec:.2f}s)",
                flush=True,
            )
        else:
            hippo.index(docs=passage_texts)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            index_sec = round(time.perf_counter() - t_idx0, 2)
            print(f"[HippoRAG 2 | {args.dataset}] Indexing finished in {index_sec:.2f}s", flush=True)

            if args.index_only:
                def _safe_count(fn):
                    try:
                        return int(fn())
                    except Exception:
                        return None

                graph_vertices = _safe_count(lambda: hippo.graph.vcount())
                graph_edges = _safe_count(lambda: hippo.graph.ecount())
                num_chunks = _safe_count(lambda: len(hippo.chunk_embedding_store.get_all_ids()))
                num_entities = _safe_count(lambda: len(hippo.entity_embedding_store.get_all_ids()))
                num_facts = _safe_count(lambda: len(hippo.fact_embedding_store.get_all_ids()))

                graph_info = None
                try:
                    graph_info = hippo.get_graph_info()
                except Exception as exc:
                    print(f"[HippoRAG 2 | {args.dataset}] Warning: get_graph_info failed: {exc}", flush=True)

                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "baseline": "hipporag2",
                    "mode": "offline_index_only",
                    "label": f"Official HippoRAG 2 ({args.embedding_model.removeprefix('Transformers/')} + {args.llm_model})",
                    "dataset": args.dataset,
                    "num_queries": len(examples),
                    "corpus_passages": len(corpus),
                    "num_indexed_chunks": num_chunks,
                    "num_entities": num_entities,
                    "num_facts": num_facts,
                    "graph_vertices": graph_vertices,
                    "graph_edges": graph_edges,
                    "index_seconds": index_sec,
                    "save_dir": os.path.join(args.save_dir, args.dataset),
                    "graph_info": graph_info,
                }
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                print(
                    f"[HippoRAG 2 | {args.dataset}] OFFLINE INDEX ONLY COMPLETE | "
                    f"Index={index_sec}s | V={graph_vertices} | E={graph_edges} | "
                    f"Entities={num_entities} | Facts={num_facts} -> {out_path}",
                    flush=True,
                )
                return

        queries = [ex.question for ex in examples]
        t_ret0 = time.perf_counter()
        solutions = hippo.retrieve(queries=queries, num_to_retrieve=20)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ret_ms = round((time.perf_counter() - t_ret0) * 1000.0 / max(1, len(examples)), 2)

    ranked_indices: List[List[int]] = []
    for sol in solutions:
        idxs = [text_to_doc_idx[d] for d in sol.docs if d in text_to_doc_idx]
        ranked_indices.append(idxs)

    overall, qtype_bd, sub_bd = score_ranked_indices(examples, corpus, ranked_indices, latency_ms=ret_ms)
    print(
        f"[HippoRAG 2 | {args.dataset}] All@5={overall['All@5 (%)']}% | R@5={overall['Recall@5 (%)']}% | "
        f"All@20={overall['All@20 (%)']}% | MRR={overall['MRR (%)']}% | Index={index_sec}s | Ret={ret_ms}ms/q",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline": "hipporag2",
        "label": f"Official HippoRAG 2 ({args.embedding_model.removeprefix('Transformers/')} + {args.llm_model})",
        "dataset": args.dataset,
        "num_queries": len(examples),
        "corpus_passages": len(corpus),
        "index_seconds": index_sec,
        "online_retrieval_ms_per_q": ret_ms,
        "overall": overall,
        "question_type_breakdown": qtype_bd,
        "subtopology_breakdown": sub_bd,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved result -> {out_path}", flush=True)

    if args.cache_out:
        cache_items = [
            {
                "qid": ex.qid,
                "question": ex.question,
                "answers": ex.answers,
                "is_answerable": ex.is_answerable,
                "question_type": ex.question_type,
                "subtopology": ex.qid.replace("musique_", "").split("__")[0] if ex.is_answerable else "unanswerable",
                "top_passages": [
                    {"doc_id": corpus[i].doc_id, "title": corpus[i].title, "text": corpus[i].text}
                    for i in idxs[:20]
                ],
            }
            for ex, idxs in zip(examples, ranked_indices)
        ]
        c_path = Path(args.cache_out)
        c_path.parent.mkdir(parents=True, exist_ok=True)
        c_path.write_text(
            json.dumps({"system": payload["label"], "dataset": args.dataset, "items": cache_items}),
            encoding="utf-8",
        )
        print(f"Saved Top-20 cache -> {c_path}", flush=True)


if __name__ == "__main__":
    main()
