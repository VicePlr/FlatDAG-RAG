"""Official GFM-RAG (OpenIE + pretrained rmanluo/GFM-RAG-8M GNN inference) baseline runner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch
from tqdm import tqdm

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
from gfmrag import GFMRetriever
from gfmrag.graph_index_construction.entity_linking_model import DPRELModel
from gfmrag.graph_index_construction.graph_constructors import KGConstructor
from gfmrag.graph_index_construction.ner_model import LLMNERModel
from gfmrag.graph_index_construction.openie_model import LLMOPENIEModel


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
    parser = argparse.ArgumentParser(description="Run Official GFM-RAG (OpenIE + GNN) baseline.")
    parser.add_argument("--dataset", choices=["musique", "2wiki", "hotpotqa"], required=True)
    parser.add_argument("--model_path", default="rmanluo/GFM-RAG-8M")
    parser.add_argument("--llm_api", default="vllm")
    parser.add_argument("--llm_model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    parser.add_argument("--llm_base_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--el_model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--el_batch_size", type=int, default=128)
    parser.add_argument("--save_dir", default="./gfm_rag_work")
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_processes", type=int, default=32)
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--cache_out", default=None, help="Optional Top-20 retrieval cache JSON path")
    parser.add_argument("--index_only", action="store_true", help="Only run offline indexing and skip online retrieval")
    parser.add_argument("--retrieve_only", action="store_true", help="Load existing pre-built index and run online GNN retrieval only")
    parser.add_argument("--index_seconds", type=float, default=None, help="Recorded offline index_seconds when using --retrieve_only")
    parser.add_argument("--prior_index_seconds", type=float, default=0.0, help="Prior offline indexing seconds to add when resuming from cached OpenIE")
    args = parser.parse_args()

    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    os.environ["OPENAI_BASE_URL"] = args.llm_base_url

    examples, corpus = load_dataset(args.dataset, max_samples=args.max_samples, seed=args.seed)
    print(f"[GFM-RAG | {args.dataset}] Loaded {len(examples):,} queries, {len(corpus):,} passages", flush=True)

    # Prepare raw/documents.json with unique doc_id keys and unique text values (title + text)
    data_dir = Path(args.save_dir)
    raw_dir = data_dir / args.dataset / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    doc_id_to_idx: Dict[str, int] = {}
    documents: Dict[str, str] = {}
    seen_texts = set()
    for idx, p in enumerate(corpus):
        doc_id_to_idx[p.doc_id] = idx
        cand = f"{p.title}\n{p.text}"
        while cand in seen_texts:
            cand += " "
        seen_texts.add(cand)
        documents[p.doc_id] = cand
    docs_json = raw_dir / "documents.json"
    if not docs_json.exists():
        docs_json.write_text(json.dumps(documents, ensure_ascii=False), encoding="utf-8")

    el_model = DPRELModel(
        model_name=args.el_model,
        root=str(data_dir / "tmp" / "el_cache"),
        use_cache=True,
        normalize=True,
        batch_size=args.el_batch_size,
    )
    ner_model = LLMNERModel(
        llm_api=args.llm_api,
        model_name=args.llm_model,
        max_tokens=512,
    )
    graph_constructor = None
    if not args.retrieve_only:
        openie_model = LLMOPENIEModel(
            llm_api=args.llm_api,
            model_name=args.llm_model,
            max_ner_tokens=512,
            max_triples_tokens=1024,
        )
        graph_constructor = KGConstructor(
            open_ie_model=openie_model,
            el_model=el_model,
            root=str(data_dir / "tmp" / "kg_construction"),
            num_processes=args.num_processes,
            cosine_sim_edges=True,
            threshold=0.8,
            max_sim_neighbors=100,
            add_title=False,  # title already prepended in documents.json
            force=False,
        )

    t_idx0 = time.perf_counter()
    retriever = GFMRetriever.from_index(
        data_dir=str(data_dir),
        data_name=args.dataset,
        model_path=args.model_path,
        ner_model=ner_model,
        el_model=el_model,
        graph_constructor=graph_constructor,
        force_reindex=False,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_idx = round(time.perf_counter() - t_idx0, 2)
    if args.retrieve_only and args.index_seconds is not None:
        index_sec = round(float(args.index_seconds), 2)
    else:
        index_sec = round(elapsed_idx + float(args.prior_index_seconds), 2)

    num_nodes = int(retriever.graph.num_nodes)
    num_edges = int(retriever.graph.num_edges)
    num_relations = int(retriever.graph.num_relations)
    num_doc_nodes = int(len(retriever.graph.nodes_by_type.get("document", [])))
    print(
        f"[GFM-RAG | {args.dataset}] Index ready in {elapsed_idx:.2f}s "
        f"(recorded={index_sec:.2f}s | V={num_nodes:,} | E={num_edges:,} | R={num_relations:,} | Docs={num_doc_nodes:,})",
        flush=True,
    )

    if args.index_only:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "baseline": "gfm_rag",
            "mode": "offline_index_only",
            "label": f"Official GFM-RAG ({args.model_path} + {args.llm_model})",
            "dataset": args.dataset,
            "num_queries": len(examples),
            "corpus_passages": len(corpus),
            "graph_vertices": num_nodes,
            "graph_edges": num_edges,
            "graph_relations": num_relations,
            "num_doc_nodes": num_doc_nodes,
            "index_seconds": index_sec,
            "save_dir": str(data_dir / args.dataset),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[GFM-RAG | {args.dataset}] OFFLINE INDEX ONLY COMPLETE -> {out_path}", flush=True)
        return

    # Online GNN retrieval across all queries
    t_ret0 = time.perf_counter()
    ranked_indices: List[List[int]] = []
    for ex in tqdm(examples, desc=f"GFM-RAG retrieve ({args.dataset})"):
        res = retriever.retrieve(ex.question, top_k=20, target_types=["document"])
        doc_hits = res.get("document", [])
        idxs = [doc_id_to_idx[item["id"]] for item in doc_hits if item["id"] in doc_id_to_idx]
        ranked_indices.append(idxs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ret_ms = round((time.perf_counter() - t_ret0) * 1000.0 / max(1, len(examples)), 2)

    overall, qtype_bd, sub_bd = score_ranked_indices(examples, corpus, ranked_indices, latency_ms=ret_ms)
    print(
        f"[GFM-RAG | {args.dataset}] All@5={overall['All@5 (%)']}% | R@5={overall['Recall@5 (%)']}% | "
        f"All@20={overall['All@20 (%)']}% | MRR={overall['MRR (%)']}% | Index={index_sec}s | Ret={ret_ms}ms/q",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline": "gfm_rag",
        "label": f"Official GFM-RAG ({args.model_path} + {args.llm_model})",
        "dataset": args.dataset,
        "num_queries": len(examples),
        "corpus_passages": len(corpus),
        "graph_vertices": num_nodes,
        "graph_edges": num_edges,
        "graph_relations": num_relations,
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
