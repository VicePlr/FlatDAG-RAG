"""Shared utilities for running and evaluating single-shot retrieval baselines on MuSiQue-Full."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# Ensure repository root is importable when running any baseline script directly
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from BioRAG import (
    BioInspiredRAGV32,
    StaticShapeCrossEncoder,
    aggregate_metrics,
    compute_mrr,
    compute_ndcg_at_k,
    compute_support_metrics,
    detect_accelerators,
)


def load_cached_musique_index(index_path: str | Path, device: str | None = None):
    """Load the cached Stage 1+2 MuSiQue-Full index (`biorag_musique_index.pt`)."""
    nn_device, nn_dtype, use_xla, graph_device, hw_desc = detect_accelerators()
    target_device = device or graph_device
    eng = BioInspiredRAGV32(
        device=target_device,
        enable_v32_4hop_dag=True,
        pure_subquery_only=True,
        enable_penalty=False,
        enable_boost=False,
        enable_trap_penalty=False,
        num_macro_clusters=36,
    )
    loaded = eng.load_index(index_path)
    return eng, loaded["examples"], loaded["q_embs"], (nn_device, nn_dtype, use_xla, hw_desc)


def top_k_indices_per_query(score_matrix: np.ndarray, k: int = 32) -> List[List[int]]:
    """Return top-k passage indices sorted descending for each query column in `(n_docs, n_q)`."""
    n_q = score_matrix.shape[1]
    out: List[List[int]] = []
    for i in range(n_q):
        col = score_matrix[:, i]
        part = np.argpartition(col, -k)[-k:]
        order = part[np.argsort(-col[part])].tolist()
        out.append(order)
    return out


def rerank_pool_with_cross_encoder(
    ce_model: StaticShapeCrossEncoder,
    examples: Sequence[Any],
    passages: Sequence[Any],
    pool_indices_list: Sequence[Sequence[int]],
    k_pool: int = 32,
    batch_size: int = 512,
) -> List[List[int]]:
    """Rerank each query's top-k_pool candidates using a Cross-Encoder."""
    pairs: List[Tuple[str, str]] = []
    keys: List[Tuple[str, int]] = []
    score_cache: Dict[Tuple[str, int], float] = {}
    for ex, pool in zip(examples, pool_indices_list):
        for idx in pool[:k_pool]:
            key = (ex.question, int(idx))
            if key not in score_cache:
                score_cache[key] = 0.0
                p = passages[int(idx)]
                pairs.append((ex.question, f"{p.title}: {p.text}"))
                keys.append(key)
    if pairs:
        scores = ce_model.predict(pairs, batch_size=batch_size)
        for k, sc in zip(keys, scores):
            score_cache[k] = float(sc)
    reranked: List[List[int]] = []
    for ex, pool in zip(examples, pool_indices_list):
        sub = list(pool[:k_pool])
        sub.sort(key=lambda idx: -score_cache[(ex.question, int(idx))])
        reranked.append(sub)
    return reranked


def score_baseline_rankings(
    examples: Sequence[Any],
    passages: Sequence[Any],
    ranked_indices_list: Sequence[Sequence[int]],
    latency_ms: float,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Compute SOTA retrieval metrics (`Recall@2/@5/@20`, `All@5/@20`, `MRR`, `nDCG@5`, `Support F1@5`)."""
    records: List[Dict[str, Any]] = []
    for ex, idxs in zip(examples, ranked_indices_list):
        top2 = [passages[i].doc_id for i in idxs[:2]]
        top5 = [passages[i].doc_id for i in idxs[:5]]
        top20 = [passages[i].doc_id for i in idxs[:20]]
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
    hop_bd = {
        qt: aggregate_metrics([r for r in records if r["question_type"] == qt])
        for qt in ("2hop", "3hop", "4hop")
        if any(r["question_type"] == qt for r in records)
    }
    sub_bd = {
        st: aggregate_metrics([r for r in records if r["subtopology"] == st])
        for st in ("2hop", "3hop1", "3hop2", "4hop1", "4hop2", "4hop3")
        if any(r["subtopology"] == st for r in records)
    }
    return overall, hop_bd, sub_bd


def save_baseline_result(
    baseline_key: str,
    label: str,
    overall: Dict[str, float],
    hop_bd: Dict[str, Dict[str, float]],
    sub_bd: Dict[str, Dict[str, float]],
    out_path: str | Path | None = None,
) -> Path:
    """Write standardized baseline result JSON to `benchmarks/baselines/<baseline>/results/retrieval_musique.json`."""
    target = Path(out_path) if out_path else (REPO_ROOT / "benchmarks" / "baselines" / baseline_key / "results" / "retrieval_musique.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline": baseline_key,
        "label": label,
        "dataset": "MuSiQue-Full (800 Answerable + 200 Unanswerable, 10,347 Passages)",
        "overall": overall,
        "hop_breakdown": hop_bd,
        "subtopology_breakdown": sub_bd,
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
