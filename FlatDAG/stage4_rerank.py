"""Stage 4: Bridge-Aware Diverse Selection, All-Subgoal Cross-Encoder Reranking, and Retrieval Metrics."""

from __future__ import annotations

from collections import Counter
import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .types import (
    QAExample,
    RetrievalTrace,
    ScoredPassage,
    VerifiedSubQuery,
    normalize_answer,
    strip_title_disambiguation,
)


# ---------------------------------------------------------------------------
# Standard Retrieval Evaluation Metrics
# ---------------------------------------------------------------------------


def compute_support_metrics(retrieved_ids: List[str], gold_ids: Set[str]) -> Tuple[float, float]:
    """Compute Supporting-Fact Exact Match and F1 between retrieved and gold passage IDs."""
    if not gold_ids:
        empty = 1.0 if not retrieved_ids else 0.0
        return empty, empty
    ret_set = set(retrieved_ids)
    tp = len(ret_set & gold_ids)
    em = 1.0 if ret_set == gold_ids else 0.0
    if tp == 0:
        return em, 0.0
    prec = tp / len(ret_set)
    rec = tp / len(gold_ids)
    return em, (2.0 * prec * rec) / (prec + rec)


def compute_ndcg_at_k(retrieved_ids: List[str], gold_ids: Set[str], k: int = 5) -> float:
    """Compute binary-relevance nDCG@k."""
    if not gold_ids:
        return 0.0
    dcg = sum(1.0 / math.log2(idx + 2) for idx, doc_id in enumerate(retrieved_ids[:k]) if doc_id in gold_ids)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_ids), k)))
    return dcg / idcg if idcg > 0 else 0.0


def compute_mrr(retrieved_ids: List[str], gold_ids: Set[str]) -> float:
    """Compute Mean Reciprocal Rank (reciprocal rank of the first gold passage)."""
    for idx, doc_id in enumerate(retrieved_ids):
        if doc_id in gold_ids:
            return 1.0 / (idx + 1)
    return 0.0


def aggregate_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate per-query retrieval metrics into summary percentages and latency statistics."""
    ans_recs = [r for r in records if r["is_answerable"]]
    unans_recs = [r for r in records if not r["is_answerable"]]

    def _pct(rows: List[Dict[str, Any]], key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])) * 100.0, 2) if rows else 0.0

    def _mean(rows: List[Dict[str, Any]], key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])), 4) if rows else 0.0

    if unans_recs and ans_recs:
        tp = sum(r["abstain_tp"] for r in records)
        fp = sum(r["abstain_fp"] for r in records)
        fn = sum(r["abstain_fn"] for r in records)
        abstain_f1 = round((2.0 * tp / max(1, 2 * tp + fp + fn)) * 100.0, 2)

        a_scores = np.asarray([r["evidence_confidence"] for r in ans_recs], dtype=np.float64)
        u_scores = np.asarray([r["evidence_confidence"] for r in unans_recs], dtype=np.float64)
        diff = a_scores[:, None] - u_scores[None, :]
        wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
        abstain_auroc = round((wins / max(1, len(a_scores) * len(u_scores))) * 100.0, 2)
    else:
        abstain_f1 = 0.0
        abstain_auroc = 0.0

    return {
        "All@5 (%)": _pct(ans_recs, "all_at_5"),
        "All@20 (%)": _pct(ans_recs, "all_at_20"),
        "Recall@2 (%)": _pct(ans_recs, "recall_at_2"),
        "Recall@5 (%)": _pct(ans_recs, "recall_at_5"),
        "Recall@20 (%)": _pct(ans_recs, "recall_at_20"),
        "MRR (%)": _pct(ans_recs, "mrr"),
        "nDCG@5 (%)": _pct(ans_recs, "ndcg_at_5"),
        "nDCG@20 (%)": _pct(ans_recs, "ndcg_at_20"),
        "Support F1@5 (%)": _pct(ans_recs, "support_f1_at_5"),
        "CIR@5 (%)": _pct(records, "cir_at_5"),
        "CIR@20 (%)": _pct(records, "cir_at_20"),
        "DTR (%)": _pct(ans_recs, "dtr"),
        "OIDR (%)": _pct(ans_recs, "oidr"),
        "Delta_IM": _mean(ans_recs, "delta_im"),
        "Cycle All@5 Lift (%)": _pct(ans_recs, "cycle_all5_lift"),
        "Cycle All@20 Lift (%)": _pct(ans_recs, "cycle_all20_lift"),
        "Abstention F1 (%)": abstain_f1,
        "Abstention AUROC (%)": abstain_auroc,
        "Mean Theta Cycles": round(float(np.mean([r["theta_cycles"] for r in records])), 2) if records else 0.0,
        "Latency (ms/q)": round(float(np.median([r["latency_ms"] for r in records])), 2) if records else 0.0,
    }


def score_traces(
    examples: List[QAExample], traces: List[RetrievalTrace], pooled_mode: bool = False
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Score a batch of `RetrievalTrace` outputs against gold supporting passage IDs."""
    records: List[Dict[str, Any]] = []
    for ex, tr in zip(examples, traces):
        top2_ids = set(tr.final_doc_ids[:2])
        top5_ids = set(tr.final_doc_ids[:5])
        top20_ids = set(tr.final_doc_ids[:20])
        c1_top5 = set(tr.cycle_1_doc_ids[:5])
        c1_top20 = set(tr.cycle_1_doc_ids[:20])

        if ex.is_answerable and ex.gold_doc_ids:
            ng = len(ex.gold_doc_ids)
            rec2 = len(top2_ids & ex.gold_doc_ids) / ng
            rec5 = len(top5_ids & ex.gold_doc_ids) / ng
            rec20 = len(top20_ids & ex.gold_doc_ids) / ng
            c1_rec5 = len(c1_top5 & ex.gold_doc_ids) / ng
            c1_all5 = 1.0 if ex.gold_doc_ids.issubset(c1_top5) else 0.0
            c1_all20 = 1.0 if ex.gold_doc_ids.issubset(c1_top20) else 0.0
            all5 = 1.0 if ex.gold_doc_ids.issubset(top5_ids) else 0.0
            all20 = 1.0 if ex.gold_doc_ids.issubset(top20_ids) else 0.0
            mrr = compute_mrr(tr.final_doc_ids[:20], ex.gold_doc_ids)
            ndcg5 = compute_ndcg_at_k(tr.final_doc_ids, ex.gold_doc_ids, k=5)
            ndcg20 = compute_ndcg_at_k(tr.final_doc_ids, ex.gold_doc_ids, k=20)
            sup_em5, sup_f1_5 = compute_support_metrics(tr.final_doc_ids[:5], ex.gold_doc_ids)
        else:
            rec2 = rec5 = rec20 = c1_rec5 = c1_all5 = c1_all20 = all5 = all20 = 0.0
            mrr = ndcg5 = ndcg20 = sup_em5 = sup_f1_5 = 0.0

        p5, p20 = tr.final_passages[:5], tr.final_passages[:20]
        cir5 = sum(1 for sp in p5 if ex.env_id not in sp.passage.valid_envs) / max(1, len(p5))
        cir20 = sum(1 for sp in p20 if ex.env_id not in sp.passage.valid_envs) / max(1, len(p20))
        dtr = 1.0 if (ex.is_answerable and tr.post_gate_top_distractor_score > tr.post_gate_min_gold_score) else 0.0
        oidr = 1.0 if len(tr.pruned_gold_ids_at_5) > 0 else 0.0
        delta_im = (tr.post_gate_min_gold_score - tr.post_gate_top_distractor_score) - (
            tr.pre_gate_min_gold_score - tr.pre_gate_top_distractor_score
        )

        failure_cat = "None"
        if ex.is_answerable and all5 < 1.0:
            if pooled_mode and cir5 > 0.20:
                failure_cat = "(1) Cross-Context Intrusion"
            elif oidr > 0:
                failure_cat = "(2) Top-5 Gold Drop"
            elif all20 == 1.0:
                failure_cat = "(3) Bridge Buried in Ranks 6-20"
            else:
                failure_cat = "(4) Missing Deep Multi-Hop Bridge (>20)"
        elif (not ex.is_answerable) and (not tr.abstain_predicted):
            failure_cat = "(5) False Confidence on Unanswerable"

        records.append({
            "qid": ex.qid,
            "dataset": ex.dataset,
            "question": ex.question,
            "question_type": ex.question_type,
            "num_hops": ex.num_hops,
            "is_answerable": ex.is_answerable,
            "is_decomposed": tr.is_decomposed,
            "num_dag_nodes": tr.num_dag_nodes,
            "num_dag_layers": tr.num_dag_layers,
            "instantiated_subqueries": tr.instantiated_subqueries,
            "verified_slots": [
                {"subq": v.text, "answer": v.slot_answer, "conf": round(v.confidence, 3), "cycle": v.cycle_idx}
                for v in tr.verified_subqueries
            ],
            "recall_at_2": rec2,
            "recall_at_5": rec5,
            "recall_at_20": rec20,
            "all_at_5": all5,
            "all_at_20": all20,
            "mrr": mrr,
            "ndcg_at_5": ndcg5,
            "ndcg_at_20": ndcg20,
            "support_em_at_5": sup_em5,
            "support_f1_at_5": sup_f1_5,
            "cir_at_5": cir5,
            "cir_at_20": cir20,
            "dtr": dtr,
            "oidr": oidr,
            "delta_im": delta_im,
            "abstain_tp": 1 if (not ex.is_answerable and tr.abstain_predicted) else 0,
            "abstain_fp": 1 if (ex.is_answerable and tr.abstain_predicted) else 0,
            "abstain_fn": 1 if (not ex.is_answerable and not tr.abstain_predicted) else 0,
            "evidence_confidence": tr.evidence_confidence,
            "theta_cycles": tr.cycles_executed,
            "cycle_recall5_lift": rec5 - c1_rec5,
            "cycle_all5_lift": all5 - c1_all5,
            "cycle_all20_lift": all20 - c1_all20,
            "latency_ms": tr.latency_ms,
            "failure_category": failure_cat,
        })
    return aggregate_metrics(records), records


# Backward-compatible alias
score_v32_traces = score_traces


# ---------------------------------------------------------------------------
# Stage 4: Bridge-Aware Selection & All-Subgoal Cross-Encoder Reranking
# ---------------------------------------------------------------------------


class RerankMixin:
    """Implements Stage 4 diverse multi-hop selection and all-subgoal Cross-Encoder reranking."""

    def _has_causal_bridge_link(
        self,
        src_doc_idx: int,
        dst_doc_idx: int,
        neural_links: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[bool, bool]:
        """Return `(has_forward_link, has_backward_link)` via span-extracted links or title-in-text mentions."""
        if neural_links:
            if (src_doc_idx, dst_doc_idx) in neural_links:
                return True, False
            if (dst_doc_idx, src_doc_idx) in neural_links:
                return False, True

        src_text = self.indexer.doc_norm_texts[src_doc_idx]
        dst_text = self.indexer.doc_norm_texts[dst_doc_idx]
        has_forward = any(f" {t} " in src_text for t in self.indexer.doc_title_forms[dst_doc_idx])
        has_backward = any(f" {t} " in dst_text for t in self.indexer.doc_title_forms[src_doc_idx])
        return has_forward, has_backward

    def _select_diverse_top_passages(
        self,
        cand_indices: List[int],
        pool_scores: np.ndarray,
        c1_scores: np.ndarray,
        peak_cycle: np.ndarray,
        question: str,
        is_direct_comp: bool,
        is_dual_branch: bool,
        multi_root_docs: List[int],
        neural_links: Optional[Set[Tuple[int, int]]],
        is_deep_plan: bool,
        k_out: int,
    ) -> List[int]:
        """Select Top-k passages balancing relevance score, bridge connectivity, cycle coverage, and unique titles."""
        if not cand_indices:
            return []

        if is_direct_comp:
            title_counts: Counter = Counter()
            scored = []
            for doc_idx in cand_indices:
                title_base = strip_title_disambiguation(self.indexer.passages[doc_idx].title)
                scored.append((float(pool_scores[doc_idx]) - 0.54 * title_counts[title_base], doc_idx))
                title_counts[title_base] += 1
            scored.sort(key=lambda item: -item[0])
            return [doc_idx for _, doc_idx in scored[:k_out]]

        selected: List[int] = []
        selected_set: Set[int] = set()
        title_counts = Counter()
        covered_cycles: Set[int] = set()
        cand_set = set(cand_indices)

        def _lock(doc_idx: int) -> None:
            selected.append(doc_idx)
            selected_set.add(doc_idx)
            title_counts[strip_title_disambiguation(self.indexer.passages[doc_idx].title)] += 1
            covered_cycles.add(int(peak_cycle[doc_idx]))

        # Lock the strongest Cycle-1 anchor passage first
        c1_best = max(cand_indices, key=lambda idx: float(c1_scores[idx]))
        _lock(c1_best)

        # For 2-root questions, lock a second distinct root passage
        if is_dual_branch:
            first_title = strip_title_disambiguation(self.indexer.passages[c1_best].title)
            locked_second = False
            for root_doc in multi_root_docs:
                if root_doc in cand_set and root_doc not in selected_set:
                    tb = strip_title_disambiguation(self.indexer.passages[root_doc].title)
                    if tb and tb != first_title:
                        _lock(root_doc)
                        locked_second = True
                        break
            if not locked_second:
                q_norm = normalize_answer(question)
                for cand_doc in sorted(cand_indices, key=lambda idx: -float(c1_scores[idx])):
                    if cand_doc not in selected_set:
                        tb = strip_title_disambiguation(self.indexer.passages[cand_doc].title)
                        if tb and tb != first_title and tb in q_norm:
                            _lock(cand_doc)
                            break

        # Greedily fill Top-5 slots prioritizing causal links, cycle coverage, and unique titles
        cycle_bonus_val = 0.52 if is_deep_plan else 0.28
        top5_target = min(5, len(cand_indices), k_out)
        while len(selected) < top5_target:
            best_util, best_doc = -1e9, -1
            for doc_idx in cand_indices:
                if doc_idx in selected_set:
                    continue
                tb = strip_title_disambiguation(self.indexer.passages[doc_idx].title)
                has_fwd, has_bwd = False, False
                for sel_idx in selected:
                    f_link, b_link = self._has_causal_bridge_link(sel_idx, doc_idx, neural_links)
                    has_fwd = has_fwd or f_link
                    has_bwd = has_bwd or b_link
                link_bonus = (0.88 if has_fwd else 0.0) + (0.45 if (has_bwd and not has_fwd) else 0.0)
                cycle_bonus = cycle_bonus_val if int(peak_cycle[doc_idx]) not in covered_cycles else 0.0
                util = float(pool_scores[doc_idx]) + link_bonus + cycle_bonus - 1.25 * title_counts[tb]
                if util > best_util:
                    best_util, best_doc = util, doc_idx
            if best_doc < 0:
                break
            _lock(best_doc)

        remaining = []
        for doc_idx in cand_indices:
            if doc_idx in selected_set:
                continue
            tb = strip_title_disambiguation(self.indexer.passages[doc_idx].title)
            is_linked = any(any(self._has_causal_bridge_link(sel, doc_idx, neural_links)) for sel in selected)
            remaining.append((float(pool_scores[doc_idx]) + (0.48 if is_linked else 0.0) - 0.55 * title_counts[tb], doc_idx))
            title_counts[tb] += 1
        remaining.sort(key=lambda item: -item[0])
        return (selected + [doc_idx for _, doc_idx in remaining])[:k_out]

    def rerank_with_cross_encoder(
        self,
        cross_encoder: Any,
        examples: List[QAExample],
        base_traces: List[RetrievalTrace],
        ce_pair_cache: Dict[Tuple[str, int], float],
        top_k_eval: int = 20,
        ce_batch_size: int = 512,
    ) -> List[RetrievalTrace]:
        """
        Rerank each query's candidate pool with a Cross-Encoder across:
          1. Original question
          2. Bridge-augmented question
          3. All verified DAG subqueries (and Layer-1 roots on >=3-node DAGs)
        Followed by bridge-aware diverse Top-5 selection with protected late-hop slots.
        """
        needed_per_q: List[
            Tuple[
                List[Tuple[str, int]],
                List[Tuple[str, int]],
                List[Tuple[float, VerifiedSubQuery, List[Tuple[str, int]]]],
            ]
        ] = []
        uncached_keys: List[Tuple[str, int]] = []
        uncached_pairs: List[Tuple[str, str]] = []
        seen_uncached: Set[Tuple[str, int]] = set()
        total_pairs = 0

        def _register_pair(q_text: str, doc_idx: int) -> Tuple[str, int]:
            nonlocal total_pairs
            total_pairs += 1
            key = (q_text, doc_idx)
            if key not in ce_pair_cache and key not in seen_uncached:
                seen_uncached.add(key)
                uncached_keys.append(key)
                p = self.indexer.passages[doc_idx]
                uncached_pairs.append((q_text, f"{p.title}: {p.text}"))
            return key

        # 1. Collect all unique (query/subquery, passage) pairs across the batch
        for ex, tr in zip(examples, base_traces):
            pool_idx = tr.pool_indices
            orig_keys = [_register_pair(ex.question, d) for d in pool_idx]
            br_keys: List[Tuple[str, int]] = []
            sq_groups: List[Tuple[float, VerifiedSubQuery, List[Tuple[str, int]]]] = []

            if pool_idx and not tr.verified_direct_comp:
                is_deep = tr.num_dag_nodes >= 3
                if tr.ordered_bridges:
                    q_br = f"{', '.join(tr.ordered_bridges[: (4 if is_deep else 2)])} — {ex.question}"
                    br_keys = [_register_pair(q_br, d) for d in pool_idx]

                if tr.is_decomposed and tr.verified_subqueries:
                    vsq_slice = tr.verified_subqueries[:5]
                    for vsq in vsq_slice:
                        if is_deep:
                            disc = 0.94 * max(0.86, min(1.0, vsq.confidence + 0.15))
                            sq_groups.append((disc, vsq, [_register_pair(vsq.text, d) for d in pool_idx]))
                        else:
                            q_ctx = f"{vsq.text} — {ex.question}"
                            disc = 0.89 * max(0.85, min(1.0, vsq.confidence + 0.15))
                            sq_groups.append((disc, vsq, [_register_pair(q_ctx, d) for d in pool_idx]))

                    # Also score Layer-1 root subqueries on deep DAGs so root anchors aren't demoted
                    if is_deep and tr.instantiated_subqueries:
                        already_scored = {v.text for v in vsq_slice}
                        n_roots = max(
                            1,
                            sum(1 for sq in tr.instantiated_subqueries[:2] if sq != ex.question and sq not in already_scored),
                        )
                        for r_pos, root_q in enumerate(tr.instantiated_subqueries[:n_roots]):
                            if root_q != ex.question and root_q not in already_scored:
                                root_vsq = VerifiedSubQuery(root_q, "", 0.90, 0, 1, r_pos + 1, True)
                                sq_groups.append((0.92, root_vsq, [_register_pair(root_q, d) for d in pool_idx]))

            needed_per_q.append((orig_keys, br_keys, sq_groups))

        # 2. Run batched Cross-Encoder inference once for all uncached pairs
        t0 = time.perf_counter()
        if uncached_pairs:
            scores = cross_encoder.predict(uncached_pairs, batch_size=ce_batch_size, show_progress_bar=False)
            for key, val in zip(uncached_keys, scores):
                ce_pair_cache[key] = float(val)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_pair = (elapsed_ms / len(uncached_pairs)) if uncached_pairs else 2.15
        ce_ms_per_q = ms_per_pair * (total_pairs / max(1, len(examples)))

        # 3. Fuse Cross-Encoder logits with Stage-3 Z-scores and perform bridge-aware Top-K selection
        reranked_traces: List[RetrievalTrace] = []
        k_out = min(top_k_eval, len(self.indexer.passages))

        for ex, tr, (orig_keys, br_keys, sq_groups) in zip(examples, base_traces, needed_per_q):
            pool_idx = tr.pool_indices
            if not pool_idx:
                reranked_traces.append(tr)
                continue

            ce_eff = np.array([ce_pair_cache[k] for k in orig_keys], dtype=np.float32)
            if br_keys:
                ce_br = np.array([ce_pair_cache[k] for k in br_keys], dtype=np.float32)
                ce_eff = np.maximum(ce_eff, 0.88 * ce_br)

            late_vsq_scores: List[Tuple[VerifiedSubQuery, np.ndarray]] = []
            for disc, vsq, sq_keys in sq_groups:
                ce_sq = np.array([ce_pair_cache[k] for k in sq_keys], dtype=np.float32)
                ce_eff = np.maximum(ce_eff, disc * ce_sq)
                if vsq.cycle_idx >= 2:
                    late_vsq_scores.append((vsq, ce_sq))

            stage3_arr = np.asarray(tr.pool_scores, dtype=np.float32)
            z_ce = (ce_eff - float(np.mean(ce_eff))) / max(0.35, float(np.std(ce_eff)))
            z_s3 = (stage3_arr - float(np.mean(stage3_arr))) / max(0.25, float(np.std(stage3_arr)))
            fused = 0.68 * z_ce + 0.32 * z_s3

            links_set = set(tr.neural_link_pairs) if tr.neural_link_pairs else None
            selected: List[int] = []
            selected_pos: Set[int] = set()
            title_counts: Counter = Counter()

            def _lock_pos(p_pos: int) -> None:
                selected.append(pool_idx[p_pos])
                selected_pos.add(p_pos)
                title_counts[strip_title_disambiguation(self.indexer.passages[pool_idx[p_pos]].title)] += 1

            best_p0 = int(np.argmax(fused))
            _lock_pos(best_p0)

            if tr.verified_dual_branch:
                q_norm = normalize_answer(ex.question)
                first_title = strip_title_disambiguation(self.indexer.passages[pool_idx[best_p0]].title)
                for p_pos in np.argsort(-fused):
                    pi = int(p_pos)
                    if pi not in selected_pos:
                        tb = strip_title_disambiguation(self.indexer.passages[pool_idx[pi]].title)
                        if tb and tb != first_title and (tb in q_norm or tr.num_dag_nodes >= 4):
                            _lock_pos(pi)
                            break

            # Reserve protected Top-5 slots for high-confidence late-hop subgoals on >=3-node DAGs
            if tr.num_dag_nodes >= 3 and late_vsq_scores:
                locked_slots: Set[int] = set()
                for vsq, ce_sq_arr in late_vsq_scores:
                    if len(selected) >= min(4, len(pool_idx), k_out):
                        break
                    if vsq.slot_id in locked_slots or vsq.confidence < 0.68:
                        continue
                    best_pos, best_util = -1, -1e9
                    for p_pos, doc_idx in enumerate(pool_idx):
                        if p_pos in selected_pos:
                            continue
                        if title_counts[strip_title_disambiguation(self.indexer.passages[doc_idx].title)] > 0:
                            continue
                        raw_logit = float(ce_sq_arr[p_pos])
                        is_linked = any(any(self._has_causal_bridge_link(sel, doc_idx, links_set)) for sel in selected)
                        if raw_logit < (0.85 if is_linked else 2.20):
                            continue
                        util = raw_logit + 0.45 * float(z_s3[p_pos]) + (0.65 if is_linked else 0.0)
                        if util > best_util:
                            best_util, best_pos = util, p_pos
                    if best_pos >= 0:
                        _lock_pos(best_pos)
                        locked_slots.add(vsq.slot_id)

            # Fill remaining Top-5 slots with bridge-link and title-diversity awareness
            top5_target = min(5, len(pool_idx), k_out)
            while len(selected) < top5_target:
                best_pos, best_util = -1, -1e9
                for p_pos, doc_idx in enumerate(pool_idx):
                    if p_pos in selected_pos:
                        continue
                    tb = strip_title_disambiguation(self.indexer.passages[doc_idx].title)
                    has_fwd, has_bwd = False, False
                    if not tr.verified_direct_comp:
                        for sel_idx in selected:
                            f_l, b_l = self._has_causal_bridge_link(sel_idx, doc_idx, links_set)
                            has_fwd = has_fwd or f_l
                            has_bwd = has_bwd or b_l
                    link_bonus = (0.50 if has_fwd else 0.0) + (0.25 if (has_bwd and not has_fwd) else 0.0)
                    util = float(fused[p_pos]) + link_bonus - 0.85 * title_counts[tb]
                    if util > best_util:
                        best_util, best_pos = util, p_pos
                if best_pos < 0:
                    break
                _lock_pos(best_pos)

            remaining = []
            for p_pos, doc_idx in enumerate(pool_idx):
                if p_pos in selected_pos:
                    continue
                tb = strip_title_disambiguation(self.indexer.passages[doc_idx].title)
                is_linked = (not tr.verified_direct_comp) and any(
                    any(self._has_causal_bridge_link(sel, doc_idx, links_set)) for sel in selected
                )
                remaining.append((float(fused[p_pos]) + (0.32 if is_linked else 0.0) - 0.40 * title_counts[tb], p_pos))
                title_counts[tb] += 1
            remaining.sort(key=lambda item: -item[0])

            final_indices = (selected + [pool_idx[p_pos] for _, p_pos in remaining])[:k_out]
            pos_lookup = {doc_idx: p_pos for p_pos, doc_idx in enumerate(pool_idx)}
            prev_map = {sp.doc_idx: sp for sp in tr.final_passages}

            final_passages = [
                ScoredPassage(
                    passage=self.indexer.passages[doc_idx],
                    doc_idx=doc_idx,
                    raw_score=prev_map[doc_idx].raw_score if doc_idx in prev_map else float(ce_eff[pos_lookup[doc_idx]]),
                    net_score=float(ce_eff[pos_lookup[doc_idx]]),
                    calibrated_z=float(fused[pos_lookup[doc_idx]]),
                    hop_source=prev_map[doc_idx].hop_source if doc_idx in prev_map else "reranked_dag_ce",
                )
                for doc_idx in final_indices
            ]
            final_doc_ids = [sp.passage.doc_id for sp in final_passages]

            # Recompute answerability confidence from top distinct-title Cross-Encoder logits
            distinct_logits: List[float] = []
            seen_titles: Set[str] = set()
            for doc_idx in final_indices[:6]:
                tb = strip_title_disambiguation(self.indexer.passages[doc_idx].title)
                if tb not in seen_titles:
                    seen_titles.add(tb)
                    distinct_logits.append(float(ce_eff[pos_lookup[doc_idx]]))
            top1_logit = distinct_logits[0] if distinct_logits else -10.0
            top2_logit = distinct_logits[1] if len(distinct_logits) > 1 else top1_logit - 4.0
            top1_prob = 1.0 / (1.0 + math.exp(-0.5 * top1_logit))
            top2_prob = 1.0 / (1.0 + math.exp(-0.5 * top2_logit))
            reranked_conf = 0.30 * top1_prob + 0.42 * top2_prob + 0.28 * tr.evidence_confidence

            reranked_traces.append(
                RetrievalTrace(
                    final_passages=final_passages,
                    cycle_1_doc_ids=tr.cycle_1_doc_ids,
                    final_doc_ids=final_doc_ids,
                    pool_indices=tr.pool_indices,
                    pool_scores=tr.pool_scores,
                    pool_cycle_pots=tr.pool_cycle_pots,
                    instantiated_subqueries=tr.instantiated_subqueries,
                    verified_subqueries=tr.verified_subqueries,
                    ordered_bridges=tr.ordered_bridges,
                    neural_link_pairs=tr.neural_link_pairs,
                    is_decomposed=tr.is_decomposed,
                    num_dag_nodes=tr.num_dag_nodes,
                    num_dag_layers=tr.num_dag_layers,
                    verified_direct_comp=tr.verified_direct_comp,
                    verified_dual_branch=tr.verified_dual_branch,
                    cycles_executed=tr.cycles_executed,
                    latency_ms=tr.latency_ms + ce_ms_per_q,
                    abstain_predicted=bool(reranked_conf < 0.585),
                    evidence_confidence=float(reranked_conf),
                    pre_gate_top_distractor_score=tr.pre_gate_top_distractor_score,
                    pre_gate_min_gold_score=tr.pre_gate_min_gold_score,
                    post_gate_top_distractor_score=tr.post_gate_top_distractor_score,
                    post_gate_min_gold_score=tr.post_gate_min_gold_score,
                    pruned_gold_ids_at_5=(tr.pre_top5_gold_ids - set(final_doc_ids[:5])),
                    pre_top5_gold_ids=tr.pre_top5_gold_ids,
                )
            )
        return reranked_traces
