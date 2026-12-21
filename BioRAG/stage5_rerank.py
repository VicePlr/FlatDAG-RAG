"""Stage 5: Rerank (bridge-aware diverse selection, cross-encoder reranking, and evaluation metrics)."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .types import (
    _PAREN_DISAMBIG_RE,
    QAExample,
    RetrievalTraceV32,
    ScoredPassage,
    VerifiedSubQueryV32,
    normalize_answer,
)

def compute_support_metrics(retrieved_ids: List[str], gold_ids: Set[str]) -> Tuple[float, float]:
    if not gold_ids:
        return (1.0 if not retrieved_ids else 0.0), (1.0 if not retrieved_ids else 0.0)
    ret_set = set(retrieved_ids)
    tp = len(ret_set & gold_ids)
    em = 1.0 if ret_set == gold_ids else 0.0
    if tp == 0:
        return em, 0.0
    prec = tp / len(ret_set)
    rec = tp / len(gold_ids)
    return em, (2.0 * prec * rec) / (prec + rec)


def compute_ndcg_at_k(retrieved_ids: List[str], gold_ids: Set[str], k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in gold_ids:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def compute_mrr(retrieved_ids: List[str], gold_ids: Set[str]) -> float:
    for idx, doc_id in enumerate(retrieved_ids):
        if doc_id in gold_ids:
            return 1.0 / (idx + 1)
    return 0.0

def aggregate_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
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
        diff_mat = a_scores[:, None] - u_scores[None, :]
        wins = float(np.sum(diff_mat > 0) + 0.5 * np.sum(diff_mat == 0))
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

def score_v32_traces(examples: List[QAExample], traces: List[RetrievalTraceV32], pooled_mode: bool) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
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

        abstain_tp = 1 if (not ex.is_answerable and tr.abstain_predicted) else 0
        abstain_fn = 1 if (not ex.is_answerable and not tr.abstain_predicted) else 0
        abstain_fp = 1 if (ex.is_answerable and tr.abstain_predicted) else 0

        failure_cat = "None"
        if ex.is_answerable and all5 < 1.0:
            if pooled_mode and cir5 > 0.20:
                failure_cat = "(1) Cross-Context Intrusion"
            elif oidr > 0:
                failure_cat = "(2) Gate Over-Inhibition"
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
            "abstain_tp": abstain_tp,
            "abstain_fp": abstain_fp,
            "abstain_fn": abstain_fn,
            "evidence_confidence": tr.evidence_confidence,
            "theta_cycles": tr.cycles_executed,
            "cycle_recall5_lift": rec5 - c1_rec5,
            "cycle_all5_lift": all5 - c1_all5,
            "cycle_all20_lift": all20 - c1_all20,
            "latency_ms": tr.latency_ms,
            "failure_category": failure_cat,
        })
    return aggregate_metrics(records), records


class RerankMixin:
    """Implements Stage 5 diverse multi-hop selection and all-subgoal cross-encoder reranking."""

    def _has_causal_bridge_link(
        self,
        src_doc_idx: int,
        dst_doc_idx: int,
        neural_links: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[bool, bool]:
        """Check whether two passages share a directed span-extracted or body->title entity bridge."""
        if neural_links:
            if (src_doc_idx, dst_doc_idx) in neural_links:
                return True, False
            if (dst_doc_idx, src_doc_idx) in neural_links:
                return False, True
        src_body_entities = set(self.indexer.doc_body_ents[src_doc_idx])
        dst_title_entities = [ent for ent in self.indexer.doc_title_ents[dst_doc_idx] if ent in self.indexer.ent_to_idx]
        has_forward = any(ent in src_body_entities for ent in dst_title_entities)
        dst_body_entities = set(self.indexer.doc_body_ents[dst_doc_idx])
        src_title_entities = [ent for ent in self.indexer.doc_title_ents[src_doc_idx] if ent in self.indexer.ent_to_idx]
        has_backward = any(ent in dst_body_entities for ent in src_title_entities)
        return has_forward, has_backward

    def _select_diverse_top_passages(
        self,
        cand_indices: List[int],
        synaptic_scores: np.ndarray,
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
        """Select Top-k passages prioritizing causal bridge links, cycle coverage, and unique titles."""
        if not cand_indices:
            return []
        if is_direct_comp:
            title_counts: Counter = Counter()
            scored_items = []
            for doc_idx in cand_indices:
                title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[doc_idx].title))
                scored_items.append((float(synaptic_scores[doc_idx]) - 0.54 * title_counts[title_base], doc_idx))
                title_counts[title_base] += 1
            scored_items.sort(key=lambda item: -item[0])
            return [doc_idx for _, doc_idx in scored_items[:k_out]]

        selected: List[int] = []
        selected_set: Set[int] = set()
        title_counts = Counter()
        covered_cycles: Set[int] = set()
        cand_set = set(cand_indices)

        def _lock(doc_idx: int) -> None:
            selected.append(doc_idx)
            selected_set.add(doc_idx)
            title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[doc_idx].title))
            title_counts[title_base] += 1
            covered_cycles.add(int(peak_cycle[doc_idx]))

        # Lock the highest-scoring Cycle-1 anchor passage first
        cycle1_best_doc = max(cand_indices, key=lambda idx: float(c1_scores[idx]))
        _lock(cycle1_best_doc)

        # For 2-root / dual-branch questions, lock a second distinct root passage
        if is_dual_branch:
            first_title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[cycle1_best_doc].title))
            locked_second = False
            for root_doc_idx in multi_root_docs:
                if root_doc_idx in cand_set and root_doc_idx not in selected_set:
                    title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[root_doc_idx].title))
                    if title_base and title_base != first_title_base:
                        _lock(root_doc_idx)
                        locked_second = True
                        break
            if not locked_second:
                question_norm = normalize_answer(question)
                for cand_doc in sorted(cand_indices, key=lambda idx: -float(c1_scores[idx])):
                    if cand_doc not in selected_set:
                        title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[cand_doc].title))
                        if title_base and title_base != first_title_base and title_base in question_norm:
                            _lock(cand_doc)
                            break

        # Greedily fill Top-5 slots balancing score, bridge connectivity, cycle diversity, and title uniqueness
        cycle_diversity_bonus = 0.52 if is_deep_plan else 0.28
        top5_target = min(5, len(cand_indices), k_out)
        while len(selected) < top5_target:
            best_utility = -1e9
            best_doc_idx = -1
            for doc_idx in cand_indices:
                if doc_idx in selected_set:
                    continue
                title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[doc_idx].title))
                has_fwd_any, has_bwd_any = False, False
                for selected_doc_idx in selected:
                    has_fwd, has_bwd = self._has_causal_bridge_link(selected_doc_idx, doc_idx, neural_links)
                    has_fwd_any = has_fwd_any or has_fwd
                    has_bwd_any = has_bwd_any or has_bwd
                link_bonus = (0.88 if has_fwd_any else 0.0) + (0.45 if (has_bwd_any and not has_fwd_any) else 0.0)
                cycle_bonus = cycle_diversity_bonus if int(peak_cycle[doc_idx]) not in covered_cycles else 0.0
                utility_score = float(synaptic_scores[doc_idx]) + link_bonus + cycle_bonus - 1.25 * title_counts[title_base]
                if utility_score > best_utility:
                    best_utility = utility_score
                    best_doc_idx = doc_idx
            if best_doc_idx < 0:
                break
            _lock(best_doc_idx)

        remaining = []
        for doc_idx in cand_indices:
            if doc_idx in selected_set:
                continue
            title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[doc_idx].title))
            is_linked = any(any(self._has_causal_bridge_link(sel_idx, doc_idx, neural_links)) for sel_idx in selected)
            remaining.append((float(synaptic_scores[doc_idx]) + (0.48 if is_linked else 0.0) - 0.55 * title_counts[title_base], doc_idx))
            title_counts[title_base] += 1
        remaining.sort(key=lambda item: -item[0])
        return (selected + [doc_idx for _, doc_idx in remaining])[:k_out]

    def rerank_with_cross_encoder(
        self,
        cross_encoder: Any,
        examples: List[QAExample],
        base_traces: List[RetrievalTraceV32],
        ce_pair_cache: Dict[Tuple[str, int], float],
        top_k_eval: int = 20,
        ce_batch_size: int = 512,
    ) -> List[RetrievalTraceV32]:
        """
        Rerank the candidate pool using a cross-encoder over the original question, bridge-augmented
        query, and all verified DAG subqueries, with bridge-link and title-diversity Top-5 selection.
        """
        needed_keys_per_q: List[
            Tuple[
                List[Tuple[str, int]],
                List[Tuple[str, int]],
                List[Tuple[float, VerifiedSubQueryV32, List[Tuple[str, int]]]],
            ]
        ] = []
        uncached_keys: List[Tuple[str, int]] = []
        uncached_texts: List[Tuple[str, str]] = []
        seen_uncached: Set[Tuple[str, int]] = set()
        total_pairs_this_variant = 0

        def _reg(q_text: str, d_idx: int) -> Tuple[str, int]:
            nonlocal total_pairs_this_variant
            total_pairs_this_variant += 1
            key = (q_text, d_idx)
            if key not in ce_pair_cache and key not in seen_uncached:
                seen_uncached.add(key)
                uncached_keys.append(key)
                p = self.indexer.passages[d_idx]
                uncached_texts.append((q_text, f"{p.title}: {p.text}"))
            return key

        for ex, tr in zip(examples, base_traces):
            pool_idx = tr.pool_indices
            orig_keys = [_reg(ex.question, d) for d in pool_idx]
            br_keys: List[Tuple[str, int]] = []
            sq_groups: List[Tuple[float, VerifiedSubQueryV32, List[Tuple[str, int]]]] = []

            if pool_idx and not tr.verified_direct_comp:
                is_deep = self.enable_v32_4hop_dag and tr.num_dag_nodes >= 3
                if tr.ordered_bridges:
                    max_br = 4 if is_deep else 2
                    q_br = f"{', '.join(tr.ordered_bridges[:max_br])} — {ex.question}"
                    br_keys = [_reg(q_br, d) for d in pool_idx]

                if tr.is_decomposed and tr.verified_subqueries:
                    # Uncapped on v3.2 deep chains (up to 5 sub-queries covering Hops 2, 3, and 4!); capped at 2 in v3.1 compatibility mode
                    vsq_slice = tr.verified_subqueries[:5] if self.enable_v32_4hop_dag else tr.verified_subqueries[:2]
                    for vsq in vsq_slice:
                        if is_deep:
                            # Crisp resolved atomic sub-question prevents 40-word outer 4-hop tokens from drowning out Hop-3/4 entailment!
                            disc = 0.94 * max(0.86, min(1.0, vsq.confidence + 0.15))
                            sq_groups.append((disc, vsq, [_reg(vsq.text, d) for d in pool_idx]))
                        else:
                            q_ctx_sub = f"{vsq.text} — {ex.question}"
                            disc = 0.89 * max(0.85, min(1.0, vsq.confidence + 0.15))
                            sq_groups.append((disc, vsq, [_reg(q_ctx_sub, d) for d in pool_idx]))

                    # On deep chains, ALSO score ALL Layer-1 root sub-queries so parallel root anchors (`4hop2`/`4hop3`) aren't demoted!
                    if is_deep and tr.instantiated_subqueries:
                        already_scored_sq = {v.text for v in vsq_slice}
                        n_roots = max(1, sum(1 for sq_txt in tr.instantiated_subqueries[:2] if sq_txt != ex.question and sq_txt not in already_scored_sq))
                        for r_pos, root_q in enumerate(tr.instantiated_subqueries[:n_roots]):
                            if root_q != ex.question and root_q not in already_scored_sq:
                                dummy_v0 = VerifiedSubQueryV32(root_q, "", 0.90, 0, 1, r_pos + 1, True)
                                sq_groups.append((0.92, dummy_v0, [_reg(root_q, d) for d in pool_idx]))

            needed_keys_per_q.append((orig_keys, br_keys, sq_groups))

        t_ce0 = time.perf_counter()
        if uncached_texts:
            new_scores = cross_encoder.predict(uncached_texts, batch_size=ce_batch_size, show_progress_bar=False)
            for k_pair, sc_val in zip(uncached_keys, new_scores):
                ce_pair_cache[k_pair] = float(sc_val)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_uncached_ms = (time.perf_counter() - t_ce0) * 1000.0
        ms_per_pair = (elapsed_uncached_ms / len(uncached_texts)) if uncached_texts else 2.15
        est_ce_ms_per_q = ms_per_pair * (total_pairs_this_variant / max(1, len(examples)))

        new_traces: List[RetrievalTraceV32] = []
        k_out = min(top_k_eval, len(self.indexer.passages))

        for ex, tr, (orig_keys, br_keys, sq_groups) in zip(examples, base_traces, needed_keys_per_q):
            pool_idx = tr.pool_indices
            if not pool_idx:
                new_traces.append(tr)
                continue

            ce_orig = np.array([ce_pair_cache[k] for k in orig_keys], dtype=np.float32)
            ce_eff = ce_orig.copy()
            if br_keys:
                ce_br = np.array([ce_pair_cache[k] for k in br_keys], dtype=np.float32)
                ce_eff = np.maximum(ce_eff, 0.88 * ce_br)

            per_vsq_arrays: List[Tuple[VerifiedSubQueryV32, np.ndarray]] = []
            for disc, vsq, sq_keys in sq_groups:
                ce_sq = np.array([ce_pair_cache[k] for k in sq_keys], dtype=np.float32)
                ce_eff = np.maximum(ce_eff, disc * ce_sq)
                if vsq.cycle_idx >= 2:
                    per_vsq_arrays.append((vsq, ce_sq))

            sub_bio = np.asarray(tr.pool_synaptic_scores, dtype=np.float32)
            z_ce = (ce_eff - float(np.mean(ce_eff))) / max(0.35, float(np.std(ce_eff)))
            z_bio = (sub_bio - float(np.mean(sub_bio))) / max(0.25, float(np.std(sub_bio)))
            fused_pool = 0.68 * z_ce + 0.32 * z_bio

            n_links_set = set(tr.neural_link_pairs) if tr.neural_link_pairs else None
            selected: List[int] = []
            selected_pos: Set[int] = set()
            title_counts: Counter = Counter()

            def _lock_pos(p_pos: int) -> None:
                selected.append(pool_idx[p_pos])
                selected_pos.add(p_pos)
                tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[pool_idx[p_pos]].title))
                title_counts[tb] += 1

            best_p0 = int(np.argmax(fused_pool))
            _lock_pos(best_p0)

            if tr.verified_dual_branch:
                qn = normalize_answer(ex.question)
                t0_b = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[pool_idx[best_p0]].title))
                for p_pos in np.argsort(-fused_pool):
                    pi = int(p_pos)
                    if pi not in selected_pos:
                        tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[pool_idx[pi]].title))
                        if tb and tb != t0_b and (tb in qn or tr.num_dag_nodes >= 4):
                            _lock_pos(pi)
                            break

            # Reserve protected Top-5 slots for high-confidence late-hop subgoals on >=3-node DAGs
            is_deep = self.enable_v32_4hop_dag and tr.num_dag_nodes >= 3
            if is_deep and per_vsq_arrays:
                seen_slots_locked: Set[int] = set()
                for vsq, ce_sq_arr in per_vsq_arrays:
                    if len(selected) >= min(4, len(pool_idx), k_out):
                        break
                    if vsq.slot_id in seen_slots_locked or vsq.confidence < 0.68:
                        continue
                    best_cand_pos = -1
                    best_cand_score = -1e9
                    for pool_pos, doc_idx in enumerate(pool_idx):
                        if pool_pos in selected_pos:
                            continue
                        title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[doc_idx].title))
                        if title_counts[title_base] > 0:
                            continue
                        raw_subq_logit = float(ce_sq_arr[pool_pos])
                        is_linked = any(any(self._has_causal_bridge_link(sel_idx, doc_idx, n_links_set)) for sel_idx in selected)
                        # Require a strong positive cross-encoder entailment logit on the resolved subquery
                        min_req_logit = 0.85 if is_linked else 2.20
                        if raw_subq_logit < min_req_logit:
                            continue
                        cand_utility = raw_subq_logit + 0.45 * float(z_bio[pool_pos]) + (0.65 if is_linked else 0.0)
                        if cand_utility > best_cand_score:
                            best_cand_score = cand_utility
                            best_cand_pos = pool_pos
                    if best_cand_pos >= 0:
                        _lock_pos(best_cand_pos)
                        seen_slots_locked.add(vsq.slot_id)

            top5_target = min(5, len(pool_idx), k_out)
            while len(selected) < top5_target:
                best_utility = -1e9
                best_pos = -1
                for pool_pos, doc_idx in enumerate(pool_idx):
                    if pool_pos in selected_pos:
                        continue
                    title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[doc_idx].title))
                    has_fwd_any, has_bwd_any = False, False
                    if not tr.verified_direct_comp:
                        for selected_doc_idx in selected:
                            has_fwd, has_bwd = self._has_causal_bridge_link(selected_doc_idx, doc_idx, n_links_set)
                            has_fwd_any = has_fwd_any or has_fwd
                            has_bwd_any = has_bwd_any or has_bwd
                    link_bonus = (0.50 if has_fwd_any else 0.0) + (0.25 if (has_bwd_any and not has_fwd_any) else 0.0)
                    utility_score = float(fused_pool[pool_pos]) + link_bonus - 0.85 * title_counts[title_base]
                    if utility_score > best_utility:
                        best_utility = utility_score
                        best_pos = pool_pos
                if best_pos < 0:
                    break
                _lock_pos(best_pos)

            remaining = []
            for pool_pos, doc_idx in enumerate(pool_idx):
                if pool_pos in selected_pos:
                    continue
                title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[doc_idx].title))
                is_linked = (not tr.verified_direct_comp) and any(
                    any(self._has_causal_bridge_link(sel_idx, doc_idx, n_links_set)) for sel_idx in selected
                )
                remaining.append((float(fused_pool[pool_pos]) + (0.32 if is_linked else 0.0) - 0.40 * title_counts[title_base], pool_pos))
                title_counts[title_base] += 1
            remaining.sort(key=lambda item: -item[0])

            final_indices = (selected + [pool_idx[pool_pos] for _, pool_pos in remaining])[:k_out]
            pos_lookup = {doc_idx: pool_pos for pool_pos, doc_idx in enumerate(pool_idx)}
            prev_scored_map = {scored.doc_idx: scored for scored in tr.final_passages}

            final_passages = [
                ScoredPassage(
                    passage=self.indexer.passages[doc_idx],
                    doc_idx=doc_idx,
                    raw_score=prev_scored_map[doc_idx].raw_score if doc_idx in prev_scored_map else float(ce_eff[pos_lookup[doc_idx]]),
                    intrusion_penalty=prev_scored_map[doc_idx].intrusion_penalty if doc_idx in prev_scored_map else 0.0,
                    net_score=float(ce_eff[pos_lookup[doc_idx]]),
                    calibrated_z=float(fused_pool[pos_lookup[doc_idx]]),
                    hop_source=prev_scored_map[doc_idx].hop_source if doc_idx in prev_scored_map else "reranked_dag_ce",
                )
                for doc_idx in final_indices
            ]
            final_doc_ids = [scored.passage.doc_id for scored in final_passages]

            distinct_title_logits: List[float] = []
            seen_titles: Set[str] = set()
            for doc_idx in final_indices[:6]:
                title_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[doc_idx].title))
                if title_base not in seen_titles:
                    seen_titles.add(title_base)
                    distinct_title_logits.append(float(ce_eff[pos_lookup[doc_idx]]))
            top1_logit = distinct_title_logits[0] if distinct_title_logits else -10.0
            top2_logit = distinct_title_logits[1] if len(distinct_title_logits) > 1 else top1_logit - 4.0
            top1_prob = 1.0 / (1.0 + math.exp(-0.5 * top1_logit))
            top2_prob = 1.0 / (1.0 + math.exp(-0.5 * top2_logit))
            reranked_confidence = 0.30 * top1_prob + 0.42 * top2_prob + 0.28 * tr.evidence_confidence
            abstain_ce = bool(reranked_confidence < 0.585)

            new_traces.append(
                RetrievalTraceV32(
                    final_passages=final_passages,
                    cycle_1_doc_ids=tr.cycle_1_doc_ids,
                    final_doc_ids=final_doc_ids,
                    pool_indices=tr.pool_indices,
                    pool_synaptic_scores=tr.pool_synaptic_scores,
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
                    latency_ms=tr.latency_ms + est_ce_ms_per_q,
                    pre_gate_top_distractor_score=tr.pre_gate_top_distractor_score,
                    pre_gate_min_gold_score=tr.pre_gate_min_gold_score,
                    post_gate_top_distractor_score=tr.post_gate_top_distractor_score,
                    post_gate_min_gold_score=tr.post_gate_min_gold_score,
                    pruned_gold_ids_at_5=(tr.pre_top5_gold_ids - set(final_doc_ids[:5])),
                    pre_top5_gold_ids=tr.pre_top5_gold_ids,
                    abstain_predicted=abstain_ce,
                    evidence_confidence=float(reranked_confidence),
                )
            )
        return new_traces
