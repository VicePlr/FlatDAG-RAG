"""Stage 3: Iterative Multi-Hop Retrieval & Beam-2 Extractive Span Binding (graph-free, 1-DAG-node-per-cycle)."""

from __future__ import annotations

from collections import defaultdict
import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .stage2_decompose import DAGPlan, build_fallback_plan, instantiate_dag_template
from .types import (
    QAExample,
    RetrievalTrace,
    ScoredPassage,
    VerifiedSubQuery,
    _xla_mark_step,
    normalize_answer,
    strip_title_disambiguation,
    tokenize_bm25,
)


# ---------------------------------------------------------------------------
# Beam-2 Extractive Span Binder (RoBERTa-SQuAD2)
# ---------------------------------------------------------------------------


class NeuralSpanBinderBeam2:
    """
    Batched extractive QA span binder (`deepset/roberta-base-squad2`).
    Reads up to Top-3 passages per active DAG subquery and returns up to 2 distinct verified
    bridge entity spans `[(span_1, conf_1, doc_1), (span_2, conf_2, doc_2)]` using
    layer-adaptive no-answer margins.
    """

    def __init__(
        self,
        model_name: str = "deepset/roberta-base-squad2",
        nn_device: Optional[torch.device] = None,
        nn_dtype: torch.dtype = torch.float16,
        use_xla: bool = False,
    ):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.nn_device = nn_device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nn_dtype = nn_dtype
        self.use_xla = use_xla
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        if self.nn_device.type != "cpu":
            self.model = self.model.to(dtype=self.nn_dtype).to(self.nn_device)
        self.model.eval()

    @staticmethod
    def _decode_best_span(
        start_logits: np.ndarray,
        end_logits: np.ndarray,
        seq_ids: List[Optional[int]],
        offsets: List[List[int]],
        context_text: str,
        rank_pos: int,
        min_margin: float,
        query_norm: str,
        query_tokens: Set[str],
        visited: Set[str],
        token_idf: Dict[str, float],
        default_idf: float,
    ) -> Optional[Tuple[float, str, float]]:
        """Return `(eff_margin, span_text, calibrated_conf)` for the top valid span, or None."""
        null_score = float(start_logits[0] + end_logits[0])
        ctx_positions = [pos for pos, sid in enumerate(seq_ids) if sid == 1 and offsets[pos][1] > offsets[pos][0]]
        if not ctx_positions:
            return None

        ctx_arr = np.asarray(ctx_positions, dtype=np.int32)
        top_starts = ctx_arr[np.argsort(-start_logits[ctx_arr])[:6]]
        top_ends = ctx_arr[np.argsort(-end_logits[ctx_arr])[:6]]

        candidates: List[Tuple[float, str]] = []
        for s_idx in top_starts:
            for e_idx in top_ends:
                if e_idx < s_idx or (e_idx - s_idx) > 11:
                    continue
                c0, c1 = offsets[int(s_idx)][0], offsets[int(e_idx)][1]
                if c1 <= c0:
                    continue
                span = context_text[c0:c1].strip(" \t\n.,;:!?\"'()[]{}")
                if 2 <= len(span) <= 75:
                    margin = float(start_logits[int(s_idx)] + end_logits[int(e_idx)]) - null_score
                    candidates.append((margin, span))

        candidates.sort(key=lambda item: -item[0])
        for margin, span in candidates:
            eff_margin = margin - (0.60 * rank_pos)
            if eff_margin < min_margin:
                break
            span_norm = normalize_answer(span)
            if not span_norm or len(span_norm) < 2 or span_norm in visited:
                continue
            span_tokens = set(span_norm.split())
            if not span_tokens:
                continue
            # Reject trivial echoes of the subquery using corpus-IDF-weighted token overlap (zero word lists)
            total_idf = sum(token_idf.get(tok, default_idf) for tok in span_tokens)
            shared_idf = sum(token_idf.get(tok, default_idf) for tok in (span_tokens & query_tokens))
            idf_overlap = shared_idf / max(1e-6, total_idf)
            if span_norm in query_norm or idf_overlap >= 0.65:
                continue

            prob = 1.0 / (1.0 + math.exp(-(eff_margin - min_margin) / 2.2))
            calibrated_conf = min(0.98, 0.60 + 0.76 * (prob - 0.50))
            return eff_margin, span, float(calibrated_conf)
        return None

    def extract_beam2_spans_batch(
        self,
        subqueries: List[str],
        passage_lists: List[List[Tuple[int, str]]],
        visited_per_task: List[Set[str]],
        min_margins: List[float],
        batch_size: int = 128,
        token_idf: Optional[Dict[str, float]] = None,
        default_idf: float = 1.0,
    ) -> List[List[Tuple[str, float, int]]]:
        """Return per task 0, 1, or 2 distinct `(span_str, calibrated_conf, source_doc_idx)` tuples."""
        flat_qs: List[str] = []
        flat_ctxs: List[str] = []
        flat_meta: List[Tuple[int, int, int]] = []  # (task_idx, rank_pos, doc_idx)

        for task_idx, (subq, plist) in enumerate(zip(subqueries, passage_lists)):
            for rank_pos, (doc_idx, p_str) in enumerate(plist[:3]):
                flat_qs.append(subq)
                flat_ctxs.append(p_str)
                flat_meta.append((task_idx, rank_pos, doc_idx))

        if not flat_qs:
            return [[] for _ in subqueries]

        idf_lookup = token_idf or {}
        cands_per_task: List[List[Tuple[float, str, float, int]]] = [[] for _ in subqueries]
        q_norms = [normalize_answer(sq) for sq in subqueries]
        q_tok_sets = [set(qn.split()) for qn in q_norms]

        for b0 in range(0, len(flat_qs), batch_size):
            b1 = min(len(flat_qs), b0 + batch_size)
            real_len = b1 - b0
            q_chunk = [q[:240] for q in flat_qs[b0:b1]]
            c_chunk = flat_ctxs[b0:b1]
            if self.use_xla and real_len < batch_size:
                q_chunk = q_chunk + [q_chunk[0]] * (batch_size - real_len)
                c_chunk = c_chunk + [c_chunk[0]] * (batch_size - real_len)

            enc = self.tokenizer(
                q_chunk,
                c_chunk,
                truncation="only_second",
                max_length=384,
                padding="max_length" if self.use_xla else True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            seq_ids_batch = [enc.sequence_ids(k) for k in range(real_len)]
            offsets_batch = enc.pop("offset_mapping")[:real_len]
            inputs = {k: v.to(self.nn_device) for k, v in enc.items()}

            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        out = self.model(**inputs)
                else:
                    out = self.model(**inputs)
                s_t, e_t = out.start_logits.float(), out.end_logits.float()
                _xla_mark_step(self.use_xla)
                s_logits = s_t.cpu().numpy()[:real_len]
                e_logits = e_t.cpu().numpy()[:real_len]
                _xla_mark_step(self.use_xla)

            for k in range(real_len):
                task_idx, rank_pos, doc_idx = flat_meta[b0 + k]
                decoded = self._decode_best_span(
                    start_logits=s_logits[k],
                    end_logits=e_logits[k],
                    seq_ids=seq_ids_batch[k],
                    offsets=offsets_batch[k].tolist(),
                    context_text=flat_ctxs[b0 + k],
                    rank_pos=rank_pos,
                    min_margin=min_margins[task_idx],
                    query_norm=q_norms[task_idx],
                    query_tokens=q_tok_sets[task_idx],
                    visited=visited_per_task[task_idx],
                    token_idf=idf_lookup,
                    default_idf=default_idf,
                )
                if decoded is not None:
                    eff_margin, span_txt, conf_cal = decoded
                    cands_per_task[task_idx].append((eff_margin, span_txt, conf_cal, doc_idx))

        # Deduplicate and keep up to Beam-2 distinct normalized spans per task
        out_beams: List[List[Tuple[str, float, int]]] = []
        for cand_list in cands_per_task:
            cand_list.sort(key=lambda item: -item[0])
            chosen: List[Tuple[str, float, int]] = []
            seen_norms: Set[str] = set()
            for _, span_txt, conf_cal, doc_idx in cand_list:
                sn = normalize_answer(span_txt)
                if sn not in seen_norms:
                    seen_norms.add(sn)
                    chosen.append((span_txt, conf_cal, doc_idx))
                    if len(chosen) >= 2:
                        break
            out_beams.append(chosen)
        return out_beams


# ---------------------------------------------------------------------------
# Stage 3 Iterative Retrieval Loop (Graph-Free, 1-DAG-Node-Per-Cycle)
# ---------------------------------------------------------------------------


class RetrieveCycleMixin:
    """
    Implements Stage 3 iterative graph-free multi-hop retrieval:
      - Hybrid flat scoring: `w_dense * (0.60 * doc_cos + 0.40 * sent_maxsim) + w_sparse * BM25`
      - Strictly 1 DAG node per retrieval cycle (default) with Beam-2 extractive span binding
      - Gram-Schmidt orthogonal residualization for un-decomposed / fallback hops
      - Cross-cycle Z-score + RRF potential aggregation
    """

    def _display_entity(self, norm_entity: str) -> str:
        """Return the original surface-cased entity string for a normalized entity key."""
        return self.ent_display.get(norm_entity, norm_entity)

    def _resolve_span_to_title_docs(self, span_text: str, visited: Set[str]) -> Tuple[List[str], List[int]]:
        """Map an extracted answer span to matching corpus passage titles (title-only lookup, no regex NER)."""
        span_norm = normalize_answer(span_text)
        matched_titles: List[str] = []
        target_docs: List[int] = []

        if span_norm and span_norm not in visited and span_norm in self.indexer.title_to_docs:
            matched_titles.append(span_norm)
            target_docs.extend(self.indexer.title_to_docs[span_norm])

        for title_cand in self.indexer.find_mentioned_titles(span_text):
            if title_cand not in visited and title_cand not in matched_titles:
                matched_titles.append(title_cand)
                for doc_idx in self.indexer.title_to_docs.get(title_cand, ()):
                    if doc_idx not in target_docs:
                        target_docs.append(doc_idx)

        return matched_titles, target_docs

    def _score_fallback_entity_bridges(
        self,
        top_docs: List[int],
        focus_query: str,
        focus_vec: np.ndarray,
        residual_vec: np.ndarray,
        full_query: str,
        visited: Set[str],
    ) -> List[Tuple[str, float, Optional[np.ndarray]]]:
        """Rank corpus titles mentioned in top-3 passages when SQuAD2 abstains on an intermediate hop."""
        assert self.indexer.doc_embs_np is not None
        doc_embs = self.indexer.doc_embs_np
        full_norm = normalize_answer(full_query)
        excluded = set(self.indexer.find_mentioned_titles(focus_query)) | set(self.indexer.find_mentioned_titles(full_query))

        scored: Dict[str, Tuple[float, Optional[np.ndarray]]] = {}
        for rank_p, doc_idx in enumerate(top_docs[:3]):
            rank_weight = 1.0 / (1.0 + 0.45 * rank_p)
            passage = self.indexer.passages[doc_idx]

            # Weight titles higher when they appear in sentences aligned with the query/residual
            title_sent_signal: Dict[str, float] = {}
            if (
                self.indexer.sent_embs_np is not None
                and doc_idx < len(self.indexer.doc_sent_spans)
                and doc_idx < len(self.passage_sentences)
            ):
                s0, s1 = self.indexer.doc_sent_spans[doc_idx]
                sents = self.passage_sentences[doc_idx]
                if s1 > s0 and len(sents) == (s1 - s0):
                    sent_vecs = self.indexer.sent_embs_np[s0:s1].astype(np.float32)
                    f_sims = sent_vecs @ focus_vec
                    r_sims = sent_vecs @ residual_vec
                    for off, sent_text in enumerate(sents):
                        sig = 0.55 * max(0.0, float(f_sims[off])) + 0.45 * max(0.0, float(r_sims[off]))
                        for title_cand in self.indexer.find_mentioned_titles(sent_text):
                            if sig > title_sent_signal.get(title_cand, -1.0):
                                title_sent_signal[title_cand] = sig

            mentioned = set(self.indexer.find_mentioned_titles(passage.text)) | set(self.indexer.doc_title_forms[doc_idx])
            for title_cand in mentioned:
                if title_cand in excluded or title_cand in full_norm or title_cand in visited:
                    continue
                idf_val = self.indexer.title_idf.get(title_cand, 0.0)
                if idf_val < 0.32:
                    continue

                sent_mult = (0.65 + 1.45 * title_sent_signal[title_cand]) if title_cand in title_sent_signal else 0.95
                title_targets = [td for td in self.indexer.title_to_docs.get(title_cand, ()) if td != doc_idx]
                if not title_targets:
                    continue
                best_td = max(title_targets, key=lambda td: float(np.dot(doc_embs[td], residual_vec)))
                res_align = max(0.0, float(np.dot(doc_embs[best_td], residual_vec)))
                score = rank_weight * idf_val * sent_mult * (1.35 + 1.55 * res_align)
                target_vec = doc_embs[best_td]

                if title_cand not in scored or score > scored[title_cand][0]:
                    scored[title_cand] = (score, target_vec)

        ranked = sorted(scored.items(), key=lambda item: -item[1][0])
        return [(title_cand, sc, tv) for title_cand, (sc, tv) in ranked[:4]]

    def _gram_schmidt_residual(
        self, original_query_vec: np.ndarray, visited_basis: List[np.ndarray], new_doc_idx: int
    ) -> np.ndarray:
        """
        Orthonormalize the highest-scoring sentence of `new_doc_idx` against `visited_basis`
        and project `original_query_vec` away from already-visited evidence directions.
        """
        assert self.indexer.doc_embs_np is not None
        if self.indexer.sent_embs_np is not None and new_doc_idx < len(self.indexer.doc_sent_spans):
            s0, s1 = self.indexer.doc_sent_spans[new_doc_idx]
            if s1 > s0:
                sent_vecs = self.indexer.sent_embs_np[s0:s1].astype(np.float32)
                anchor_vec = sent_vecs[int(np.argmax(sent_vecs @ original_query_vec))].copy()
            else:
                anchor_vec = self.indexer.doc_embs_np[new_doc_idx].copy()
        else:
            anchor_vec = self.indexer.doc_embs_np[new_doc_idx].copy()

        for basis_vec in visited_basis:
            anchor_vec = anchor_vec - float(np.dot(anchor_vec, basis_vec)) * basis_vec
        anchor_norm = float(np.linalg.norm(anchor_vec))
        if anchor_norm > 0.22 and len(visited_basis) < 4:
            visited_basis.append((anchor_vec / anchor_norm).astype(np.float32))

        residual = original_query_vec.copy()
        strength = 0.48 if len(visited_basis) == 1 else 0.72
        for basis_vec in visited_basis:
            overlap = float(np.dot(original_query_vec, basis_vec))
            if overlap > 0:
                residual = residual - strength * overlap * basis_vec
        return (residual / max(1e-6, float(np.linalg.norm(residual)))).astype(np.float32)

    def _score_cycle_candidates(
        self,
        active_local: List[int],
        batch_qs: List[str],
        cont_dense_vecs: List[np.ndarray],
        cued_bridges: List[List[str]],
        active_node_specs: List[List[Tuple[int, str, np.ndarray, float]]],
        plans: List[DAGPlan],
        cycle: int,
        verified_direct_all: List[bool],
    ) -> Tuple[np.ndarray, Dict[int, List[Tuple[int, str, np.ndarray]]]]:
        """
        Score all corpus passages for active queries in the current cycle using flat hybrid retrieval.
        For queries with active DAG subqueries, pure subquery scores replace the residual query score.
        """
        n_docs = len(self.indexer.passages)
        per_node_scores: Dict[int, List[Tuple[int, str, np.ndarray]]] = defaultdict(list)

        with torch.no_grad():
            # 1. Fallback continuous-query stream (used only when a query has no active DAG subquery)
            cont_vecs_np = np.stack([cont_dense_vecs[i] for i in active_local], axis=0)
            cont_lex = [
                f"{batch_qs[i]} {' '.join(cued_bridges[i])}".strip() if cued_bridges[i] else batch_qs[i]
                for i in active_local
            ]
            score_nd, _, _ = self.indexer.compute_hybrid_scores(
                cont_vecs_np, cont_lex, w_dense=self.w_dense, w_sparse=self.w_sparse
            )

            # 2. Batched scoring for all active DAG subqueries in this cycle
            subq_vecs: List[np.ndarray] = []
            subq_strs: List[str] = []
            subq_meta: List[Tuple[int, int, str]] = []  # (loc_i, slot_id, subq_str)
            locs_with_subqs: Set[int] = set()

            for loc_i, orig_i in enumerate(active_local):
                for slot_id, q_str, q_vec, _ in active_node_specs[orig_i]:
                    subq_vecs.append(q_vec)
                    subq_strs.append(q_str)
                    subq_meta.append((loc_i, slot_id, q_str))
                    locs_with_subqs.add(loc_i)

            if subq_vecs:
                subq_scores_nd, _, _ = self.indexer.compute_hybrid_scores(
                    np.stack(subq_vecs, axis=0), subq_strs, w_dense=self.w_dense, w_sparse=self.w_sparse
                )
                subq_scores_cpu = subq_scores_nd.T.cpu().numpy()

                for loc_i in locs_with_subqs:
                    score_nd[:, loc_i] = -1e9

                for k_sp, (loc_i, slot_id, q_str) in enumerate(subq_meta):
                    score_nd[:, loc_i] = torch.maximum(score_nd[:, loc_i], subq_scores_nd[:, k_sp])
                    if slot_id > 0:
                        per_node_scores[loc_i].append((slot_id, q_str, subq_scores_cpu[k_sp]))

            # 3. On Cycle 1, verify direct surface-comparison questions if both entities appear in Top-5
            if cycle == 1:
                top5_idx = torch.topk(score_nd, k=min(5, n_docs), dim=0).indices.cpu().numpy()
                for loc_i, orig_i in enumerate(active_local):
                    if plans[orig_i].is_direct_comp and not plans[orig_i].is_decomposed:
                        qn = normalize_answer(batch_qs[orig_i])
                        matched_titles = {
                            strip_title_disambiguation(self.indexer.passages[int(di)].title)
                            for di in top5_idx[:, loc_i]
                        }
                        matched_titles = {tb for tb in matched_titles if len(tb) >= 3 and tb in qn}
                        if len(matched_titles) >= 2:
                            verified_direct_all[orig_i] = True
                        else:
                            plans[orig_i].is_direct_comp = False

            scores_bn = score_nd.T.cpu().numpy()

        return scores_bn, per_node_scores

    @staticmethod
    def _calibrate_cycle_potentials(score_row: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute background-normalized Z-scores and add a Top-40 RRF rank bonus."""
        n_docs = len(score_row)
        k_hi = min(65, n_docs)
        k_lo = min(12, max(0, k_hi - 10))
        k_rrf = min(40, n_docs)

        top_sorted = np.sort(np.partition(score_row, -k_hi)[-k_hi:])[::-1]
        bg_slice = top_sorted[k_lo:] if len(top_sorted) > k_lo else top_sorted
        z_scores = (score_row - float(np.mean(bg_slice))) / max(0.020, float(np.std(bg_slice)))

        top_rk = np.argpartition(score_row, -k_rrf)[-k_rrf:]
        top_rk = top_rk[np.argsort(-score_row[top_rk])]
        potentials = z_scores.copy()
        for rank_pos, doc_idx in enumerate(top_rk, start=1):
            potentials[doc_idx] += 1.50 / (9.0 + rank_pos)
        return z_scores, potentials

    def _extract_cycle_spans(
        self,
        span_binder: NeuralSpanBinderBeam2,
        continuing_locs: List[int],
        active_local: List[int],
        plans: List[DAGPlan],
        per_node_scores: Dict[int, List[Tuple[int, str, np.ndarray]]],
        executed_slots: List[Set[int]],
        visited_set: List[Set[str]],
        multi_root_anchors: List[List[int]],
        cycle: int,
    ) -> Dict[Tuple[int, int], List[Tuple[str, float, int]]]:
        """Run batched Beam-2 extractive span binding for every active intermediate DAG node."""
        subqs: List[str] = []
        passages_per_task: List[List[Tuple[int, str]]] = []
        visited_per_task: List[Set[str]] = []
        margins: List[float] = []
        meta: List[Tuple[int, int]] = []  # (orig_i, slot_id)

        for loc_i in continuing_locs:
            orig_i = active_local[loc_i]
            plan = plans[orig_i]
            if not plan.is_decomposed:
                continue

            # Merge Beam-1 and Beam-2 score rows if both ran for the same slot_id
            by_slot: Dict[int, Tuple[str, np.ndarray]] = {}
            for slot_id, q_str, score_row in per_node_scores.get(loc_i, []):
                if slot_id in executed_slots[orig_i]:
                    continue
                if slot_id not in by_slot:
                    by_slot[slot_id] = (q_str, score_row.copy())
                else:
                    by_slot[slot_id] = (by_slot[slot_id][0], np.maximum(by_slot[slot_id][1], score_row))

            for slot_id, (q_str, score_row) in by_slot.items():
                top_k = 3 if len(plan.nodes) >= 3 else 2
                top_docs = np.argsort(-score_row)[:top_k].tolist()
                if cycle == 1 and len(by_slot) >= 2 and top_docs and top_docs[0] not in multi_root_anchors[orig_i]:
                    multi_root_anchors[orig_i].append(int(top_docs[0]))

                min_margin = 0.65 if (cycle >= 2 and len(plan.nodes) >= 3) else 0.85
                subqs.append(q_str)
                passages_per_task.append(
                    [(int(d), f"{self.indexer.passages[int(d)].title}: {self.indexer.passages[int(d)].text}") for d in top_docs]
                )
                visited_per_task.append(visited_set[orig_i])
                margins.append(min_margin)
                meta.append((orig_i, slot_id))

        beams_by_slot: Dict[Tuple[int, int], List[Tuple[str, float, int]]] = {}
        if subqs:
            token_idf_map, default_idf = self.indexer.get_token_idf_map()
            extracted = span_binder.extract_beam2_spans_batch(
                subqs,
                passages_per_task,
                visited_per_task,
                margins,
                token_idf=token_idf_map,
                default_idf=default_idf,
            )
            for (orig_i, slot_id), beam_res in zip(meta, extracted):
                executed_slots[orig_i].add(slot_id)
                if beam_res:
                    beams_by_slot[(orig_i, slot_id)] = beam_res
        return beams_by_slot

    def retrieve_batch(
        self,
        examples: List[QAExample],
        q_vecs_np: np.ndarray,
        embedder: Any,
        span_binder: NeuralSpanBinderBeam2,
        top_k_eval: int = 20,
        query_batch_size: int = 128,
        precomputed_plans: Optional[Dict[str, DAGPlan]] = None,
    ) -> List[RetrievalTrace]:
        """Run graph-free, multi-cycle DAG retrieval over a batch of `QAExample` queries."""
        assert self.indexer.doc_embs_t is not None and self.indexer.doc_embs_np is not None

        traces: List[RetrievalTrace] = []
        n_docs = len(self.indexer.passages)
        k_out = min(top_k_eval, n_docs)
        k_base_pool = min(28, n_docs)
        max_cycles = 5

        for b0 in range(0, len(examples), query_batch_size):
            b1 = min(len(examples), b0 + query_batch_size)
            batch_exs = examples[b0:b1]
            batch_qs = [ex.question for ex in batch_exs]
            batch_q_vecs = q_vecs_np[b0:b1]
            bsz = len(batch_exs)

            t_batch0 = time.perf_counter()
            plans: List[DAGPlan] = [
                precomputed_plans[ex.qid]
                if (precomputed_plans is not None and ex.qid in precomputed_plans)
                else build_fallback_plan(ex.question, max_nodes=max_cycles)
                for ex in batch_exs
            ]

            # Encode Layer-1 root subqueries for Cycle 1 (strictly 1 root node if strict_one_node_per_cycle=True)
            active_node_specs: List[List[Tuple[int, str, np.ndarray, float]]] = [[] for _ in range(bsz)]
            c1_strs: List[str] = []
            c1_meta: List[Tuple[int, int, str]] = []
            for i, plan in enumerate(plans):
                if plan.is_decomposed:
                    roots = plan.non_final_root_nodes[:1] if self.strict_one_node_per_cycle else plan.non_final_root_nodes
                    for root in roots:
                        c1_meta.append((i, root.slot_id, root.template))
                        c1_strs.append(root.template)

            if c1_strs:
                c1_embs = embedder.encode(c1_strs, batch_size=256, max_length=96, normalize_embeddings=True)
                for (orig_i, slot_id, q_str), vec in zip(c1_meta, c1_embs):
                    active_node_specs[orig_i].append((slot_id, q_str, vec, 1.0))

            # Per-query execution state across cycles
            slot_bindings: List[Dict[int, Tuple[str, Optional[str]]]] = [{} for _ in range(bsz)]
            slot_meta: List[Dict[int, Tuple[str, float, int]]] = [{} for _ in range(bsz)]
            executed_slots: List[Set[int]] = [set() for _ in range(bsz)]
            instantiated_subqs: List[List[str]] = [
                [q_s for _, q_s, _, _ in active_node_specs[i]] if plans[i].is_decomposed else [batch_qs[i]]
                for i in range(bsz)
            ]
            verified_subqs: List[List[VerifiedSubQuery]] = [[] for _ in range(bsz)]
            neural_links: List[List[Tuple[int, int]]] = [[] for _ in range(bsz)]
            visited_ents: List[Set[str]] = [set() for _ in range(bsz)]
            ordered_bridges: List[List[str]] = [[] for _ in range(bsz)]
            cued_bridges: List[List[str]] = [[] for _ in range(bsz)]
            locked_anchors: List[List[int]] = [[] for _ in range(bsz)]
            gs_bases: List[List[np.ndarray]] = [[] for _ in range(bsz)]
            cont_dense_vecs = [batch_q_vecs[i].copy() for i in range(bsz)]
            multi_root_anchors: List[List[int]] = [[] for _ in range(bsz)]

            active_mask = [True] * bsz
            cycles_done = [0] * bsz
            verified_direct = [False] * bsz
            verified_dual = [False] * bsz

            c1_scores_all: Optional[np.ndarray] = None
            last_scores_all: Optional[np.ndarray] = None
            cycle_potentials = np.full((max_cycles, bsz, n_docs), -1e9, dtype=np.float32)
            best_score_bn = np.full((bsz, n_docs), -1e9, dtype=np.float32)
            best_z_bn = np.full((bsz, n_docs), -1e9, dtype=np.float32)
            best_cycle_src = np.ones((bsz, n_docs), dtype=np.int32)

            for cycle in range(1, max_cycles + 1):
                active_local = [i for i, act in enumerate(active_mask) if act]
                if not active_local:
                    break

                # Step 1: Flat hybrid retrieval for all active queries & DAG subqueries
                scores_sub, per_node_scores = self._score_cycle_candidates(
                    active_local=active_local,
                    batch_qs=batch_qs,
                    cont_dense_vecs=cont_dense_vecs,
                    cued_bridges=cued_bridges,
                    active_node_specs=active_node_specs,
                    plans=plans,
                    cycle=cycle,
                    verified_direct_all=verified_direct,
                )

                if cycle == 1:
                    c1_scores_all = scores_sub.copy()
                    last_scores_all = scores_sub.copy()
                else:
                    assert last_scores_all is not None
                    for loc_i, orig_i in enumerate(active_local):
                        last_scores_all[orig_i] = scores_sub[loc_i]

                # Step 2: Calibrate per-cycle Z-scores + RRF potentials
                for loc_i, orig_i in enumerate(active_local):
                    cycles_done[orig_i] = cycle
                    sc_row = scores_sub[loc_i]
                    z_cal, pot_c = self._calibrate_cycle_potentials(sc_row)
                    cycle_potentials[cycle - 1, orig_i] = pot_c

                    if cycle == 1:
                        best_z_bn[orig_i] = z_cal
                        best_score_bn[orig_i] = sc_row
                    else:
                        improved = z_cal > (best_z_bn[orig_i] + 0.10)
                        best_z_bn[orig_i] = np.where(improved, z_cal, best_z_bn[orig_i])
                        best_score_bn[orig_i] = np.where(improved, sc_row, best_score_bn[orig_i])
                        best_cycle_src[orig_i] = np.where(improved, cycle, best_cycle_src[orig_i])

                if cycle == max_cycles:
                    break

                # Step 3: Decide which queries proceed to the next cycle
                top30_by_loc = [np.argsort(-scores_sub[loc_i])[:30] for loc_i in range(len(active_local))]
                continuing_locs: List[int] = []
                for loc_i, orig_i in enumerate(active_local):
                    if cycle == 1 and verified_direct[orig_i]:
                        active_mask[orig_i] = False
                        continue
                    target = plans[orig_i].target_cycles(max_cycles, strict_one_node_per_cycle=self.strict_one_node_per_cycle)
                    if cycle >= target or len(top30_by_loc[loc_i]) < 3:
                        active_mask[orig_i] = False
                        continue
                    continuing_locs.append(loc_i)

                if not continuing_locs:
                    break

                # Step 4: Beam-2 extractive span binding for active intermediate DAG nodes
                beams_by_slot = self._extract_cycle_spans(
                    span_binder=span_binder,
                    continuing_locs=continuing_locs,
                    active_local=active_local,
                    plans=plans,
                    per_node_scores=per_node_scores,
                    executed_slots=executed_slots,
                    visited_set=visited_ents,
                    multi_root_anchors=multi_root_anchors,
                    cycle=cycle,
                )

                # Step 5: Bind slots, update Gram-Schmidt residuals, and schedule next DAG node(s)
                next_specs: List[Tuple[int, int, str, float, str, int, bool]] = []
                # (orig_i, eff_slot_id, query_str, conf_weight, bound_ans, src_doc_idx, is_primary)

                for loc_i in continuing_locs:
                    orig_i = active_local[loc_i]
                    plan = plans[orig_i]
                    top30 = top30_by_loc[loc_i]
                    active_node_specs[orig_i] = []

                    front_doc = next((int(d) for d in top30[:5] if int(d) not in locked_anchors[orig_i]), int(top30[0]))
                    locked_anchors[orig_i].append(front_doc)
                    if cycle == 1 and len(multi_root_anchors[orig_i]) >= 2:
                        verified_dual[orig_i] = True

                    q_perp = self._gram_schmidt_residual(batch_q_vecs[orig_i], gs_bases[orig_i], front_doc)
                    chosen_ents: List[str] = []
                    target_vecs: List[np.ndarray] = []
                    newly_bound = False
                    last_ans, last_conf, last_src = "", 0.0, front_doc

                    # Harvest extracted neural spans for completed intermediate nodes
                    for node in plan.nodes[:-1]:
                        beam_list = beams_by_slot.get((orig_i, node.slot_id))
                        if not beam_list:
                            continue
                        newly_bound = True
                        prim_txt, prim_conf, prim_src = beam_list[0]
                        sec_txt = beam_list[1][0] if len(beam_list) > 1 else None
                        slot_bindings[orig_i][node.slot_id] = (prim_txt, sec_txt)
                        slot_meta[orig_i][node.slot_id] = (prim_txt, prim_conf, prim_src)
                        if prim_src not in locked_anchors[orig_i]:
                            locked_anchors[orig_i].append(prim_src)
                            if prim_src != front_doc:
                                q_perp = self._gram_schmidt_residual(batch_q_vecs[orig_i], gs_bases[orig_i], prim_src)
                        last_ans, last_conf, last_src = prim_txt, prim_conf, prim_src

                        for sp_txt, _, sp_src in beam_list:
                            m_ents, m_tdocs = self._resolve_span_to_title_docs(sp_txt, visited_ents[orig_i])
                            for ent in m_ents:
                                if ent not in chosen_ents:
                                    chosen_ents.append(ent)
                            if m_tdocs:
                                best_td = max(m_tdocs, key=lambda td: float(np.dot(self.indexer.doc_embs_np[td], q_perp)))
                                target_vecs.append(self.indexer.doc_embs_np[best_td])
                                for td in m_tdocs[:3]:
                                    neural_links[orig_i].append((sp_src, td))

                    # Fallback entity bridges (also backs up deep-chain slots if SQuAD2 abstained)
                    fb_ranked = self._score_fallback_entity_bridges(
                        top30[:3].tolist(), batch_qs[orig_i], cont_dense_vecs[orig_i], q_perp, batch_qs[orig_i], visited_ents[orig_i]
                    )
                    for ent_fb, _, vec_fb in fb_ranked:
                        if len(chosen_ents) >= 4:
                            break
                        if ent_fb not in chosen_ents:
                            chosen_ents.append(ent_fb)
                            if not target_vecs and vec_fb is not None:
                                target_vecs.append(vec_fb)

                    if plan.is_decomposed and len(plan.nodes) >= 3 and fb_ranked:
                        for node in plan.nodes[:-1]:
                            if node.slot_id in executed_slots[orig_i] and node.slot_id not in slot_bindings[orig_i]:
                                fb_disp = self._display_entity(fb_ranked[0][0])
                                slot_bindings[orig_i][node.slot_id] = (fb_disp, None)
                                slot_meta[orig_i][node.slot_id] = (fb_disp, 0.62, front_doc)
                                last_ans, last_conf, last_src = fb_disp, 0.62, front_doc
                                newly_bound = True

                    # Schedule the next ready DAG node (strictly 1 node/cycle when enabled)
                    if plan.is_decomposed and (newly_bound or self.strict_one_node_per_cycle):
                        final_sid = plan.nodes[-1].slot_id
                        scheduled = 0
                        for cand_node in plan.nodes:
                            if cand_node.slot_id in executed_slots[orig_i]:
                                continue
                            if (not self.strict_one_node_per_cycle) and (not cand_node.depends_on):
                                continue

                            eff_sid = cand_node.slot_id if cand_node.slot_id != final_sid else -final_sid
                            if not cand_node.depends_on:
                                if cand_node.slot_id == final_sid:
                                    executed_slots[orig_i].add(cand_node.slot_id)
                                next_specs.append((orig_i, eff_sid, cand_node.template, 1.0, "", -1, True))
                                newly_bound = True
                                scheduled += 1
                            elif all(dep in slot_bindings[orig_i] for dep in cand_node.depends_on):
                                q_prim = instantiate_dag_template(cand_node.template, slot_bindings[orig_i], use_secondary=False)
                                q_sec = instantiate_dag_template(cand_node.template, slot_bindings[orig_i], use_secondary=True)
                                if q_prim:
                                    if cand_node.slot_id == final_sid:
                                        executed_slots[orig_i].add(cand_node.slot_id)
                                    dep_infos = [slot_meta[orig_i][d] for d in cand_node.depends_on if d in slot_meta[orig_i]]
                                    c_dep = min((x[1] for x in dep_infos), default=last_conf)
                                    ans_dep = " | ".join(x[0] for x in dep_infos) if dep_infos else last_ans
                                    src_dep = dep_infos[-1][2] if dep_infos else last_src
                                    next_specs.append((orig_i, eff_sid, q_prim, c_dep, ans_dep, src_dep, True))
                                    if q_sec and q_sec != q_prim:
                                        next_specs.append((orig_i, eff_sid, q_sec, 0.85 * c_dep, ans_dep, src_dep, False))
                                    newly_bound = True
                                    scheduled += 1

                            if self.strict_one_node_per_cycle and scheduled >= 1:
                                break

                    if not chosen_ents and not newly_bound:
                        active_mask[orig_i] = False
                        continue

                    visited_ents[orig_i].update(chosen_ents)
                    for ent in chosen_ents:
                        if ent not in ordered_bridges[orig_i]:
                            ordered_bridges[orig_i].append(ent)
                    cued_bridges[orig_i] = chosen_ents

                    # Update fallback continuous query vector with cycle-decaying original-query gravity
                    if plan.is_deep:
                        w0 = 0.50 if cycle == 1 else (0.32 if cycle == 2 else 0.18)
                    else:
                        w0 = 0.52 if target_vecs else 0.60

                    if target_vecs:
                        mean_target = np.mean(np.stack(target_vecs, axis=0), axis=0)
                        mean_target /= max(1e-6, float(np.linalg.norm(mean_target)))
                        rem = 1.0 - w0
                        q_next = w0 * batch_q_vecs[orig_i] + (0.62 * rem) * q_perp + (0.38 * rem) * mean_target
                    else:
                        q_next = w0 * batch_q_vecs[orig_i] + (1.0 - w0) * q_perp
                    cont_dense_vecs[orig_i] = (q_next / max(1e-6, float(np.linalg.norm(q_next)))).astype(np.float32)

                # Step 6: Batch-encode all newly instantiated subqueries for Cycle + 1
                if next_specs:
                    enc_vecs = embedder.encode([s[2] for s in next_specs], batch_size=256, max_length=96, normalize_embeddings=True)
                    for (orig_i, eff_sid, q_str, conf_w, ans_s, src_d, is_prim), vec in zip(next_specs, enc_vecs):
                        active_node_specs[orig_i].append((max(0, eff_sid), q_str, vec, conf_w))
                        if is_prim:
                            if q_str not in instantiated_subqs[orig_i]:
                                instantiated_subqs[orig_i].append(q_str)
                            verified_subqs[orig_i].append(
                                VerifiedSubQuery(
                                    text=q_str,
                                    slot_answer=ans_s,
                                    confidence=conf_w,
                                    source_doc_idx=src_d,
                                    cycle_idx=cycle + 1,
                                    slot_id=abs(eff_sid),
                                    is_deep_chain=(len(plans[orig_i].nodes) >= 3),
                                )
                            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            per_q_ms = ((time.perf_counter() - t_batch0) * 1000.0) / max(1, bsz)

            assert c1_scores_all is not None and last_scores_all is not None
            for i, ex in enumerate(batch_exs):
                traces.append(
                    self._assemble_query_trace(
                        ex=ex,
                        query_vec=batch_q_vecs[i],
                        plan=plans[i],
                        c1_scores=c1_scores_all[i],
                        last_scores=last_scores_all[i],
                        cycle_pots=cycle_potentials[: cycles_done[i], i, :],
                        best_scores=best_score_bn[i],
                        best_cycle_src=best_cycle_src[i],
                        instantiated_subqs=instantiated_subqs[i],
                        verified_subqs=verified_subqs[i],
                        ordered_bridges=ordered_bridges[i],
                        neural_link_pairs=neural_links[i],
                        multi_root_docs=multi_root_anchors[i],
                        is_direct_comp=verified_direct[i],
                        is_dual_branch=verified_dual[i],
                        cycles_executed=cycles_done[i],
                        latency_ms=per_q_ms,
                        k_base_pool=k_base_pool,
                        k_out=k_out,
                    )
                )

        return traces

    def _assemble_query_trace(
        self,
        ex: QAExample,
        query_vec: np.ndarray,
        plan: DAGPlan,
        c1_scores: np.ndarray,
        last_scores: np.ndarray,
        cycle_pots: np.ndarray,
        best_scores: np.ndarray,
        best_cycle_src: np.ndarray,
        instantiated_subqs: List[str],
        verified_subqs: List[VerifiedSubQuery],
        ordered_bridges: List[str],
        neural_link_pairs: List[Tuple[int, int]],
        multi_root_docs: List[int],
        is_direct_comp: bool,
        is_dual_branch: bool,
        cycles_executed: int,
        latency_ms: float,
        k_base_pool: int,
        k_out: int,
    ) -> RetrievalTrace:
        """Aggregate cross-cycle potentials, build the candidate pool, select Top-K, and score confidence."""
        c1_top_idx = np.argsort(-c1_scores)[:k_out]
        c1_doc_ids = [self.indexer.passages[int(idx)].doc_id for idx in c1_top_idx]

        # Weight cycle potentials with gentle decay across hops
        weights = (
            np.array([1.00, 0.96, 0.93, 0.90, 0.88], dtype=np.float32)
            if plan.is_deep
            else np.array([1.00, 0.92, 0.85, 0.80, 0.76], dtype=np.float32)
        )[:cycles_executed]
        weighted_pots = cycle_pots * weights[:, None]
        peak_cycle_zero = np.argmax(weighted_pots, axis=0)
        max_pot = np.max(weighted_pots, axis=0)
        pos_pot = np.maximum(0.0, weighted_pots - 0.50)
        sec_pot = np.sum(pos_pot, axis=0) - np.take_along_axis(pos_pot, peak_cycle_zero[None, :], axis=0)[0]
        phi_scores = max_pot + 0.24 * sec_pot

        # Top-28 base pool + up to 6 verified late-cycle subquery winners on deep chains
        top28 = np.argpartition(phi_scores, -k_base_pool)[-k_base_pool:].tolist()
        cand_sorted = sorted(top28, key=lambda idx: -float(phi_scores[idx]))
        max_extras = 6 if plan.is_deep else 2
        if verified_subqs:
            cand_set = set(cand_sorted)
            extras: List[int] = []
            for vsq in verified_subqs:
                c_step = min(vsq.cycle_idx - 1, cycles_executed - 1)
                if c_step >= 1:
                    for td in np.argsort(-cycle_pots[c_step])[:2].tolist():
                        if td not in cand_set and float(cycle_pots[c_step, td]) >= 2.95:
                            cand_set.add(td)
                            extras.append(td)
                            if len(extras) >= max_extras:
                                break
                if len(extras) >= max_extras:
                    break
            cand_sorted = sorted(cand_sorted + extras, key=lambda idx: -float(phi_scores[idx]))

        links_set = set(neural_link_pairs) if neural_link_pairs else None
        final_indices = self._select_diverse_top_passages(
            cand_indices=cand_sorted,
            pool_scores=phi_scores,
            c1_scores=cycle_pots[0],
            peak_cycle=peak_cycle_zero + 1,
            question=ex.question,
            is_direct_comp=is_direct_comp,
            is_dual_branch=is_dual_branch,
            multi_root_docs=multi_root_docs,
            neural_links=links_set,
            is_deep_plan=plan.is_deep,
            k_out=k_out,
        )

        final_passages = [
            ScoredPassage(
                passage=self.indexer.passages[idx],
                doc_idx=idx,
                raw_score=float(best_scores[idx]),
                net_score=float(best_scores[idx]),
                calibrated_z=float(phi_scores[idx]),
                hop_source=f"cycle_{int(best_cycle_src[idx])}",
            )
            for idx in final_indices
        ]
        final_doc_ids = [sp.passage.doc_id for sp in final_passages]

        ev_conf, abstain_pred = self._compute_answerability_confidence(
            ex.question, query_vec, final_passages, c1_scores, links_set
        )
        pre_g, pre_d, post_g, post_d, pruned5, pre_t5_golds = self._compute_retrieval_diagnostics(
            c1_scores, last_scores, set(final_doc_ids[:5]), ex.gold_doc_ids
        )

        return RetrievalTrace(
            final_passages=final_passages,
            cycle_1_doc_ids=c1_doc_ids,
            final_doc_ids=final_doc_ids,
            pool_indices=cand_sorted,
            pool_scores=[float(phi_scores[idx]) for idx in cand_sorted],
            pool_cycle_pots=cycle_pots[:, cand_sorted].copy(),
            instantiated_subqueries=instantiated_subqs,
            verified_subqueries=verified_subqs,
            ordered_bridges=ordered_bridges,
            neural_link_pairs=neural_link_pairs,
            is_decomposed=plan.is_decomposed,
            num_dag_nodes=len(plan.nodes),
            num_dag_layers=plan.num_layers,
            verified_direct_comp=is_direct_comp,
            verified_dual_branch=is_dual_branch,
            cycles_executed=cycles_executed,
            latency_ms=latency_ms,
            abstain_predicted=abstain_pred,
            evidence_confidence=ev_conf,
            pre_gate_top_distractor_score=pre_d,
            pre_gate_min_gold_score=pre_g,
            post_gate_top_distractor_score=post_d,
            post_gate_min_gold_score=post_g,
            pruned_gold_ids_at_5=pruned5,
            pre_top5_gold_ids=pre_t5_golds,
        )

    def _compute_answerability_confidence(
        self,
        question_text: str,
        original_query_vec: np.ndarray,
        final_passages: List[ScoredPassage],
        c1_scores: np.ndarray,
        neural_links: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[float, bool]:
        """Estimate answerability confidence from rare-term coverage, residual alignment, and bridge links."""
        if not final_passages:
            return 0.0, True
        assert self.indexer.doc_embs_np is not None

        k_hi = min(65, len(c1_scores))
        k_lo = min(15, max(0, k_hi - 10))
        top_raw = np.sort(np.partition(c1_scores, -k_hi)[-k_hi:])[::-1]
        bg_mean = float(np.mean(top_raw[k_lo:] if len(top_raw) > k_lo else top_raw))

        top1 = final_passages[0]
        top1_idx = top1.doc_idx
        q_tokens = tokenize_bm25(question_text)
        rare_tokens = [
            tok for tok in q_tokens
            if tok in self.indexer.vocab and float(self.indexer.token_idf[self.indexer.vocab[tok]]) >= 3.5
        ] or [tok for tok in q_tokens if tok in self.indexer.vocab]

        if rare_tokens:
            top5_tokens: Set[str] = set()
            for sp in final_passages[:5]:
                top5_tokens.update(tokenize_bm25(f"{sp.passage.title} {sp.passage.text}"))
            rare_coverage = sum(1 for tok in rare_tokens if tok in top5_tokens) / len(rare_tokens)
        else:
            rare_coverage = 0.5

        if self.indexer.sent_embs_np is not None and top1_idx < len(self.indexer.doc_sent_spans):
            s0, s1 = self.indexer.doc_sent_spans[top1_idx]
            sent_vecs = self.indexer.sent_embs_np[s0:s1].astype(np.float32)
            sent_sims = sent_vecs @ original_query_vec
            best_s = int(np.argmax(sent_sims))
            anchor_vec = sent_vecs[best_s]
            hop1_sim = float(sent_sims[best_s])
        else:
            anchor_vec = self.indexer.doc_embs_np[top1_idx]
            hop1_sim = float(np.dot(anchor_vec, original_query_vec))

        orth_res = original_query_vec - float(np.dot(original_query_vec, anchor_vec)) * anchor_vec
        orth_res = orth_res / max(1e-6, float(np.linalg.norm(orth_res)))

        top1_title = strip_title_disambiguation(top1.passage.title)
        hop2_cands = [
            sp for sp in final_passages[1:6]
            if strip_title_disambiguation(sp.passage.title) != top1_title
        ] or final_passages[1:3]

        best_hop2_sim = 0.0
        has_link = False
        for sp in hop2_cands:
            c_idx = sp.doc_idx
            fwd, bwd = self._has_causal_bridge_link(top1_idx, c_idx, neural_links)
            has_link = has_link or fwd or bwd
            if self.indexer.sent_embs_np is not None and c_idx < len(self.indexer.doc_sent_spans):
                cs0, cs1 = self.indexer.doc_sent_spans[c_idx]
                c_sim = float(np.max(self.indexer.sent_embs_np[cs0:cs1].astype(np.float32) @ orth_res)) if cs1 > cs0 else 0.0
            else:
                c_sim = float(np.dot(self.indexer.doc_embs_np[c_idx], orth_res))
            best_hop2_sim = max(best_hop2_sim, c_sim)

        margin_above_bg = max(0.0, float(top1.raw_score) - bg_mean)
        confidence = (
            0.28 * hop1_sim
            + 0.22 * rare_coverage
            + 0.32 * best_hop2_sim
            + 0.08 * margin_above_bg
            + (0.10 if has_link else 0.0)
        )
        return float(confidence), bool(confidence < 0.555)

    def _compute_retrieval_diagnostics(
        self, c1_row: np.ndarray, last_row: np.ndarray, final_top5_ids: Set[str], gold_ids: Set[str]
    ) -> Tuple[float, float, float, float, Set[str], Set[str]]:
        """Compute gold vs. distractor score margins and Top-5 gold drops across cycles."""
        if not gold_ids:
            return 0.0, 0.0, 0.0, 0.0, set(), set()
        gold_indices = [self.indexer.doc_id_to_idx[gid] for gid in gold_ids if gid in self.indexer.doc_id_to_idx]
        if not gold_indices:
            return 0.0, 0.0, 0.0, 0.0, set(), set()

        pre_min_gold = float(c1_row[gold_indices].min())
        post_min_gold = float(last_row[gold_indices].min())
        saved_c1, saved_last = c1_row[gold_indices].copy(), last_row[gold_indices].copy()
        c1_row[gold_indices] = -1e9
        last_row[gold_indices] = -1e9
        pre_max_dist, post_max_dist = float(c1_row.max()), float(last_row.max())
        c1_row[gold_indices] = saved_c1
        last_row[gold_indices] = saved_last

        top5_k = min(5, len(c1_row))
        pre_top5_idx = set(np.argpartition(c1_row, -top5_k)[-top5_k:].tolist())
        pre_top5_golds = {self.indexer.passages[g].doc_id for g in gold_indices if g in pre_top5_idx}
        return pre_min_gold, pre_max_dist, post_min_gold, post_max_dist, (pre_top5_golds - final_top5_ids), pre_top5_golds
