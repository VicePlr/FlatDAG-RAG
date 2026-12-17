"""Stage 4: Retrieve Cycle (hybrid scoring, optional boost/penalty, graph PPR, span extraction, and multi-hop loop)."""

from __future__ import annotations

from collections import defaultdict
import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .stage3_decompose import DAGPlanV32, build_dag_plan_v32, instantiate_dag_template

_CONTENT_IGNORE = {
    "who", "what", "which", "whose", "whom", "is", "are", "was", "were",
    "do", "does", "did", "has", "have", "had", "be", "been", "can", "could", "will", "would",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "as",
    "and", "or", "name", "title", "called", "found", "located",
}
from .types import (
    _PAREN_DISAMBIG_RE,
    QAExample,
    RetrievalTraceV32,
    ScoredPassage,
    VerifiedSubQueryV32,
    _xla_mark_step,
    extract_passage_entities,
    normalize_answer,
    tokenize_bm25,
)

class NeuralSpanBinderBeam2:
    """
    Batched extractive QA span binder (`deepset/roberta-base-squad2`).
    Reads up to Top-3 passages per active DAG subquery and returns up to 2 distinct verified
    bridge entity spans `[(span_1, conf_1, doc_1), (span_2, conf_2, doc_2)]` using
    layer-adaptive no-answer margins for 3-hop and 4-hop continuation.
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

    def extract_beam2_spans_batch(
        self,
        subqueries: List[str],
        passage_lists: List[List[Tuple[int, str]]],  # Per task: up to 3 (doc_idx, "{title}: {text}")
        visited_per_task: List[Set[str]],
        min_margins: List[float],
        batch_size: int = 128,
    ) -> List[List[Tuple[str, float, int]]]:
        """Returns per task a list of 0, 1, or 2 distinct `(span_str, calibrated_conf, source_doc_idx)` tuples."""
        flat_qs: List[str] = []
        flat_ctxs: List[str] = []
        flat_meta: List[Tuple[int, int, int]] = []  # (task_i, rank_p, doc_idx)

        for ti, (sq, plist) in enumerate(zip(subqueries, passage_lists)):
            for rank_p, (d_idx, p_str) in enumerate(plist[:3]):
                flat_qs.append(sq)
                flat_ctxs.append(p_str)
                flat_meta.append((ti, rank_p, d_idx))

        if not flat_qs:
            return [[] for _ in subqueries]

        cands_per_task: List[List[Tuple[float, str, float, int]]] = [[] for _ in subqueries]
        q_norms = [normalize_answer(sq) for sq in subqueries]
        q_tok_sets = [set(qn.split()) - _CONTENT_IGNORE for qn in q_norms]

        for b0 in range(0, len(flat_qs), batch_size):
            b1 = min(len(flat_qs), b0 + batch_size)
            real_m = b1 - b0
            q_chunk = [q_s[:240] for q_s in flat_qs[b0:b1]]
            c_chunk = flat_ctxs[b0:b1]
            if self.use_xla and real_m < batch_size:
                q_chunk = q_chunk + [q_chunk[0]] * (batch_size - real_m)
                c_chunk = c_chunk + [c_chunk[0]] * (batch_size - real_m)

            enc = self.tokenizer(
                q_chunk,
                c_chunk,
                truncation="only_second",
                max_length=384,
                padding="max_length" if self.use_xla else True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            seq_ids_list = [enc.sequence_ids(k) for k in range(real_m)]
            offsets_batch = enc.pop("offset_mapping")[:real_m]
            inputs = {k: v.to(self.nn_device) for k, v in enc.items()}

            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        out = self.model(**inputs)
                else:
                    out = self.model(**inputs)
                s_t = out.start_logits.float()
                e_t = out.end_logits.float()
                _xla_mark_step(self.use_xla)
                s_logits = s_t.cpu().numpy()[:real_m]
                e_logits = e_t.cpu().numpy()[:real_m]
                _xla_mark_step(self.use_xla)

            for k in range(real_m):
                ti, rank_p, d_idx = flat_meta[b0 + k]
                min_m = min_margins[ti]
                ctx_str = flat_ctxs[b0 + k]
                seq_ids = seq_ids_list[k]
                offs = offsets_batch[k].tolist()
                sl = s_logits[k]
                el = e_logits[k]

                null_score = float(sl[0] + el[0])
                ctx_positions = [pos for pos, sid in enumerate(seq_ids) if sid == 1 and offs[pos][1] > offs[pos][0]]
                if not ctx_positions:
                    continue

                ctx_arr = np.asarray(ctx_positions, dtype=np.int32)
                top_s = ctx_arr[np.argsort(-sl[ctx_arr])[:6]]
                top_e = ctx_arr[np.argsort(-el[ctx_arr])[:6]]

                cand_spans: List[Tuple[float, str]] = []
                for si in top_s:
                    for ei in top_e:
                        if ei < si or (ei - si) > 11:
                            continue
                        c0, c1 = offs[int(si)][0], offs[int(ei)][1]
                        if c1 <= c0:
                            continue
                        raw_span = ctx_str[c0:c1].strip(" \t\n.,;:!?\"'()[]{}")
                        if len(raw_span) < 2 or len(raw_span) > 75:
                            continue
                        cand_spans.append((float(sl[int(si)] + el[int(ei)]) - null_score, raw_span))

                if not cand_spans:
                    continue
                cand_spans.sort(key=lambda x: -x[0])

                for margin, sp_txt in cand_spans:
                    eff_margin = margin - (0.60 * rank_p)
                    if eff_margin < min_m:
                        break
                    sp_norm = normalize_answer(sp_txt)
                    if not sp_norm or len(sp_norm) < 2 or sp_norm in visited_per_task[ti]:
                        continue
                    sp_toks = set(sp_norm.split()) - _CONTENT_IGNORE
                    if not sp_toks:
                        continue
                    overlap = len(sp_toks & q_tok_sets[ti]) / max(1, len(sp_toks))
                    if sp_norm in q_norms[ti] or overlap >= 0.65:
                        continue

                    sig = float(1.0 / (1.0 + math.exp(-(eff_margin - min_m) / 2.2)))
                    conf_cal = min(0.98, 0.60 + 0.76 * (sig - 0.50))
                    cands_per_task[ti].append((eff_margin, sp_txt, conf_cal, d_idx))
                    break

        out_beams: List[List[Tuple[str, float, int]]] = []
        for c_list in cands_per_task:
            if not c_list:
                out_beams.append([])
                continue
            c_list.sort(key=lambda x: -x[0])
            chosen: List[Tuple[str, float, int]] = []
            seen_norms: Set[str] = set()
            for _, sp_txt, conf_cal, d_idx in c_list:
                sn = normalize_answer(sp_txt)
                if sn not in seen_norms:
                    seen_norms.add(sn)
                    chosen.append((sp_txt, conf_cal, d_idx))
                    if len(chosen) >= 2:
                        break
            out_beams.append(chosen)
        return out_beams


class RetrieveCycleMixin:
    """Implements Stage 4 multi-cycle iterative retrieval, graph PPR, and Gram-Schmidt residualization."""

    def _disp(self, norm_ent: str) -> str:
        """Return the original surface-cased entity display string for a normalized entity key."""
        return self.ent_display.get(norm_ent, norm_ent)

    def _excitatory_stream(self, query_vecs_np: np.ndarray, lexical_queries: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute hybrid retrieval scores: 0.70 * (0.60 * passage_sim + 0.40 * max_sentence_sim) + 0.30 * BM25."""
        assert self.indexer.doc_embs_t is not None
        query_tensor = torch.from_numpy(query_vecs_np.astype(np.float32)).to(self.device)
        passage_dense_scores = torch.matmul(self.indexer.doc_embs_t, query_tensor.T)
        sentence_maxsim_scores = self.indexer.compute_dg_sentence_maxsim_batch(query_tensor)
        semantic_scores = 0.60 * passage_dense_scores + 0.40 * sentence_maxsim_scores
        bm25_scores = self.indexer.compute_bm25_batch(lexical_queries)
        w_d = float(getattr(self, "w_dense", 0.70))
        w_s = float(getattr(self, "w_sparse", 0.30))
        hybrid_scores = w_d * semantic_scores + w_s * bm25_scores
        return hybrid_scores, semantic_scores, bm25_scores

    def _anchor_specificity_alpha(self, subquery: str) -> float:
        """Return subquery blend weight based on the rarity (IDF) and length of content tokens."""
        content_tokens = [tok for tok in tokenize_bm25(subquery) if tok not in _CONTENT_IGNORE]
        if not content_tokens:
            return 0.25
        max_idf = max(
            (float(self.indexer.token_idf[self.indexer.vocab[tok]]) for tok in content_tokens if tok in self.indexer.vocab),
            default=2.0,
        )
        if len(content_tokens) >= 3 or max_idf >= 4.3:
            return 0.75
        return 0.35

    def _resolve_span_to_graph_entities(self, span_text: str, visited: Set[str]) -> Tuple[List[str], List[int]]:
        sn = normalize_answer(span_text)
        matched_ents: List[str] = []
        target_docs: List[int] = []

        if sn and sn not in visited:
            if sn in self.indexer.ent_to_title_docs:
                matched_ents.append(sn)
                target_docs.extend(self.indexer.ent_to_title_docs[sn])
            elif sn in self.indexer.ent_to_idx:
                matched_ents.append(sn)

        _, sub_ents = extract_passage_entities("", span_text)
        for e in sub_ents:
            if e not in visited and e not in matched_ents:
                matched_ents.append(e)
                for td in self.indexer.ent_to_title_docs.get(e, ()):
                    if td not in target_docs:
                        target_docs.append(td)

        if not target_docs and sn and len(sn) >= 3:
            for d_i, t_list in enumerate(self.indexer.doc_title_ents):
                if sn in t_list and d_i not in target_docs:
                    target_docs.append(d_i)
                    if sn not in matched_ents:
                        matched_ents.append(sn)

        return matched_ents, target_docs

    def _score_fallback_entity_bridges(
        self,
        top_docs: List[int],
        focus_q_str: str,
        focus_q_vec: np.ndarray,
        residual_q_vec: np.ndarray,
        full_q_str: str,
        visited: Set[str],
    ) -> List[Tuple[str, float, Optional[np.ndarray]]]:
        assert self.indexer.doc_embs_np is not None
        doc_embs_np = self.indexer.doc_embs_np
        full_norm = normalize_answer(full_q_str)
        _, fq_ents_l = extract_passage_entities("", focus_q_str)
        _, full_ents_l = extract_passage_entities("", full_q_str)
        exclude_ents = set(fq_ents_l) | set(full_ents_l)

        cand_map: Dict[str, Tuple[float, Optional[np.ndarray]]] = {}
        for rank_p, d_idx in enumerate(top_docs[:3]):
            p_weight = 1.0 / (1.0 + 0.45 * rank_p)
            ent_sent_sig: Dict[str, float] = {}
            if self.indexer.sent_embs_np is not None and d_idx < len(self.indexer.doc_sent_spans):
                s0, s1 = self.indexer.doc_sent_spans[d_idx]
                if s1 > s0:
                    s_vecs = self.indexer.sent_embs_np[s0:s1].astype(np.float32)
                    f_sims = s_vecs @ focus_q_vec
                    r_sims = s_vecs @ residual_q_vec
                    for off in range(s1 - s0):
                        sig = 0.55 * max(0.0, float(f_sims[off])) + 0.45 * max(0.0, float(r_sims[off]))
                        for e in self.indexer.sent_entities[s0 + off]:
                            if sig > ent_sent_sig.get(e, -1.0):
                                ent_sent_sig[e] = sig

            cands = set(self.indexer.doc_body_ents[d_idx]) | set(self.indexer.doc_title_ents[d_idx])
            for ent in cands:
                if ent in exclude_ents or ent in full_norm or ent in visited:
                    continue
                ei = self.indexer.ent_to_idx.get(ent)
                if ei is None:
                    continue
                idf_val = float(self.indexer.ent_idf[ei])
                if idf_val < 0.32:
                    continue
                dg_mult = (0.65 + 1.45 * ent_sent_sig[ent]) if ent in ent_sent_sig else 0.95
                title_targets = [td for td in self.indexer.ent_to_title_docs.get(ent, ()) if td != d_idx]
                if title_targets:
                    best_td = max(title_targets, key=lambda td: float(np.dot(doc_embs_np[td], residual_q_vec)))
                    res_align = max(0.0, float(np.dot(doc_embs_np[best_td], residual_q_vec)))
                    b_score = p_weight * idf_val * dg_mult * (1.35 + 1.55 * res_align)
                    t_vec: Optional[np.ndarray] = doc_embs_np[best_td]
                else:
                    b_score = p_weight * idf_val * dg_mult * 0.48
                    t_vec = None
                prev = cand_map.get(ent)
                if prev is None or b_score > prev[0]:
                    cand_map[ent] = (b_score, t_vec)

        ranked = sorted(cand_map.items(), key=lambda x: -x[1][0])
        return [(e, sc, tv) for e, (sc, tv) in ranked[:4]]

    def _gram_schmidt_residual(self, original_query_vec: np.ndarray, visited_basis: List[np.ndarray], new_doc_idx: int) -> np.ndarray:
        """
        Add the highest-scoring sentence vector of `new_doc_idx` to the orthonormal visited-anchor
        basis `visited_basis` and project `original_query_vec` orthogonally out of the visited subspace.
        """
        assert self.indexer.doc_embs_np is not None
        if self.indexer.sent_embs_np is not None and new_doc_idx < len(self.indexer.doc_sent_spans):
            sent_start, sent_end = self.indexer.doc_sent_spans[new_doc_idx]
            if sent_end > sent_start:
                sent_vecs = self.indexer.sent_embs_np[sent_start:sent_end].astype(np.float32)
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

        residual_vec = original_query_vec.copy()
        # Use stronger projection once multiple prior hops are locked
        projection_strength = 0.48 if len(visited_basis) == 1 else 0.72
        for basis_vec in visited_basis:
            overlap = float(np.dot(original_query_vec, basis_vec))
            if overlap > 0:
                residual_vec = residual_vec - projection_strength * overlap * basis_vec
        residual_norm = float(np.linalg.norm(residual_vec))
        return (residual_vec / max(1e-6, residual_norm)).astype(np.float32)

    def retrieve_batch(
        self,
        examples: List[QAExample],
        q_vecs_np: np.ndarray,
        embedder: Any,
        span_binder: NeuralSpanBinderBeam2,
        top_k_eval: int = 20,
        query_batch_size: int = 128,
        precomputed_plans: Optional[Dict[str, DAGPlanV32]] = None,
    ) -> List[RetrievalTraceV32]:
        assert self.indexer.doc_embs_t is not None and self.indexer.doc_embs_np is not None
        assert self.clusterer.doc_cluster_ids_t is not None

        traces: List[RetrievalTraceV32] = []
        n_docs = len(self.indexer.passages)
        k_out = min(top_k_eval, n_docs)
        k_base_pool = min(28, n_docs)
        max_possible_cycles = 5 if self.enable_v32_4hop_dag else 4

        for b0 in range(0, len(examples), query_batch_size):
            b1 = min(len(examples), b0 + query_batch_size)
            batch_exs = examples[b0:b1]
            batch_qs = [ex.question for ex in batch_exs]
            batch_q_vecs = q_vecs_np[b0:b1]
            bsz = len(batch_exs)

            t_batch0 = time.perf_counter()
            contexts = self.clusterer.encode_situation_batch(batch_qs, batch_q_vecs, self.device, enable_ach_switch=False)

            plans: List[DAGPlanV32] = [
                precomputed_plans[ex.qid]
                if (precomputed_plans is not None and ex.qid in precomputed_plans)
                else build_dag_plan_v32(ex.question, max_nodes=(5 if self.enable_v32_4hop_dag else 4))
                for ex in batch_exs
            ]

            # Active DAG sub-queries for Cycle 1 (ALL Layer-1 root nodes in parallel!)
            # Per query `i`: list of `(slot_id, query_str, query_vec, conf_weight, alpha_c1)`
            active_node_specs: List[List[Tuple[int, str, np.ndarray, float, float]]] = [[] for _ in range(bsz)]
            c1_encode_strs: List[str] = []
            c1_encode_meta: List[Tuple[int, int, str, float]] = []  # (orig_i, slot_id, q_str, alpha)

            for i, pl in enumerate(plans):
                if pl.is_decomposed:
                    roots = pl.non_final_root_nodes
                    if getattr(self, "strict_one_node_per_cycle", False):
                        roots = roots[:1]
                    for rn in roots:
                        c1_encode_meta.append((i, rn.slot_id, rn.template, self._anchor_specificity_alpha(rn.template)))
                        c1_encode_strs.append(rn.template)

            if c1_encode_strs:
                c1_embs = embedder.encode(c1_encode_strs, batch_size=256, max_length=96, normalize_embeddings=True)
                for (orig_i, s_id, q_s, a_c1), vec_s in zip(c1_encode_meta, c1_embs):
                    active_node_specs[orig_i].append((s_id, q_s, vec_s, 1.0, a_c1))

            slot_bindings: List[Dict[int, Tuple[str, Optional[str]]]] = [{} for _ in range(bsz)]
            slot_meta: List[Dict[int, Tuple[str, float, int]]] = [{} for _ in range(bsz)]
            executed_slots: List[Set[int]] = [set() for _ in range(bsz)]
            instantiated_subqs: List[List[str]] = [[] for _ in range(bsz)]
            verified_subqs: List[List[VerifiedSubQueryV32]] = [[] for _ in range(bsz)]
            neural_links_per_q: List[List[Tuple[int, int]]] = [[] for _ in range(bsz)]
            visited_set: List[Set[str]] = [set() for _ in range(bsz)]
            ordered_bridges: List[List[str]] = [[] for _ in range(bsz)]
            cued_bridges: List[List[str]] = [[] for _ in range(bsz)]
            trap_docs: List[List[int]] = [[] for _ in range(bsz)]
            locked_prev_anchors: List[List[int]] = [[] for _ in range(bsz)]
            gs_bases: List[List[np.ndarray]] = [[] for _ in range(bsz)]
            supp_weights = [self.suppression_weight] * bsz
            cont_dense_vecs = [batch_q_vecs[i].copy() for i in range(bsz)]

            for i, pl in enumerate(plans):
                if pl.is_decomposed:
                    for _, q_s, _, _, _ in active_node_specs[i]:
                        instantiated_subqs[i].append(q_s)
                else:
                    instantiated_subqs[i].append(batch_qs[i])

            active_mask = [True] * bsz
            cycles_done = [0] * bsz
            verified_direct_all = [False] * bsz
            verified_dual_all = [False] * bsz
            multi_root_anchors: List[List[int]] = [[] for _ in range(bsz)]

            c1_raw_all: Optional[np.ndarray] = None
            c1_net_all: Optional[np.ndarray] = None
            last_net_all: Optional[np.ndarray] = None

            cycle_potentials = np.full((max_possible_cycles, bsz, n_docs), -1e9, dtype=np.float32)
            best_net_bn = np.full((bsz, n_docs), -1e9, dtype=np.float32)
            best_raw_bn = np.zeros((bsz, n_docs), dtype=np.float32)
            best_pen_bn = np.zeros((bsz, n_docs), dtype=np.float32)
            best_cycle_src = np.ones((bsz, n_docs), dtype=np.int32)
            best_single_z = np.full((bsz, n_docs), -1e9, dtype=np.float32)

            for cycle in range(1, max_possible_cycles + 1):
                active_local = [i for i, act in enumerate(active_mask) if act]
                if not active_local:
                    break

                # Per-active-query per-node isolated raw scores so multi-branch DAG nodes extract spans from their OWN top-3 docs!
                per_node_raw_by_loc: Dict[int, List[Tuple[int, str, np.ndarray, np.ndarray]]] = defaultdict(list)

                with torch.no_grad():
                    m_act = len(active_local)
                    q0_sub_np = np.stack([batch_q_vecs[i] for i in active_local], axis=0)
                    q0_t = torch.from_numpy(q0_sub_np).to(self.device)
                    cont_sub_np = np.stack([cont_dense_vecs[i] for i in active_local], axis=0)
                    cont_lex = [
                        f"{batch_qs[i]} {' '.join(cued_bridges[i])}".strip() if cued_bridges[i] else batch_qs[i]
                        for i in active_local
                    ]
                    raw_cont, sem_cont, bm25_cont = self._excitatory_stream(cont_sub_np, cont_lex)

                    raw_nd = raw_cont.clone()
                    bm25_active = bm25_cont.clone()
                    best_dense = torch.max(sem_cont, torch.matmul(self.indexer.doc_embs_t, q0_t.T))

                    # Evaluate all active DAG sub-goal specs for this cycle in one batched GPU/CPU matmul!
                    flat_specs_vecs: List[np.ndarray] = []
                    flat_specs_strs: List[str] = []
                    flat_specs_meta: List[Tuple[int, int, str, np.ndarray, float, float]] = []
                    locs_with_subqs: Set[int] = set()
                    for loc_i, orig_i in enumerate(active_local):
                        for s_id, q_s, q_v, conf_w, alpha_w in active_node_specs[orig_i]:
                            flat_specs_vecs.append(q_v)
                            flat_specs_strs.append(q_s)
                            flat_specs_meta.append((loc_i, s_id, q_s, q_v, conf_w, alpha_w))
                            locs_with_subqs.add(loc_i)

                    if flat_specs_vecs:
                        sp_vecs_np = np.stack(flat_specs_vecs, axis=0)
                        raw_sp, sem_sp, bm25_sp = self._excitatory_stream(sp_vecs_np, flat_specs_strs)
                        raw_sp_cpu = raw_sp.T.cpu().numpy()

                        if self.pure_subquery_only:
                            for loc_i in locs_with_subqs:
                                raw_nd[:, loc_i] = -1e9
                                bm25_active[:, loc_i] = 0.0
                                best_dense[:, loc_i] = -1e9

                        for k_sp, (loc_i, s_id, q_s, q_v, conf_w, alpha_w) in enumerate(flat_specs_meta):
                            if self.pure_subquery_only:
                                raw_nd[:, loc_i] = torch.maximum(raw_nd[:, loc_i], raw_sp[:, k_sp])
                                bm25_active[:, loc_i] = torch.maximum(bm25_active[:, loc_i], bm25_sp[:, k_sp])
                                best_dense[:, loc_i] = torch.maximum(best_dense[:, loc_i], sem_sp[:, k_sp])
                            else:
                                g_gain = alpha_w if cycle == 1 else (0.88 * conf_w)
                                enh = raw_cont[:, loc_i] + g_gain * torch.clamp(raw_sp[:, k_sp] - raw_cont[:, loc_i], min=0.0)
                                raw_nd[:, loc_i] = torch.maximum(raw_nd[:, loc_i], enh)
                                best_dense[:, loc_i] = torch.maximum(best_dense[:, loc_i], sem_sp[:, k_sp])
                            if s_id > 0:
                                per_node_raw_by_loc[loc_i].append((s_id, q_s, q_v, raw_sp_cpu[k_sp]))

                    # Optional title-match boost for bridge entities discovered in previous cycles
                    cued_doc_lists: List[List[int]] = [[] for _ in range(m_act)]
                    if self.enable_boost:
                        for loc_i, orig_i in enumerate(active_local):
                            for rank_e, bridge_ent in enumerate(cued_bridges[orig_i][:6]):
                                title_bonus = 0.16 / (1.0 + 0.28 * rank_e)
                                for doc_idx in self.indexer.ent_to_title_docs.get(bridge_ent, ()):
                                    raw_nd[doc_idx, loc_i] += title_bonus
                                    cued_doc_lists[loc_i].append(doc_idx)

                    if self.enable_penalty:
                        # Optional topic-cluster mismatch and lexical-only distractor penalty
                        probs_np = np.stack([contexts[i].macro_cluster_probs for i in active_local], axis=0).astype(np.float32)
                        probs_kb = torch.from_numpy(probs_np.T).to(self.device)
                        doc_cluster_prob = probs_kb[self.clusterer.doc_cluster_ids_t]
                        rel_cluster_prob = doc_cluster_prob / probs_kb.max(dim=0, keepdim=True).values.clamp(min=1e-6)

                        macro_deficit = torch.clamp(0.25 - rel_cluster_prob, min=0.0) / 0.25
                        lexical_excess = torch.clamp(bm25_active - best_dense, min=0.0)

                        suppression_tensor = torch.tensor(
                            [supp_weights[i] for i in active_local], dtype=torch.float32, device=self.device
                        ).unsqueeze(0)
                        penalty_nd = suppression_tensor * (
                            self.w_lex * lexical_excess * (1.0 - 0.75 * rel_cluster_prob)
                            + self.w_macro * macro_deficit * bm25_active
                        )

                        for loc_i, orig_i in enumerate(active_local):
                            if self.enable_trap_penalty and trap_docs[orig_i]:
                                trap_vecs = self.indexer.doc_embs_t[trap_docs[orig_i]]
                                trap_sim = torch.matmul(self.indexer.doc_embs_t, trap_vecs.T).max(dim=1).values
                                penalty_nd[:, loc_i] += 0.25 * supp_weights[orig_i] * torch.clamp(trap_sim - 0.78, min=0.0) / 0.22
                            if cued_doc_lists[loc_i]:
                                penalty_nd[cued_doc_lists[loc_i], loc_i] *= 0.20
                    else:
                        penalty_nd = torch.zeros_like(raw_nd)

                    flat_net_nd = raw_nd - penalty_nd

                    # 6-step Frontier-Seeded Personalized PageRank over the bipartite Entity <-> Passage graph
                    if self.indexer.W_ep_t is not None and self.indexer.W_pe_t is not None:
                        conductance_mask = torch.exp(-4.0 * penalty_nd)
                        top_seed_vals, _ = torch.topk(flat_net_nd, k=min(32, n_docs), dim=0)
                        seed_weights = (torch.clamp(flat_net_nd - top_seed_vals[-1:, :], min=0.0) ** 1.35) * conductance_mask

                        # Dampen already-locked anchors on Cycles >= 2 so PPR expands outward to new hops
                        if self.enable_v32_4hop_dag and cycle >= 2:
                            for loc_i, orig_i in enumerate(active_local):
                                if locked_prev_anchors[orig_i]:
                                    seed_weights[locked_prev_anchors[orig_i], loc_i] *= 0.30

                        seed_norm = seed_weights / seed_weights.sum(dim=0, keepdim=True).clamp(min=1e-8)
                        pagerank_scores = seed_norm.clone()
                        damping_alpha = 0.65
                        last_dangling = torch.zeros((1, m_act), dtype=torch.float32, device=self.device)
                        for _ in range(6):
                            entity_scores = torch.sparse.mm(self.indexer.W_ep_t, (pagerank_scores * conductance_mask).contiguous())
                            passage_flow = conductance_mask * torch.sparse.mm(self.indexer.W_pe_t, entity_scores.contiguous())
                            last_dangling = torch.clamp(1.0 - passage_flow.sum(dim=0, keepdim=True), min=0.0)
                            pagerank_scores = ((1.0 - damping_alpha) + damping_alpha * last_dangling) * seed_norm + damping_alpha * passage_flow

                        zero_hop = ((1.0 - damping_alpha) + damping_alpha * last_dangling) * seed_norm
                        graph_flow = torch.clamp(pagerank_scores - zero_hop, min=0.0)
                        graph_flow_norm = graph_flow / graph_flow.max(dim=0, keepdim=True).values.clamp(min=1e-8)
                        graph_net_nd = (0.82 * flat_net_nd + 0.18 * graph_flow_norm) if getattr(self, "enable_ppr", True) else flat_net_nd.clone()

                        if cycle == 1:
                            top5_f = torch.topk(flat_net_nd, k=min(5, n_docs), dim=0).indices.cpu().numpy()
                            net_nd = graph_net_nd.clone()
                            for loc_i, orig_i in enumerate(active_local):
                                if plans[orig_i].is_direct_comp and not plans[orig_i].is_decomposed:
                                    qn = normalize_answer(batch_qs[orig_i])
                                    m_titles = {
                                        normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[int(di)].title))
                                        for di in top5_f[:, loc_i]
                                    }
                                    m_titles = {tb for tb in m_titles if len(tb) >= 3 and tb in qn}
                                    if len(m_titles) >= 2:
                                        verified_direct_all[orig_i] = True
                                        net_nd[:, loc_i] = 0.96 * flat_net_nd[:, loc_i] + 0.04 * graph_flow_norm[:, loc_i]
                                    else:
                                        plans[orig_i].is_direct_comp = False
                        else:
                            net_nd = graph_net_nd
                    else:
                        net_nd = flat_net_nd

                    raw_sub = raw_nd.T.cpu().numpy()
                    pen_sub = penalty_nd.T.cpu().numpy()
                    net_sub = net_nd.T.cpu().numpy()

                if cycle == 1:
                    c1_raw_all = raw_sub.copy()
                    c1_net_all = net_sub.copy()
                    last_net_all = net_sub.copy()
                else:
                    assert last_net_all is not None
                    for loc_i, orig_i in enumerate(active_local):
                        last_net_all[orig_i] = net_sub[loc_i]

                k_hi = min(65, n_docs)
                k_lo = min(12, max(0, k_hi - 10))
                k_rrf = min(40, n_docs)
                for loc_i, orig_i in enumerate(active_local):
                    cycles_done[orig_i] = cycle
                    ns = net_sub[loc_i]
                    top_sorted = np.sort(np.partition(ns, -k_hi)[-k_hi:])[::-1]
                    bg_slice = top_sorted[k_lo:] if len(top_sorted) > k_lo else top_sorted
                    z_cal = (ns - float(np.mean(bg_slice))) / max(0.020, float(np.std(bg_slice)))

                    top_rk = np.argpartition(ns, -k_rrf)[-k_rrf:]
                    top_rk = top_rk[np.argsort(-ns[top_rk])]
                    pot_c = z_cal.copy()
                    for rk_pos, didx in enumerate(top_rk, start=1):
                        pot_c[didx] += 1.50 / (9.0 + rk_pos)
                    cycle_potentials[cycle - 1, orig_i] = pot_c

                    if cycle == 1:
                        best_single_z[orig_i] = z_cal
                        best_net_bn[orig_i] = ns
                        best_raw_bn[orig_i] = raw_sub[loc_i]
                        best_pen_bn[orig_i] = pen_sub[loc_i]
                    else:
                        newly_dom = z_cal > (best_single_z[orig_i] + 0.10)
                        best_single_z[orig_i] = np.where(newly_dom, z_cal, best_single_z[orig_i])
                        best_net_bn[orig_i] = np.where(newly_dom, ns, best_net_bn[orig_i])
                        best_raw_bn[orig_i] = np.where(newly_dom, raw_sub[loc_i], best_raw_bn[orig_i])
                        best_pen_bn[orig_i] = np.where(newly_dom, pen_sub[loc_i], best_pen_bn[orig_i])
                        best_cycle_src[orig_i] = np.where(newly_dom, cycle, best_cycle_src[orig_i])

                if cycle == max_possible_cycles:
                    break

                # Determine which queries continue to Cycle + 1 purely from DAG complexity!
                top30_by_loc: List[np.ndarray] = [np.argsort(-net_sub[loc_i])[:30] for loc_i in range(len(active_local))]
                continuing_locs: List[int] = []
                for loc_i, orig_i in enumerate(active_local):
                    pl = plans[orig_i]
                    if cycle == 1 and verified_direct_all[orig_i]:
                        active_mask[orig_i] = False
                        continue

                    target_cycles = min(max_possible_cycles, len(pl.nodes)) if (getattr(self, "strict_one_node_per_cycle", False) and pl.is_decomposed) else pl.recommended_cycles(max_possible_cycles, enable_4hop=self.enable_v32_4hop_dag)
                    if cycle >= target_cycles or len(top30_by_loc[loc_i]) < 3:
                        active_mask[orig_i] = False
                        continue
                    continuing_locs.append(loc_i)

                if not continuing_locs:
                    break

                # Run batched Beam-2 SQuAD-2.0 neural span extraction per active DAG node using its OWN isolated Top-3 docs!
                nb_subqs: List[str] = []
                nb_passages: List[List[Tuple[int, str]]] = []
                nb_visited: List[Set[str]] = []
                nb_margins: List[float] = []
                nb_meta: List[Tuple[int, int]] = []  # (orig_i, slot_id)

                for loc_i in continuing_locs:
                    orig_i = active_local[loc_i]
                    pl = plans[orig_i]
                    if not pl.is_decomposed:
                        continue
                    t30 = top30_by_loc[loc_i]
                    pen_row = pen_sub[loc_i]

                    if pl.is_dual_branch_comp and cycle == 1:
                        qn = normalize_answer(batch_qs[orig_i])
                        b_ancs: List[int] = []
                        seen_bt: Set[str] = set()
                        for cd in t30[:6]:
                            tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[int(cd)].title))
                            if len(tb) >= 2 and tb in qn and tb not in seen_bt:
                                seen_bt.add(tb)
                                b_ancs.append(int(cd))
                                if len(b_ancs) == 2:
                                    break
                        docs_a = [b_ancs[0]] if len(b_ancs) >= 1 else t30[:2].tolist()
                        docs_b = [b_ancs[1]] if len(b_ancs) >= 2 else t30[1:3].tolist()
                        for s_id, q_dual, d_list in ((1, pl.dual_c1_queries[0], docs_a), (2, pl.dual_c1_queries[1], docs_b)):
                            nb_subqs.append(q_dual)
                            nb_passages.append([(int(d), f"{self.indexer.passages[int(d)].title}: {self.indexer.passages[int(d)].text}") for d in d_list])
                            nb_visited.append(visited_set[orig_i])
                            nb_margins.append(0.85)
                            nb_meta.append((orig_i, s_id))
                    else:
                        node_entries = per_node_raw_by_loc.get(loc_i, [])
                        # Deduplicate by slot_id (if Beam-1 and Beam-2 both ran for same slot_id, union their top docs!)
                        by_sid: Dict[int, Tuple[str, np.ndarray]] = {}
                        for s_id, q_s, _, r_row in node_entries:
                            if s_id in executed_slots[orig_i]:
                                continue
                            if s_id not in by_sid:
                                by_sid[s_id] = (q_s, r_row.copy())
                            else:
                                by_sid[s_id] = (by_sid[s_id][0], np.maximum(by_sid[s_id][1], r_row))

                        for s_id, (q_s, r_row) in by_sid.items():
                            node_net = r_row - pen_row
                            k_top_n = 3 if (self.enable_v32_4hop_dag and len(pl.nodes) >= 3) else 2
                            top_n_docs = np.argsort(-node_net)[:k_top_n].tolist()
                            if cycle == 1 and len(by_sid) >= 2 and top_n_docs:
                                if top_n_docs[0] not in multi_root_anchors[orig_i]:
                                    multi_root_anchors[orig_i].append(int(top_n_docs[0]))
                            min_m = 0.65 if (self.enable_v32_4hop_dag and cycle >= 2 and len(pl.nodes) >= 3) else 0.85
                            nb_subqs.append(q_s)
                            nb_passages.append([(int(d), f"{self.indexer.passages[int(d)].title}: {self.indexer.passages[int(d)].text}") for d in top_n_docs])
                            nb_visited.append(visited_set[orig_i])
                            nb_margins.append(min_m)
                            nb_meta.append((orig_i, s_id))

                beams_by_orig_slot: Dict[Tuple[int, int], List[Tuple[str, float, int]]] = {}
                if nb_subqs:
                    extracted_beams = span_binder.extract_beam2_spans_batch(nb_subqs, nb_passages, nb_visited, nb_margins)
                    for (orig_i, s_id), b_res in zip(nb_meta, extracted_beams):
                        executed_slots[orig_i].add(s_id)
                        if b_res:
                            beams_by_orig_slot[(orig_i, s_id)] = b_res

                # Synthesize Cycle + 1 DAG sub-goals & Gram-Schmidt continuous residual streams
                next_specs_to_encode: List[Tuple[int, int, str, float, float, str, int, bool]] = []
                # tuple: (orig_i, next_slot_id, next_q_str, conf_w, alpha_w, bound_ans_str, src_doc_idx, is_primary)

                for loc_i in continuing_locs:
                    orig_i = active_local[loc_i]
                    pl = plans[orig_i]
                    net_q = net_sub[loc_i]
                    raw_q = raw_sub[loc_i]
                    top30 = top30_by_loc[loc_i]

                    active_node_specs[orig_i] = []

                    # Record locked frontier anchor of this cycle for PPR seed dampening and Gram-Schmidt projection
                    new_front_doc = next((int(d) for d in top30[:5] if int(d) not in locked_prev_anchors[orig_i]), int(top30[0]))
                    locked_prev_anchors[orig_i].append(new_front_doc)

                    # Dual-branch check on Cycle 1
                    qn = normalize_answer(batch_qs[orig_i])
                    b_ancs = []
                    if cycle == 1 and pl.is_dual_branch_comp:
                        seen_bt = set()
                        for cd in top30[:5]:
                            tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.indexer.passages[int(cd)].title))
                            if len(tb) >= 2 and tb in qn and tb not in seen_bt:
                                seen_bt.add(tb)
                                b_ancs.append(int(cd))
                                if len(b_ancs) == 2:
                                    break
                    is_dual_now = len(b_ancs) == 2
                    if cycle == 1 and (is_dual_now or len(multi_root_anchors[orig_i]) >= 2):
                        verified_dual_all[orig_i] = True

                    # Multi-Hop Gram-Schmidt Residualization (Phase 2 Upgrade!)
                    if self.enable_v32_4hop_dag and not is_dual_now:
                        q_perp = self._gram_schmidt_residual(batch_q_vecs[orig_i], gs_bases[orig_i], new_front_doc)
                    else:
                        if is_dual_now:
                            anc_vec = 0.5 * (self.indexer.doc_embs_np[b_ancs[0]] + self.indexer.doc_embs_np[b_ancs[1]])
                            anc_vec = anc_vec / max(1e-6, float(np.linalg.norm(anc_vec)))
                        else:
                            anc_vec = self.indexer.doc_embs_np[top30[0]]
                        q_curr = cont_dense_vecs[orig_i]
                        proj = float(np.dot(q_curr, anc_vec))
                        q_perp = (q_curr - 0.45 * proj * anc_vec) if proj > 0 else q_curr.copy()
                        q_perp = (q_perp / max(1e-6, float(np.linalg.norm(q_perp)))).astype(np.float32)

                    chosen_ents: List[str] = []
                    t_vecs: List[np.ndarray] = []

                    # Harvest all newly extracted neural spans across active slots of `orig_i`
                    newly_bound_any = False
                    last_bound_ans = ""
                    last_bound_conf = 0.0
                    last_bound_src = new_front_doc

                    for n_obj in pl.nodes[:-1]:
                        b_list = beams_by_orig_slot.get((orig_i, n_obj.slot_id))
                        if not b_list:
                            continue
                        newly_bound_any = True
                        prim_txt, prim_conf, prim_src = b_list[0]
                        sec_txt = b_list[1][0] if (self.enable_v32_4hop_dag and len(b_list) > 1) else None
                        slot_bindings[orig_i][n_obj.slot_id] = (prim_txt, sec_txt)
                        slot_meta[orig_i][n_obj.slot_id] = (prim_txt, prim_conf, prim_src)
                        if prim_src not in locked_prev_anchors[orig_i]:
                            locked_prev_anchors[orig_i].append(prim_src)
                            if self.enable_v32_4hop_dag and not is_dual_now and prim_src != new_front_doc:
                                q_perp = self._gram_schmidt_residual(batch_q_vecs[orig_i], gs_bases[orig_i], prim_src)
                        last_bound_ans, last_bound_conf, last_bound_src = prim_txt, prim_conf, prim_src

                        for sp_t, _, sp_src in b_list:
                            m_ents, m_tdocs = self._resolve_span_to_graph_entities(sp_t, visited_set[orig_i])
                            for me in m_ents:
                                if me not in chosen_ents:
                                    chosen_ents.append(me)
                            if m_tdocs:
                                best_ntd = max(m_tdocs, key=lambda td: float(np.dot(self.indexer.doc_embs_np[td], q_perp)))
                                t_vecs.append(self.indexer.doc_embs_np[best_ntd])
                                for td in m_tdocs[:3]:
                                    neural_links_per_q[orig_i].append((sp_src, td))

                    # Fallback / supplementary entity bridges (also provides backup slot binding if SQuAD2 abstained on an intermediate hop!)
                    if is_dual_now:
                        ca = self._score_fallback_entity_bridges([b_ancs[0]], batch_qs[orig_i], batch_q_vecs[orig_i], q_perp, batch_qs[orig_i], visited_set[orig_i])
                        cb = self._score_fallback_entity_bridges([b_ancs[1]], batch_qs[orig_i], batch_q_vecs[orig_i], q_perp, batch_qs[orig_i], visited_set[orig_i])
                        for pair_s in range(2):
                            if pair_s < len(ca) and ca[pair_s][0] not in chosen_ents:
                                chosen_ents.append(ca[pair_s][0])
                                if ca[pair_s][2] is not None and len(t_vecs) < 2:
                                    t_vecs.append(ca[pair_s][2])
                            if pair_s < len(cb) and cb[pair_s][0] not in chosen_ents:
                                chosen_ents.append(cb[pair_s][0])
                                if cb[pair_s][2] is not None and len(t_vecs) < 2:
                                    t_vecs.append(cb[pair_s][2])

                        if pl.is_dual_branch_comp:
                            for s_dual in (1, 2):
                                b_d = beams_by_orig_slot.get((orig_i, s_dual))
                                if b_d:
                                    sp_t, sp_c, sp_src = b_d[0]
                                    q2_d = f"{sp_t}: {pl.dual_attr_hint}?"
                                    next_specs_to_encode.append((orig_i, 3, q2_d, sp_c, 0.72, sp_t, sp_src, True))
                    else:
                        fb_ranked = self._score_fallback_entity_bridges(
                            top30[:3].tolist(), batch_qs[orig_i], cont_dense_vecs[orig_i], q_perp, batch_qs[orig_i], visited_set[orig_i]
                        )
                        for e_fb, _, tv_fb in fb_ranked:
                            if len(chosen_ents) >= 4:
                                break
                            if e_fb not in chosen_ents:
                                chosen_ents.append(e_fb)
                                if not t_vecs and tv_fb is not None:
                                    t_vecs.append(tv_fb)

                        # On deep >=3-node DAGs, if a prerequisite slot abstained in SQuAD2, bind top high-IDF entity fallback so Layer+1 still fires!
                        if self.enable_v32_4hop_dag and pl.is_decomposed and len(pl.nodes) >= 3 and fb_ranked:
                            for n_obj in pl.nodes[:-1]:
                                if n_obj.slot_id in executed_slots[orig_i] and n_obj.slot_id not in slot_bindings[orig_i]:
                                    fb_disp = self._disp(fb_ranked[0][0])
                                    slot_bindings[orig_i][n_obj.slot_id] = (fb_disp, None)
                                    slot_meta[orig_i][n_obj.slot_id] = (fb_disp, 0.62, new_front_doc)
                                    last_bound_ans, last_bound_conf, last_bound_src = fb_disp, 0.62, new_front_doc
                                    newly_bound_any = True

                        # Instantiate next DAG node(s) whose `depends_on` slots are ALL bound!
                        strict_one = getattr(self, "strict_one_node_per_cycle", False)
                        if pl.is_decomposed and (newly_bound_any or strict_one):
                            final_sid = pl.nodes[-1].slot_id
                            scheduled_here = 0
                            for n_cand in pl.nodes:
                                if n_cand.slot_id in executed_slots[orig_i]:
                                    continue
                                if (not strict_one) and (not n_cand.depends_on):
                                    continue
                                if not n_cand.depends_on:
                                    q_p = n_cand.template
                                    q_s = None
                                    eff_sid = n_cand.slot_id if n_cand.slot_id != final_sid else -final_sid
                                    if n_cand.slot_id == final_sid:
                                        executed_slots[orig_i].add(n_cand.slot_id)
                                    next_specs_to_encode.append(
                                        (orig_i, eff_sid, q_p, 1.0, self._anchor_specificity_alpha(q_p), "", -1, True)
                                    )
                                    newly_bound_any = True
                                    scheduled_here += 1
                                    if strict_one and scheduled_here >= 1:
                                        break
                                elif all(d_id in slot_bindings[orig_i] for d_id in n_cand.depends_on):
                                    q_p = instantiate_dag_template(n_cand.template, slot_bindings[orig_i], use_secondary=False)
                                    q_s = instantiate_dag_template(n_cand.template, slot_bindings[orig_i], use_secondary=True)
                                    if q_p:
                                        # Mark final root as executed once scheduled; intermediate nodes marked executed when span-extracted
                                        if n_cand.slot_id == final_sid:
                                            executed_slots[orig_i].add(n_cand.slot_id)
                                        eff_sid = n_cand.slot_id if n_cand.slot_id != final_sid else -final_sid
                                        dep_infos = [slot_meta[orig_i][d_id] for d_id in n_cand.depends_on if d_id in slot_meta[orig_i]]
                                        c_dep = min((x[1] for x in dep_infos), default=last_bound_conf)
                                        ans_dep = " | ".join(x[0] for x in dep_infos) if dep_infos else last_bound_ans
                                        src_dep = dep_infos[-1][2] if dep_infos else last_bound_src
                                        next_specs_to_encode.append(
                                            (orig_i, eff_sid, q_p, c_dep, 0.75, ans_dep, src_dep, True)
                                        )
                                        if self.enable_v32_4hop_dag and q_s and q_s != q_p:
                                            next_specs_to_encode.append(
                                                (orig_i, eff_sid, q_s, 0.85 * c_dep, 0.70, ans_dep, src_dep, False)
                                            )
                                        newly_bound_any = True
                                        scheduled_here += 1
                                        if strict_one and scheduled_here >= 1:
                                            break

                    if not chosen_ents and not newly_bound_any:
                        active_mask[orig_i] = False
                        continue

                    visited_set[orig_i].update(chosen_ents)
                    for ce in chosen_ents:
                        if ce not in ordered_bridges[orig_i]:
                            ordered_bridges[orig_i].append(ce)
                    cued_bridges[orig_i] = chosen_ents

                    # Cycle-decaying original-query gravity on deep multi-hop chains!
                    is_deep_q = self.enable_v32_4hop_dag and pl.is_deep
                    if is_deep_q:
                        w0 = 0.50 if cycle == 1 else (0.32 if cycle == 2 else 0.18)
                    else:
                        w0 = 0.52 if t_vecs else 0.60

                    if t_vecs:
                        mt = np.mean(np.stack(t_vecs, axis=0), axis=0)
                        mt = mt / max(1e-6, float(np.linalg.norm(mt)))
                        rem = 1.0 - w0
                        q_st = w0 * batch_q_vecs[orig_i] + (0.62 * rem) * q_perp + (0.38 * rem) * mt
                    else:
                        q_st = w0 * batch_q_vecs[orig_i] + (1.0 - w0) * q_perp
                    cont_dense_vecs[orig_i] = (q_st / max(1e-6, float(np.linalg.norm(q_st)))).astype(np.float32)

                    if self.enable_penalty and self.enable_trap_penalty:
                        for d_idx in top30[6:25]:
                            p_ents = set(self.indexer.doc_body_ents[d_idx]) | set(self.indexer.doc_title_ents[d_idx])
                            if (
                                (not (p_ents & set(chosen_ents)))
                                and raw_q[d_idx] > net_q[top30[4]]
                                and float(np.dot(self.indexer.doc_embs_np[d_idx], batch_q_vecs[orig_i])) < 0.42
                            ):
                                if int(d_idx) not in trap_docs[orig_i]:
                                    trap_docs[orig_i].append(int(d_idx))
                                if len(trap_docs[orig_i]) >= 3:
                                    break
                        supp_weights[orig_i] = min(0.80, supp_weights[orig_i] + (0.08 if trap_docs[orig_i] else 0.03))

                if next_specs_to_encode:
                    enc_strs = [x[2] for x in next_specs_to_encode]
                    enc_vecs = embedder.encode(enc_strs, batch_size=256, max_length=96, normalize_embeddings=True)
                    for (orig_i, eff_sid, q_s, c_w, a_w, ans_s, src_d, is_prim), vec_q in zip(next_specs_to_encode, enc_vecs):
                        active_node_specs[orig_i].append((max(0, eff_sid), q_s, vec_q, c_w, a_w))
                        if is_prim:
                            if q_s not in instantiated_subqs[orig_i]:
                                instantiated_subqs[orig_i].append(q_s)
                            verified_subqs[orig_i].append(
                                VerifiedSubQueryV32(
                                    text=q_s,
                                    slot_answer=ans_s,
                                    confidence=c_w,
                                    source_doc_idx=src_d,
                                    cycle_idx=cycle + 1,
                                    slot_id=abs(eff_sid),
                                    is_deep_chain=(len(plans[orig_i].nodes) >= 3),
                                )
                            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            per_q_ms = ((time.perf_counter() - t_batch0) * 1000.0) / max(1, bsz)

            assert c1_raw_all is not None and c1_net_all is not None and last_net_all is not None

            for i, ex in enumerate(batch_exs):
                c1_top_idx = np.argsort(-c1_net_all[i])[:k_out]
                c1_doc_ids = [self.indexer.passages[int(idx)].doc_id for idx in c1_top_idx]

                n_c = cycles_done[i]
                is_deep_plan = self.enable_v32_4hop_dag and plans[i].is_deep
                if is_deep_plan:
                    pw = np.array([1.00, 0.96, 0.93, 0.90, 0.88], dtype=np.float32)[:n_c]
                else:
                    pw = np.array([1.00, 0.92, 0.85, 0.80, 0.76], dtype=np.float32)[:n_c]

                weighted_pots = cycle_potentials[:n_c, i, :] * pw[:, None]
                peak_cyc_zero = np.argmax(weighted_pots, axis=0)
                max_pot = np.max(weighted_pots, axis=0)
                pos_pot = np.maximum(0.0, weighted_pots - 0.50)
                sec_pot = np.sum(pos_pot, axis=0) - np.take_along_axis(pos_pot, peak_cyc_zero[None, :], axis=0)[0]
                phi_scores = max_pot + 0.24 * sec_pot

                # Preserve Top-28 pool + additively append up to 6 verified late-cycle sub-goal winners on deep chains!
                top28 = np.argpartition(phi_scores, -k_base_pool)[-k_base_pool:].tolist()
                cand_sorted = sorted(top28, key=lambda idx: -float(phi_scores[idx]))
                max_extras = 6 if is_deep_plan else 2
                if verified_subqs[i]:
                    cand_set = set(cand_sorted)
                    extras: List[int] = []
                    for vsq in verified_subqs[i]:
                        c_step = min(vsq.cycle_idx - 1, n_c - 1)
                        if c_step >= 1:
                            top2_c = np.argsort(-cycle_potentials[c_step, i])[:2].tolist()
                            for td in top2_c:
                                if td not in cand_set and float(cycle_potentials[c_step, i, td]) >= 2.95:
                                    cand_set.add(td)
                                    extras.append(td)
                                    if len(extras) >= max_extras:
                                        break
                        if len(extras) >= max_extras:
                            break
                    cand_sorted = sorted(cand_sorted + extras, key=lambda idx: -float(phi_scores[idx]))

                n_links_set = set(neural_links_per_q[i]) if neural_links_per_q[i] else None
                final_top_indices = self._select_diverse_top_passages(
                    cand_indices=cand_sorted,
                    synaptic_scores=phi_scores,
                    c1_scores=cycle_potentials[0, i],
                    peak_cycle=peak_cyc_zero + 1,
                    question=ex.question,
                    is_direct_comp=verified_direct_all[i],
                    is_dual_branch=verified_dual_all[i],
                    multi_root_docs=multi_root_anchors[i],
                    neural_links=n_links_set,
                    is_deep_plan=is_deep_plan,
                    k_out=k_out,
                )

                final_passages = [
                    ScoredPassage(
                        passage=self.indexer.passages[idx],
                        doc_idx=idx,
                        raw_score=float(best_raw_bn[i, idx]),
                        intrusion_penalty=float(best_pen_bn[i, idx]),
                        net_score=float(best_net_bn[i, idx]),
                        calibrated_z=float(phi_scores[idx]),
                        hop_source=f"cycle_{int(best_cycle_src[i, idx])}",
                    )
                    for idx in final_top_indices
                ]
                final_doc_ids = [sp.passage.doc_id for sp in final_passages]

                ev_conf, abstain_pred = self._compute_answerability_confidence(
                    ex.question, batch_q_vecs[i], final_passages, c1_raw_all[i], n_links_set
                )
                pre_g, pre_d, post_g, post_d, pruned5, pre_t5_golds = self._compute_gate_diagnostics(
                    c1_raw_all[i], last_net_all[i], set(final_doc_ids[:5]), ex.gold_doc_ids
                )

                traces.append(
                    RetrievalTraceV32(
                        final_passages=final_passages,
                        cycle_1_doc_ids=c1_doc_ids,
                        final_doc_ids=final_doc_ids,
                        pool_indices=cand_sorted,
                        pool_synaptic_scores=[float(phi_scores[idx]) for idx in cand_sorted],
                        pool_cycle_pots=cycle_potentials[:n_c, i, :][:, cand_sorted].copy(),
                        instantiated_subqueries=instantiated_subqs[i],
                        verified_subqueries=verified_subqs[i],
                        ordered_bridges=ordered_bridges[i],
                        neural_link_pairs=neural_links_per_q[i],
                        is_decomposed=plans[i].is_decomposed,
                        num_dag_nodes=len(plans[i].nodes),
                        num_dag_layers=plans[i].num_layers,
                        verified_direct_comp=verified_direct_all[i],
                        verified_dual_branch=verified_dual_all[i],
                        cycles_executed=n_c,
                        latency_ms=per_q_ms,
                        pre_gate_top_distractor_score=pre_d,
                        pre_gate_min_gold_score=pre_g,
                        post_gate_top_distractor_score=post_d,
                        post_gate_min_gold_score=post_g,
                        pruned_gold_ids_at_5=pruned5,
                        pre_top5_gold_ids=pre_t5_golds,
                        abstain_predicted=abstain_pred,
                        evidence_confidence=ev_conf,
                    )
                )
        return traces

    def _compute_answerability_confidence(
        self,
        question_text: str,
        original_query_vec: np.ndarray,
        final_passages: List[ScoredPassage],
        cycle1_raw_scores: np.ndarray,
        neural_links: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[float, bool]:
        """Estimate answerability confidence from rare-term coverage, residual sentence alignment, and bridge links."""
        if not final_passages:
            return 0.0, True
        assert self.indexer.doc_embs_np is not None
        k_hi = min(65, len(cycle1_raw_scores))
        k_lo = min(15, max(0, k_hi - 10))
        top_raw = np.sort(np.partition(cycle1_raw_scores, -k_hi)[-k_hi:])[::-1]
        background_mean = float(np.mean(top_raw[k_lo:] if len(top_raw) > k_lo else top_raw))

        top1_passage = final_passages[0]
        top1_doc_idx = top1_passage.doc_idx
        query_tokens = tokenize_bm25(question_text)
        rare_tokens = [
            tok for tok in query_tokens
            if tok in self.indexer.vocab and float(self.indexer.token_idf[self.indexer.vocab[tok]]) >= 3.5
        ] or [tok for tok in query_tokens if tok in self.indexer.vocab]
        if rare_tokens:
            top5_tokens: Set[str] = set()
            for scored_passage in final_passages[:5]:
                top5_tokens.update(tokenize_bm25(f"{scored_passage.passage.title} {scored_passage.passage.text}"))
            rare_token_coverage = sum(1 for tok in rare_tokens if tok in top5_tokens) / len(rare_tokens)
        else:
            rare_token_coverage = 0.5

        if self.indexer.sent_embs_np is not None and top1_doc_idx < len(self.indexer.doc_sent_spans):
            sent_start, sent_end = self.indexer.doc_sent_spans[top1_doc_idx]
            top1_sent_vecs = self.indexer.sent_embs_np[sent_start:sent_end].astype(np.float32)
            sent_sims = top1_sent_vecs @ original_query_vec
            best_sent_idx = int(np.argmax(sent_sims))
            anchor_vec = top1_sent_vecs[best_sent_idx]
            hop1_sim = float(sent_sims[best_sent_idx])
        else:
            anchor_vec = self.indexer.doc_embs_np[top1_doc_idx]
            hop1_sim = float(np.dot(anchor_vec, original_query_vec))

        orthogonal_residual = original_query_vec - float(np.dot(original_query_vec, anchor_vec)) * anchor_vec
        orthogonal_residual = orthogonal_residual / max(1e-6, float(np.linalg.norm(orthogonal_residual)))

        top1_title_norm = normalize_answer(_PAREN_DISAMBIG_RE.sub("", top1_passage.passage.title))
        hop2_candidates = [
            scored_passage for scored_passage in final_passages[1:6]
            if normalize_answer(_PAREN_DISAMBIG_RE.sub("", scored_passage.passage.title)) != top1_title_norm
        ] or final_passages[1:3]
        best_hop2_residual_sim = 0.0
        has_bridge_link = False
        for scored_passage in hop2_candidates:
            cand_doc_idx = scored_passage.doc_idx
            has_fwd_link, has_bwd_link = self._has_causal_bridge_link(top1_doc_idx, cand_doc_idx, neural_links)
            has_bridge_link = has_bridge_link or has_fwd_link or has_bwd_link
            if self.indexer.sent_embs_np is not None and cand_doc_idx < len(self.indexer.doc_sent_spans):
                cand_s0, cand_s1 = self.indexer.doc_sent_spans[cand_doc_idx]
                cand_res_sim = (
                    float(np.max(self.indexer.sent_embs_np[cand_s0:cand_s1].astype(np.float32) @ orthogonal_residual))
                    if cand_s1 > cand_s0
                    else 0.0
                )
            else:
                cand_res_sim = float(np.dot(self.indexer.doc_embs_np[cand_doc_idx], orthogonal_residual))
            best_hop2_residual_sim = max(best_hop2_residual_sim, cand_res_sim)

        top1_margin_above_bg = max(0.0, float(top1_passage.raw_score) - background_mean)
        evidence_confidence = (
            0.28 * hop1_sim
            + 0.22 * rare_token_coverage
            + 0.32 * best_hop2_residual_sim
            + 0.08 * top1_margin_above_bg
            + (0.10 if has_bridge_link else 0.0)
        )
        return float(evidence_confidence), bool(evidence_confidence < 0.555)

    def _compute_gate_diagnostics(
        self, raw_row: np.ndarray, post_row: np.ndarray, final_top5_ids: Set[str], gold_ids: Set[str]
    ) -> Tuple[float, float, float, float, Set[str], Set[str]]:
        """Compute pre- and post-gating gold vs. distractor score margins and Top-5 gold drops."""
        if not gold_ids:
            return 0.0, 0.0, 0.0, 0.0, set(), set()
        gold_indices = [self.indexer.doc_id_to_idx[gid] for gid in gold_ids if gid in self.indexer.doc_id_to_idx]
        if not gold_indices:
            return 0.0, 0.0, 0.0, 0.0, set(), set()
        pre_min_gold = float(raw_row[gold_indices].min())
        post_min_gold = float(post_row[gold_indices].min())
        saved_raw, saved_post = raw_row[gold_indices].copy(), post_row[gold_indices].copy()
        raw_row[gold_indices] = -1e9
        post_row[gold_indices] = -1e9
        pre_max_distractor, post_max_distractor = float(raw_row.max()), float(post_row.max())
        raw_row[gold_indices] = saved_raw
        post_row[gold_indices] = saved_post
        top5_k = min(5, len(raw_row))
        pre_top5_indices = set(np.argpartition(raw_row, -top5_k)[-top5_k:].tolist())
        pre_top5_golds = {self.indexer.passages[g_idx].doc_id for g_idx in gold_indices if g_idx in pre_top5_indices}
        return pre_min_gold, pre_max_distractor, post_min_gold, post_max_distractor, (pre_top5_golds - final_top5_ids), pre_top5_golds
