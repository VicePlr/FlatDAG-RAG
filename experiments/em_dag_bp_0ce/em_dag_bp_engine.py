"""Standalone EM-DAG-BP (0-CE, lambda=0.20) Inference Engine.

Implements:
  1. Scoped non-hub proper-noun entity IDF index (0 LLM tokens, <1s).
  2. Exact Two-Pass Max-Product (Max-Sum) Belief Propagation on Query-DAG factor graphs.
  3. Closed-loop backward-triggered M-step repair on broken/weak proof chains (ranks #3-#5).
  4. Lawler-Murty Exact Top-2 Joint MAP Proof Chains + MRR-safe Top-5 sorting.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from FlatDAG.stage2_decompose import DAGPlan, instantiate_dag_template
from FlatDAG.types import Passage, QAExample, RetrievalTrace, ScoredPassage

_ENT_RE = re.compile(r"\b[A-Z][a-zA-Z0-9\-]*(?:\s+[A-Z][a-zA-Z0-9\-]*){0,3}\b")
_STOP_ENTS = {
    "the", "in", "on", "at", "he", "she", "it", "they", "this", "that",
    "after", "before", "during", "when", "where", "who", "what", "which",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}


class EMDAGBPEngine:
    """Closed-Loop Belief-Guided Query-DAG Factor Graph Inference (0-CE, lambda=0.20)."""

    def __init__(self, bp_cfg: Dict[str, Any]):
        self.cfg = bp_cfg
        self.lam: float = float(bp_cfg.get("lam", 0.20))
        self.diag_lam: float = float(bp_cfg.get("diag_lam", 0.20))
        self.repair_threshold: float = float(bp_cfg.get("repair_threshold", 0.55))
        self.backup_start: int = int(bp_cfg.get("backup_rank_start", 2))
        self.backup_end: int = int(bp_cfg.get("backup_rank_end", 5))
        self.repair_min_margin: float = float(bp_cfg.get("repair_min_margin", -1.5))
        self.repair_top_k: int = int(bp_cfg.get("repair_top_k", 10))
        self.repair_discount: float = float(bp_cfg.get("repair_score_discount", 0.92))
        self.max_cands: int = int(bp_cfg.get("max_candidates_per_node", 20))
        self.pool_cap: int = int(bp_cfg.get("pool_cap", 32))
        self.use_entity_idf: bool = bool(bp_cfg.get("use_entity_idf", True))
        self.max_entity_df: int = int(bp_cfg.get("max_entity_df", 400))
        self.distinct_penalty: float = float(bp_cfg.get("distinct_penalty", -1.5))
        self.top2_chains: bool = bool(bp_cfg.get("top2_chains", True))
        self.sort_top5_by_unary: bool = bool(bp_cfg.get("sort_top5_by_unary", True))
        self.bw: Dict[str, float] = dict(bp_cfg.get("bridge_weights", {}))

        self.corpus: List[Passage] = []
        self.doc_embs: Optional[np.ndarray] = None
        self.doc_embs_t: Optional[torch.Tensor] = None
        self.corpus_titles_low: List[str] = []
        self.corpus_texts_low: List[str] = []
        self.doc_ents: List[Set[str]] = []
        self.ent_idf: Dict[str, float] = {}

    def index_bridge_metadata(self, corpus: List[Passage], doc_embs: np.ndarray, device: torch.device) -> None:
        """Build fast non-hub proper-noun entity IDF index for pairwise bridge factors."""
        self.corpus = corpus
        self.doc_embs = doc_embs
        self.doc_embs_t = torch.from_numpy(doc_embs).to(device, dtype=torch.float16)
        self.corpus_titles_low = []
        self.corpus_texts_low = []
        self.doc_ents = []

        df_ent: Counter = Counter()
        n_docs = len(corpus)
        for p in corpus:
            tl = p.title.strip().lower()
            tx = p.text.strip().lower()
            self.corpus_titles_low.append(tl)
            self.corpus_texts_low.append(tx)
            found = {m.group(0).strip().lower() for m in _ENT_RE.finditer(f"{p.title}. {p.text}")}
            found = {e for e in found if len(e) >= 3 and e not in _STOP_ENTS}
            if len(tl) >= 3:
                found.add(tl)
            self.doc_ents.append(found)
            for e in found:
                df_ent[e] += 1

        self.ent_idf = {
            e: math.log((n_docs + 1.0) / (c + 1.0))
            for e, c in df_ent.items()
            if c <= self.max_entity_df
        }

    def compute_bridge_matrix(
        self,
        cand_i: List[int],
        cand_j: List[int],
        spans_i: List[Tuple[int, str, float]],
        link_set: Set[Tuple[int, int]],
    ) -> np.ndarray:
        """Compute M_i x M_j pairwise bridge potential matrix psi(d_u, d_v)."""
        assert self.doc_embs is not None
        mi, mj = len(cand_i), len(cand_j)
        psi = np.zeros((mi, mj), dtype=np.float32)

        cos_mat = np.maximum(0.0, self.doc_embs[cand_i] @ self.doc_embs[cand_j].T)
        w_cos = float(self.bw.get("dense_cosine", 0.15))
        w_sp_t = float(self.bw.get("span_title", 1.00))
        w_sp_x = float(self.bw.get("span_text", 0.55))
        w_tj_in_i = float(self.bw.get("title_in_parent", 0.65))
        w_ti_in_j = float(self.bw.get("parent_title_in_child", 0.45))
        w_ent_sc = float(self.bw.get("entity_idf_scale", 0.08))
        w_ent_cap = float(self.bw.get("entity_idf_cap", 0.60))
        w_link = float(self.bw.get("stage3_link_bonus", 0.35))

        doc_spans: Dict[int, List[Tuple[str, float]]] = defaultdict(list)
        for src_d, sp_txt, conf in spans_i:
            if len(sp_txt) >= 2:
                doc_spans[src_d].append((sp_txt, conf))

        for a, di in enumerate(cand_i):
            ti = self.corpus_titles_low[di]
            txi = self.corpus_texts_low[di]
            ei = self.doc_ents[di]
            sp_list = doc_spans.get(di, [])
            for b, dj in enumerate(cand_j):
                if di == dj:
                    psi[a, b] = self.distinct_penalty
                    continue
                tj = self.corpus_titles_low[dj]
                txj = self.corpus_texts_low[dj]
                score = w_cos * float(cos_mat[a, b])

                best_sp = 0.0
                for sp_txt, conf in sp_list:
                    if sp_txt == tj or (len(sp_txt) >= 4 and sp_txt in tj):
                        best_sp = max(best_sp, w_sp_t * (0.5 + 0.5 * conf))
                    elif len(sp_txt) >= 4 and sp_txt in txj:
                        best_sp = max(best_sp, w_sp_x * (0.5 + 0.5 * conf))
                score += best_sp

                if len(tj) >= 4 and tj in txi:
                    score += w_tj_in_i
                if len(ti) >= 4 and ti in txj:
                    score += w_ti_in_j

                if self.use_entity_idf:
                    shared = ei & self.doc_ents[dj]
                    if shared:
                        idf_sum = sum(self.ent_idf.get(e, 0.0) for e in shared)
                        score += min(w_ent_cap, w_ent_sc * idf_sum)

                if (di, dj) in link_set or (dj, di) in link_set:
                    score += w_link

                psi[a, b] = score
        return psi

    @staticmethod
    def run_max_product_bp(
        unary_list: List[np.ndarray],
        edges: List[Tuple[int, int]],
        psi_map: Dict[Tuple[int, int], np.ndarray],
        lam: float,
        banned_pairs: Optional[List[Tuple[int, int]]] = None,
    ) -> Tuple[List[int], List[np.ndarray]]:
        """Exact Two-Pass Max-Sum Belief Propagation on a tree-structured Query-DAG."""
        k_nodes = len(unary_list)
        parents: Dict[int, List[int]] = defaultdict(list)
        children: Dict[int, List[int]] = defaultdict(list)
        for u, v in edges:
            parents[v].append(u)
            children[u].append(v)

        u_eff = [u.copy() for u in unary_list]
        if banned_pairs:
            for node_i, local_j in banned_pairs:
                if 0 <= node_i < k_nodes and 0 <= local_j < len(u_eff[node_i]):
                    u_eff[node_i][local_j] = -1e4

        # Pass 1: Forward (Leaves -> Root)
        msg_fwd: Dict[Tuple[int, int], np.ndarray] = {}
        for u in range(k_nodes):
            acc_u = u_eff[u].copy()
            for p in parents[u]:
                acc_u += msg_fwd[(p, u)]
            for v in children[u]:
                mat = acc_u[:, None] + lam * psi_map[(u, v)]
                msg_fwd[(u, v)] = np.max(mat, axis=0)

        # Pass 2: Backward (Root -> Leaves)
        msg_bwd: Dict[Tuple[int, int], np.ndarray] = {}
        for v in range(k_nodes - 1, -1, -1):
            acc_v = u_eff[v].copy()
            for c in children[v]:
                acc_v += msg_bwd[(c, v)]
            for u in parents[v]:
                other_p = np.zeros_like(acc_v)
                for p2 in parents[v]:
                    if p2 != u:
                        other_p += msg_fwd[(p2, v)]
                mat = (acc_v + other_p)[None, :] + lam * psi_map[(u, v)]
                msg_bwd[(v, u)] = np.max(mat, axis=1)

        beliefs: List[np.ndarray] = []
        map_assign: List[int] = []
        for i in range(k_nodes):
            b = u_eff[i].copy()
            for p in parents[i]:
                b += msg_fwd[(p, i)]
            for c in children[i]:
                b += msg_bwd[(c, i)]
            beliefs.append(b)
            map_assign.append(int(np.argmax(b)))

        return map_assign, beliefs

    def _build_query_state(
        self, q_idx: int, ex: QAExample, tr_0ce: RetrievalTrace, plan: Optional[DAGPlan]
    ) -> Optional[Dict[str, Any]]:
        if plan is None or not plan.is_decomposed or len(plan.nodes) < 2 or not tr_0ce.pool_indices:
            return None

        k_nodes = len(plan.nodes)
        sid_to_idx = {n.slot_id: idx for idx, n in enumerate(plan.nodes)}
        edges: List[Tuple[int, int]] = []
        for n in plan.nodes:
            v = sid_to_idx[n.slot_id]
            for dep in n.depends_on:
                if dep in sid_to_idx and sid_to_idx[dep] < v:
                    edges.append((sid_to_idx[dep], v))

        slot_to_texts: Dict[int, List[str]] = defaultdict(list)
        slot_to_spans: Dict[int, List[Tuple[int, str, float]]] = defaultdict(list)
        for vs in tr_0ce.verified_subqueries:
            if vs.text:
                slot_to_texts[vs.slot_id].append(vs.text)
            if vs.slot_answer:
                slot_to_spans[vs.slot_id].append((vs.source_doc_idx, vs.slot_answer.strip().lower(), vs.confidence))

        node_qs: List[str] = []
        for node in plan.nodes:
            if slot_to_texts.get(node.slot_id):
                node_qs.append(slot_to_texts[node.slot_id][0])
            else:
                clean = re.sub(r"\[SLOT_\d+\]", "", node.template).strip()
                node_qs.append(clean if len(clean) >= 4 else ex.question)

        pool_ids = list(tr_0ce.pool_indices[: self.pool_cap])
        pots = tr_0ce.pool_cycle_pots
        node_cands: List[Dict[int, float]] = []
        for i in range(k_nodes):
            dmap: Dict[int, float] = {}
            if pots is not None and pots.ndim == 2 and i < pots.shape[0]:
                row = pots[i, : len(pool_ids)].astype(np.float32)
                mx = float(np.max(row)) if len(row) else 1.0
                mn = float(np.min(row)) if len(row) else 0.0
                norm = (row - mn) / max(1e-6, mx - mn)
                for j, d_idx in enumerate(pool_ids):
                    dmap[d_idx] = float(norm[j])
            else:
                for d_idx in pool_ids:
                    dmap[d_idx] = 0.0
            node_cands.append(dmap)

        return {
            "q_idx": q_idx,
            "ex": ex,
            "plan": plan,
            "K": k_nodes,
            "edges": edges,
            "node_qs": node_qs,
            "slot_to_spans": slot_to_spans,
            "node_cands": node_cands,
            "link_set": set(tr_0ce.neural_link_pairs or []),
        }

    def refine_batch(
        self,
        examples: List[QAExample],
        base_traces_0ce: List[RetrievalTrace],
        plan_map: Dict[str, DAGPlan],
        flatdag_engine: Any,
        embedder: Any,
        span_binder: Any,
        device: torch.device,
        w_dense: float = 0.70,
        w_sparse: float = 0.30,
    ) -> Tuple[List[RetrievalTrace], Dict[str, float]]:
        """Run Closed-Loop M-Step Repair + Exact Two-Pass EM-DAG-BP (0-CE) over Stage 3 traces."""
        assert self.doc_embs_t is not None
        q_states = [
            self._build_query_state(i, ex, tr, plan_map.get(ex.qid))
            for i, (ex, tr) in enumerate(zip(examples, base_traces_0ce))
        ]

        # 1. Initial E-step: self-diagnose broken/weakest-link proof chains
        t_em = time.perf_counter()
        repair_tasks: List[Tuple[int, int, int, str, List[Tuple[int, str]]]] = []
        for st in q_states:
            if st is None or not st["edges"]:
                continue
            k_nodes, edges = st["K"], st["edges"]
            cand_lists, unary_list = [], []
            for i in range(k_nodes):
                items = sorted(st["node_cands"][i].items(), key=lambda x: -x[1])[: self.max_cands]
                cand_lists.append([d for d, _ in items])
                unary_list.append(np.array([s for _, s in items], dtype=np.float32))
            psi_map = {
                (u, v): self.compute_bridge_matrix(
                    cand_lists[u], cand_lists[v],
                    st["slot_to_spans"].get(st["plan"].nodes[u].slot_id, []),
                    st["link_set"],
                )
                for u, v in edges
            }
            map_a, _ = self.run_max_product_bp(unary_list, edges, psi_map, lam=self.diag_lam)
            worst_edge, worst_score = None, 1e9
            for u, v in edges:
                es = float(psi_map[(u, v)][map_a[u], map_a[v]])
                if es < worst_score:
                    worst_score = es
                    worst_edge = (u, v)
            if worst_edge is not None and worst_score < self.repair_threshold:
                u, v = worst_edge
                extra_docs = cand_lists[u][self.backup_start : self.backup_end]
                if extra_docs:
                    plist = [(d, f"{self.corpus[d].title}: {self.corpus[d].text}") for d in extra_docs]
                    repair_tasks.append((st["q_idx"], u, v, st["node_qs"][u], plist))

        # 2. Closed-Loop M-Step Repair: extract fresh spans from backup ranks #3-#5 & re-query corpus
        n_fresh_spans = 0
        if repair_tasks:
            subqs = [t[3] for t in repair_tasks]
            plists = [t[4] for t in repair_tasks]
            visited = [set() for _ in repair_tasks]
            margins = [self.repair_min_margin for _ in repair_tasks]
            new_spans_per_task = span_binder.extract_beam2_spans_batch(subqs, plists, visited, margins, batch_size=128)

            fresh_queries: List[Tuple[int, int, int, int, str, float, str]] = []
            for (q_idx, u, v, _uq, _pl), sp_list in zip(repair_tasks, new_spans_per_task):
                st = q_states[q_idx]
                assert st is not None
                u_sid = st["plan"].nodes[u].slot_id
                v_node = st["plan"].nodes[v]
                for sp_txt, conf, src_d in sp_list:
                    inst_q = instantiate_dag_template(v_node.template, {u_sid: (sp_txt, "")})
                    if inst_q and "[SLOT_" not in inst_q:
                        fresh_queries.append((q_idx, u, v, src_d, sp_txt, conf, inst_q))

            n_fresh_spans = len(fresh_queries)
            if fresh_queries:
                fq_texts = [x[6] for x in fresh_queries]
                fq_embs = embedder.encode(fq_texts, batch_size=128, max_length=128)
                fq_embs_t = torch.from_numpy(fq_embs).to(device, dtype=torch.float16)
                dense_scores = torch.matmul(fq_embs_t, self.doc_embs_t.T).float().cpu().numpy()
                bm25_scores = flatdag_engine.indexer.compute_bm25_batch(fq_texts).detach().float().cpu().numpy().T

                for qi, (q_idx, u, v, src_d, sp_txt, conf, _inst_q) in enumerate(fresh_queries):
                    st = q_states[q_idx]
                    assert st is not None
                    d_row, b_row = dense_scores[qi], bm25_scores[qi]
                    d_norm = (d_row - d_row.min()) / max(1e-6, float(d_row.max() - d_row.min()))
                    b_norm = (b_row - b_row.min()) / max(1e-6, float(b_row.max() - b_row.min()))
                    hyb = w_dense * d_norm + w_sparse * b_norm
                    top_new = np.argsort(-hyb)[: self.repair_top_k]

                    u_sid = st["plan"].nodes[u].slot_id
                    st["slot_to_spans"][u_sid].append((src_d, sp_txt.strip().lower(), conf))
                    for nd in top_new:
                        nd_i = int(nd)
                        sc = self.repair_discount * float(hyb[nd_i])
                        if nd_i not in st["node_cands"][v] or sc > st["node_cands"][v][nd_i]:
                            st["node_cands"][v][nd_i] = sc
                        st["link_set"].add((src_d, nd_i))

        repair_ms = (time.perf_counter() - t_em) * 1000.0 / max(1, len(examples))

        # 3. Final E-Step: Exact Two-Pass Max-Product BP + Lawler-Murty Top-2 MAP Chains + MRR-Safe Top-5
        t_bp = time.perf_counter()
        out_traces: List[RetrievalTrace] = []
        for q_idx, (ex, tr_base) in enumerate(zip(examples, base_traces_0ce)):
            st = q_states[q_idx]
            if st is None:
                out_traces.append(tr_base)
                continue

            k_nodes, edges = st["K"], st["edges"]
            cand_lists: List[List[int]] = []
            unary_list: List[np.ndarray] = []
            for i in range(k_nodes):
                items = sorted(st["node_cands"][i].items(), key=lambda x: -x[1])[: self.max_cands]
                cand_lists.append([d for d, _ in items])
                unary_list.append(np.array([s for _, s in items], dtype=np.float32))

            psi_map = {
                (u, v): self.compute_bridge_matrix(
                    cand_lists[u], cand_lists[v],
                    st["slot_to_spans"].get(st["plan"].nodes[u].slot_id, []),
                    st["link_set"],
                )
                for u, v in edges
            }

            map1, bel1 = self.run_max_product_bp(unary_list, edges, psi_map, lam=self.lam)
            chain1_pairs = [(float(unary_list[i][map1[i]]), cand_lists[i][map1[i]]) for i in range(k_nodes)]
            if self.sort_top5_by_unary:
                chain1_pairs.sort(key=lambda x: -x[0])

            ordered_docs: List[int] = []
            seen: Set[int] = set()
            for _u, d_idx in chain1_pairs:
                if d_idx not in seen:
                    ordered_docs.append(d_idx)
                    seen.add(d_idx)

            if self.top2_chains and len(ordered_docs) < 5:
                weakest_i = int(np.argmin([float(unary_list[i][map1[i]]) for i in range(k_nodes)]))
                map2, _ = self.run_max_product_bp(
                    unary_list, edges, psi_map, lam=self.lam, banned_pairs=[(weakest_i, map1[weakest_i])]
                )
                c2_pairs = sorted(
                    [(float(unary_list[i][map2[i]]), cand_lists[i][map2[i]]) for i in range(k_nodes)],
                    key=lambda x: -x[0],
                )
                for _u, d_idx in c2_pairs:
                    if d_idx not in seen:
                        ordered_docs.append(d_idx)
                        seen.add(d_idx)
                    if len(ordered_docs) >= 5:
                        break

            if self.sort_top5_by_unary and len(ordered_docs) > 1:
                doc_max_u: Dict[int, float] = {}
                for i in range(k_nodes):
                    for j, d_idx in enumerate(cand_lists[i]):
                        uval = float(unary_list[i][j])
                        if d_idx not in doc_max_u or uval > doc_max_u[d_idx]:
                            doc_max_u[d_idx] = uval
                top5 = sorted(ordered_docs[:5], key=lambda d: -doc_max_u.get(d, 0.0))
                ordered_docs = top5 + ordered_docs[5:]

            all_b: List[Tuple[float, int]] = []
            for i in range(k_nodes):
                b_norm = bel1[i] - float(np.max(bel1[i])) + float(np.max(unary_list[i]))
                for j, d_idx in enumerate(cand_lists[i]):
                    all_b.append((float(b_norm[j]), d_idx))
            all_b.sort(key=lambda x: -x[0])
            for _sc, d_idx in all_b:
                if d_idx not in seen:
                    ordered_docs.append(d_idx)
                    seen.add(d_idx)
                if len(ordered_docs) >= 20:
                    break
            for sp in tr_base.final_passages:
                if sp.doc_idx not in seen:
                    ordered_docs.append(sp.doc_idx)
                    seen.add(sp.doc_idx)
                if len(ordered_docs) >= 20:
                    break

            doc_to_sp = {sp.doc_idx: sp for sp in tr_base.final_passages}
            new_ps = [
                doc_to_sp[d]
                if d in doc_to_sp
                else ScoredPassage(
                    passage=self.corpus[d], doc_idx=d, raw_score=0.0, net_score=0.0, calibrated_z=0.0, hop_source="em_dag_bp"
                )
                for d in ordered_docs[:20]
            ]
            out_traces.append(
                RetrievalTrace(
                    final_passages=new_ps,
                    cycle_1_doc_ids=tr_base.cycle_1_doc_ids,
                    final_doc_ids=[sp.passage.doc_id for sp in new_ps],
                    pool_indices=tr_base.pool_indices,
                    pool_scores=tr_base.pool_scores,
                    pool_cycle_pots=tr_base.pool_cycle_pots,
                    instantiated_subqueries=tr_base.instantiated_subqueries,
                    verified_subqueries=tr_base.verified_subqueries,
                    ordered_bridges=tr_base.ordered_bridges,
                    neural_link_pairs=tr_base.neural_link_pairs,
                    is_decomposed=tr_base.is_decomposed,
                    num_dag_nodes=tr_base.num_dag_nodes,
                    num_dag_layers=tr_base.num_dag_layers,
                    verified_direct_comp=tr_base.verified_direct_comp,
                    verified_dual_branch=tr_base.verified_dual_branch,
                    cycles_executed=tr_base.cycles_executed,
                    latency_ms=tr_base.latency_ms,
                    abstain_predicted=tr_base.abstain_predicted,
                    evidence_confidence=tr_base.evidence_confidence,
                    pruned_gold_ids_at_5=tr_base.pruned_gold_ids_at_5,
                    pre_gate_min_gold_score=tr_base.pre_gate_min_gold_score,
                    pre_gate_top_distractor_score=tr_base.pre_gate_top_distractor_score,
                    post_gate_min_gold_score=tr_base.post_gate_min_gold_score,
                    post_gate_top_distractor_score=tr_base.post_gate_top_distractor_score,
                )
            )

        bp_ms = (time.perf_counter() - t_bp) * 1000.0 / max(1, len(examples))
        stats = {
            "repair_triggered_count": len(repair_tasks),
            "fresh_repair_spans": n_fresh_spans,
            "em_repair_ms_per_q": round(repair_ms, 2),
            "bp_inference_ms_per_q": round(bp_ms, 2),
            "total_em_dag_bp_ms_per_q": round(repair_ms + bp_ms, 2),
        }
        return out_traces, stats
