"""
Architecture 1 + Anti-Attenuation Graph Propagation:
Zero-LLM Query-Modulated Contextual-Edge Graph for LinearRAG.

Unifies LinearRAG's split 2-graph pipeline into G(q) over (V_E U V_P) and solves
multi-hop PPR attenuation via 4 coupled zero-LLM mechanisms:
  1. Canonical Discourse Vertices V_E: Self-Attention Coreference (K=4, Subject Priority,
     Binding Principle B, Unclipped Salience) + Intra-Passage Surface Alias Unification.
  2. IDF-Specificity Conductance & Super-Hub Gating: Symmetric IDF modulation on both
     Passage <-> Entity (A_EP) and dynamic Entity <-> Entity (A_EE(q)) edges to prevent
     random-walk leakage through high-degree temporal/nationality hubs.
  3. Per-Entity Orthogonal Subspace Query Residual (q_perp_e): Branch-isolated projection
     removing visited entity subspaces from q so intermediate hops match relational bridges
     without LLM query decomposition or cross-branch drift.
  4. Path-Tempered Frontier-Shifted Teleportation & Multi-Scale Heat-Kernel Diffusion:
     Transfers reset mass from expanded stepping-stone anchors toward terminal reasoning
     frontiers, balances parallel multi-seed comparison branches, and blends Geometric PPR
     with Chung's Poisson Heat Kernel exp(-t(I - W)) peaking at distance m ~ t.
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch


_TEMPORAL_OR_NUMERIC_HUB_RE = re.compile(
    r"^(?:"
    r"[\d\s,\-–/\.c]+"
    r"|(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+[\d,\s\-–]+"
    r"|[\d]+\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)(?:\s+[\d,\-–]+)?"
    r"|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|\d+)\s+"
    r"(?:years?|months?|days?|weeks?|centur(?:y|ies))"
    r"|(?:first|second|third|fourth|fifth|1st|2nd|3rd|\d+th)\s+century(?:\s+bc)?"
    r"|the\s+age\s+of\s+\d+"
    r")$",
    re.IGNORECASE,
)


class ContextualEdgeGraphEngine:
    """
    GPU-accelerated unified Contextual-Edge Graph construction, Anti-Attenuation Entity
    Activation, and Multi-Scale (PPR + Heat Kernel) Graph Diffusion.
    """

    def __init__(self, rag, device: Optional[torch.device] = None):
        self.rag = rag
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.entity_hash_ids = list(rag.entity_embedding_store.hash_id_to_text.keys())
        self.passage_hash_ids = list(rag.passage_embedding_store.hash_id_to_text.keys())
        self.sentence_hash_ids = list(rag.sentence_embedding_store.hash_id_to_text.keys())

        self.num_entities = len(self.entity_hash_ids)
        self.num_passages = len(self.passage_hash_ids)
        self.num_sentences = len(self.sentence_hash_ids)

        self.e_hid_to_idx = {h: i for i, h in enumerate(self.entity_hash_ids)}
        self.p_hid_to_idx = {h: i for i, h in enumerate(self.passage_hash_ids)}
        self.s_hid_to_idx = {h: i for i, h in enumerate(self.sentence_hash_ids)}

        self.entity_texts = [
            rag.entity_embedding_store.hash_id_to_text[h] for h in self.entity_hash_ids
        ]
        self.entity_texts_lower = [t.lower() for t in self.entity_texts]

        self.entity_embeddings = np.asarray(rag.entity_embedding_store.embeddings, dtype=np.float32)
        self.passage_embeddings = np.asarray(rag.passage_embedding_store.embeddings, dtype=np.float32)
        self.sentence_embeddings = np.asarray(rag.sentence_embedding_store.embeddings, dtype=np.float32)

        self.sentence_embeddings_t = torch.from_numpy(self.sentence_embeddings).to(self.device)
        self.passage_embeddings_t = torch.from_numpy(self.passage_embeddings).to(self.device)

        self._build_unified_graph_tensors()

    def _build_unified_graph_tensors(self):
        rag = self.rag

        # 1. Build sparse Entity-Sentence incidence matrix B: shape (N_E, N_S)
        b_rows: List[int] = []
        b_cols: List[int] = []
        sent_deg = np.zeros(self.num_sentences, dtype=np.float32)
        ent_sent_df = np.zeros(self.num_entities, dtype=np.int32)
        self.e_idx_to_s_indices: Dict[int, List[int]] = defaultdict(list)
        self.s_idx_to_e_indices: Dict[int, List[int]] = defaultdict(list)

        for s_hid, e_hids in rag.sentence_hash_id_to_entity_hash_ids.items():
            s_idx = self.s_hid_to_idx.get(s_hid)
            if s_idx is None:
                continue
            unique_e_idx = []
            seen = set()
            for eh in e_hids:
                ei = self.e_hid_to_idx.get(eh)
                if ei is not None and ei not in seen:
                    seen.add(ei)
                    unique_e_idx.append(ei)
            if not unique_e_idx:
                continue
            sent_deg[s_idx] = float(len(unique_e_idx))
            self.s_idx_to_e_indices[s_idx] = unique_e_idx
            for ei in unique_e_idx:
                b_rows.append(ei)
                b_cols.append(s_idx)
                self.e_idx_to_s_indices[ei].append(s_idx)
                ent_sent_df[ei] += 1

        if b_rows:
            b_idx = torch.tensor([b_rows, b_cols], dtype=torch.long, device=self.device)
            b_val = torch.ones(len(b_rows), dtype=torch.float32, device=self.device)
            self.B_es = torch.sparse_coo_tensor(
                b_idx, b_val, (self.num_entities, self.num_sentences), device=self.device
            ).coalesce()
            self.BT_se = self.B_es.transpose(0, 1).coalesce()
        else:
            empty_i = torch.zeros((2, 0), dtype=torch.long, device=self.device)
            empty_v = torch.zeros(0, dtype=torch.float32, device=self.device)
            self.B_es = torch.sparse_coo_tensor(empty_i, empty_v, (self.num_entities, self.num_sentences), device=self.device)
            self.BT_se = torch.sparse_coo_tensor(empty_i, empty_v, (self.num_sentences, self.num_entities), device=self.device)

        # Multi-entity sentence mask & Newman inverse-clique denominator 1 / (|E(S)| - 1)
        multi_mask = sent_deg >= 2.0
        inv_clique = np.zeros(self.num_sentences, dtype=np.float32)
        inv_clique[multi_mask] = 1.0 / (sent_deg[multi_mask] - 1.0)
        self.sent_multi_mask_t = torch.from_numpy(multi_mask.astype(np.float32)).to(self.device)
        self.sent_inv_clique_t = torch.from_numpy(inv_clique).to(self.device)
        self.num_contextual_multi_entity_sentences = int(multi_mask.sum())

        # 2. Build Sentence -> Passage provenance mapping
        self.s_idx_to_p_indices: Dict[int, List[int]] = defaultdict(list)
        s2p_raw = getattr(rag, "sentence_to_passage_ids", None) or {}
        if s2p_raw:
            for s_text, pids in s2p_raw.items():
                shid = rag.sentence_embedding_store.text_to_hash_id.get(s_text)
                if shid is not None and shid in self.s_hid_to_idx:
                    si = self.s_hid_to_idx[shid]
                    for pid in pids:
                        pi = self.p_hid_to_idx.get(pid)
                        if pi is not None:
                            self.s_idx_to_p_indices[si].append(pi)
        else:
            p_texts = [rag.passage_embedding_store.hash_id_to_text[pid] for pid in self.passage_hash_ids]
            for s_idx, shid in enumerate(self.sentence_hash_ids):
                stxt = rag.sentence_embedding_store.hash_id_to_text[shid]
                for pi, ptxt in enumerate(p_texts):
                    if stxt in ptxt:
                        self.s_idx_to_p_indices[s_idx].append(pi)

        # 3. Extract symmetric Entity <-> Passage (seen_ep) and Passage <-> Passage (seen_pp)
        seen_ep: Dict[Tuple[int, int], float] = {}
        seen_pp: Dict[Tuple[int, int], float] = {}

        for u_hid, nbrs in rag.node_to_node_stats.items():
            u_is_p = u_hid in self.p_hid_to_idx
            u_is_e = u_hid in self.e_hid_to_idx
            for v_hid, w in nbrs.items():
                if u_hid == v_hid or w <= 0:
                    continue
                v_is_p = v_hid in self.p_hid_to_idx
                v_is_e = v_hid in self.e_hid_to_idx
                if u_is_p and v_is_e:
                    key = (self.e_hid_to_idx[v_hid], self.p_hid_to_idx[u_hid])
                    seen_ep[key] = seen_ep.get(key, 0.0) + float(w)
                elif u_is_e and v_is_p:
                    key = (self.e_hid_to_idx[u_hid], self.p_hid_to_idx[v_hid])
                    seen_ep[key] = seen_ep.get(key, 0.0) + float(w)
                elif u_is_p and v_is_p:
                    pi, pj = self.p_hid_to_idx[u_hid], self.p_hid_to_idx[v_hid]
                    a, b = (pi, pj) if pi < pj else (pj, pi)
                    seen_pp[(a, b)] = seen_pp.get((a, b), 0.0) + float(w)

        # 4. Compute Per-Entity IDF Specificity & Temporal/Super-Hub Gate
        ent_passage_df = np.zeros(self.num_entities, dtype=np.int32)
        for (ei, _pi) in seen_ep.keys():
            ent_passage_df[ei] += 1

        denom_log = math.log(max(2.0, float(self.num_passages) + 1.0))
        eff_df = np.maximum(1.0, ent_passage_df.astype(np.float32))
        raw_idf = np.log((float(self.num_passages) + 1.0) / (eff_df + 0.5)) / denom_log
        self.entity_idf = np.clip(raw_idf, 0.05, 1.0).astype(np.float32)

        self.is_temporal_num = np.array(
            [bool(_TEMPORAL_OR_NUMERIC_HUB_RE.match(t.strip())) for t in self.entity_texts],
            dtype=bool,
        )
        bridge_gate = np.clip(0.20 + 0.85 * np.power(self.entity_idf, 1.15), 0.22, 1.0).astype(np.float32)
        # Penalize ultra-high sentence-degree hubs (e.g. 'american' with 1,243 sentences) & bare years/dates
        high_sent_hub = ent_sent_df > max(80, int(0.012 * max(1, self.num_sentences)))
        bridge_gate[high_sent_hub] = np.minimum(bridge_gate[high_sent_hub], 0.22)
        bridge_gate[self.is_temporal_num] = 0.20
        self.entity_bridge_gate = bridge_gate

        # Surgical mega-hub gate: leaves all normal & mid-IDF entities at 1.0, only damps bare years/dates
        # and extreme mega-hubs (>12% of all passages or >1.2% of all sentences, e.g. 'american', 'english').
        surg_gate = np.ones(self.num_entities, dtype=np.float32)
        mega_passage_hub = ent_passage_df > max(40, int(0.12 * max(1, self.num_passages)))
        surg_gate[mega_passage_hub | high_sent_hub] = 0.28
        surg_gate[self.is_temporal_num] = 0.22
        self.entity_surgical_gate = surg_gate

        self.entity_gate_t = torch.from_numpy(self.entity_bridge_gate).to(self.device)
        self.entity_gate_sqrt_t = torch.sqrt(self.entity_gate_t)

        # 5. Build both Unweighted-IDF (original) and IDF-Conductance-Modulated sparse matrices
        ep_e: List[int] = []
        ep_p: List[int] = []
        ep_w: List[float] = []
        ep_w_idf: List[float] = []

        deg_ep = np.zeros(self.num_entities, dtype=np.float32)
        deg_p = np.zeros(self.num_passages, dtype=np.float32)
        deg_ep_idf = np.zeros(self.num_entities, dtype=np.float32)
        deg_p_idf = np.zeros(self.num_passages, dtype=np.float32)

        for (ei, pi), w in seen_ep.items():
            g_w = float(w) * float(self.entity_bridge_gate[ei])
            ep_e.append(ei)
            ep_p.append(pi)
            ep_w.append(w)
            ep_w_idf.append(g_w)
            deg_ep[ei] += w
            deg_p[pi] += w
            deg_ep_idf[ei] += g_w
            deg_p_idf[pi] += g_w

        pp_u: List[int] = []
        pp_v: List[int] = []
        pp_w: List[float] = []
        for (pi, pj), w in seen_pp.items():
            pp_u.extend([pi, pj])
            pp_v.extend([pj, pi])
            pp_w.extend([w, w])
            deg_p[pi] += w
            deg_p[pj] += w
            deg_p_idf[pi] += w
            deg_p_idf[pj] += w

        if ep_e:
            ep_idx = torch.tensor([ep_e, ep_p], dtype=torch.long, device=self.device)
            ep_val = torch.tensor(ep_w, dtype=torch.float32, device=self.device)
            ep_val_idf = torch.tensor(ep_w_idf, dtype=torch.float32, device=self.device)
            self.A_ep = torch.sparse_coo_tensor(ep_idx, ep_val, (self.num_entities, self.num_passages), device=self.device).coalesce()
            self.A_pe = self.A_ep.transpose(0, 1).coalesce()
            self.A_ep_idf = torch.sparse_coo_tensor(ep_idx, ep_val_idf, (self.num_entities, self.num_passages), device=self.device).coalesce()
            self.A_pe_idf = self.A_ep_idf.transpose(0, 1).coalesce()
        else:
            empty_i = torch.zeros((2, 0), dtype=torch.long, device=self.device)
            empty_v = torch.zeros(0, dtype=torch.float32, device=self.device)
            self.A_ep = torch.sparse_coo_tensor(empty_i, empty_v, (self.num_entities, self.num_passages), device=self.device)
            self.A_pe = torch.sparse_coo_tensor(empty_i, empty_v, (self.num_passages, self.num_entities), device=self.device)
            self.A_ep_idf = self.A_ep
            self.A_pe_idf = self.A_pe

        if pp_u:
            pp_idx = torch.tensor([pp_u, pp_v], dtype=torch.long, device=self.device)
            pp_val = torch.tensor(pp_w, dtype=torch.float32, device=self.device)
            self.A_pp = torch.sparse_coo_tensor(pp_idx, pp_val, (self.num_passages, self.num_passages), device=self.device).coalesce()
        else:
            empty_i = torch.zeros((2, 0), dtype=torch.long, device=self.device)
            empty_v = torch.zeros(0, dtype=torch.float32, device=self.device)
            self.A_pp = torch.sparse_coo_tensor(empty_i, empty_v, (self.num_passages, self.num_passages), device=self.device)

        self.deg_ep_t = torch.from_numpy(deg_ep).to(self.device)
        self.deg_p_t = torch.from_numpy(deg_p).to(self.device)
        self.deg_ep_idf_t = torch.from_numpy(deg_ep_idf).to(self.device)
        self.deg_p_idf_t = torch.from_numpy(deg_p_idf).to(self.device)

        nonzero_ep = deg_ep[deg_ep > 0]
        self.median_deg_ep = float(np.median(nonzero_ep)) if nonzero_ep.size > 0 else 0.03
        nonzero_ep_idf = deg_ep_idf[deg_ep_idf > 0]
        self.median_deg_ep_idf = float(np.median(nonzero_ep_idf)) if nonzero_ep_idf.size > 0 else 0.03

        # Precompute coreference/alias occurrence arrays per entity_raw
        self.passages_lower = [
            rag.passage_embedding_store.hash_id_to_text[pid].lower()
            for pid in self.passage_hash_ids
        ]
        self.coref_ent_to_arr: Dict[str, np.ndarray] = {}
        if rag.coref_passage_entity_counts:
            tmp_map = defaultdict(list)
            for pid, ent_cnts in rag.coref_passage_entity_counts.items():
                pi = self.p_hid_to_idx.get(pid)
                if pi is not None:
                    for eraw, cnt in ent_cnts.items():
                        if cnt > 0:
                            tmp_map[eraw].append((pi, cnt))
            for eraw, items in tmp_map.items():
                arr = np.zeros(self.num_passages, dtype=np.int32)
                for pi, cnt in items:
                    arr[pi] = cnt
                self.coref_ent_to_arr[eraw] = arr

    def get_entity_passage_occurrences(
        self,
        e_idx: int,
        substr_occ_cache: Dict[str, np.ndarray],
    ) -> np.ndarray:
        eraw = self.entity_texts[e_idx]
        elow = self.entity_texts_lower[e_idx]
        occ_base = substr_occ_cache.get(elow)
        if occ_base is None:
            occ_base = np.fromiter(
                (p.count(elow) for p in self.passages_lower),
                dtype=np.int32,
                count=self.num_passages,
            )
            substr_occ_cache[elow] = occ_base
        c_arr = self.coref_ent_to_arr.get(eraw)
        return (occ_base + c_arr) if c_arr is not None else occ_base

    def bridge_aware_residual_entity_activation(
        self,
        q_emb: np.ndarray,
        seed_indices: List[int],
        seed_scores: List[float],
        residual_alpha: float = 0.30,
        min_bridge_sentences: int = 2,
    ) -> Tuple[np.ndarray, Dict[int, Tuple[float, int]], np.ndarray]:
        """
        Original Architecture 1 Hybrid entity activation (kept intact for exact ablation baseline).
        """
        cfg = self.rag.config
        entity_weights = np.zeros(self.num_entities, dtype=np.float32)
        activated: Dict[int, Tuple[float, int]] = {}

        for e_idx, sc in zip(seed_indices, seed_scores):
            fsc = float(sc)
            entity_weights[e_idx] = max(entity_weights[e_idx], fsc)
            prev = activated.get(e_idx)
            if prev is None or fsc > prev[0]:
                activated[e_idx] = (fsc, 1)

        raw_sent_sims = np.dot(self.sentence_embeddings, q_emb.reshape(-1)).astype(np.float32)
        p_sent_bonus = np.zeros(self.num_passages, dtype=np.float32)

        for e_idx, (esc, _tier) in activated.items():
            for s_idx in self.e_idx_to_s_indices.get(e_idx, ()):
                sim_val = float(raw_sent_sims[s_idx])
                if sim_val > 0.35:
                    val = esc * sim_val
                    for pi in self.s_idx_to_p_indices.get(s_idx, ()):
                        if val > p_sent_bonus[pi]:
                            p_sent_bonus[pi] = val

        used_sentences: Set[int] = set()
        visited_entities: Set[int] = set(activated.keys())
        current_frontier: Dict[int, float] = {ei: sc for ei, (sc, _) in activated.items()}
        q_curr = q_emb.reshape(-1).astype(np.float32).copy()

        top_k_base = cfg.top_k_sentence

        iteration = 1
        while current_frontier and iteration < cfg.max_iterations:
            hop_sent_sims = (
                raw_sent_sims
                if iteration == 1
                else np.dot(self.sentence_embeddings, q_curr).astype(np.float32)
            )
            new_frontier: Dict[int, float] = {}
            matched_sent_vecs: List[np.ndarray] = []

            for e_idx, e_score in current_frontier.items():
                if e_score < cfg.iteration_threshold:
                    continue
                cand_s = [si for si in self.e_idx_to_s_indices.get(e_idx, ()) if si not in used_sentences]
                if not cand_s:
                    continue

                sims = hop_sent_sims[cand_s]
                order = np.argsort(sims)[::-1]
                top1_sim = float(sims[order[0]]) if len(order) > 0 else 0.0

                chosen_pos: List[Tuple[int, bool]] = []
                bridge_picked = 0
                near_tie_added = 0
                for pos in order:
                    s_idx = cand_s[pos]
                    s_val = float(sims[pos])
                    ents_in_s = self.s_idx_to_e_indices.get(s_idx, ())
                    has_new_ent = any(nxt not in visited_entities for nxt in ents_in_s)

                    if len(chosen_pos) < top_k_base:
                        chosen_pos.append((pos, False))
                        if has_new_ent:
                            bridge_picked += 1
                    elif has_new_ent:
                        if bridge_picked == 0 and s_val >= 0.36:
                            chosen_pos.append((pos, True))
                            bridge_picked += 1
                        elif near_tie_added == 0 and top_k_base == 1 and s_val >= max(0.46, top1_sim - 0.06):
                            chosen_pos.append((pos, False))
                            bridge_picked += 1
                            near_tie_added += 1

                    if len(chosen_pos) >= top_k_base and bridge_picked >= 1 and (
                        top_k_base > 1 or near_tie_added >= 1 or s_val < top1_sim - 0.06
                    ):
                        break

                for rank_i, (pos, is_rescue) in enumerate(chosen_pos):
                    s_idx = cand_s[pos]
                    s_sim = float(sims[pos])
                    if s_sim <= 0:
                        continue
                    used_sentences.add(s_idx)
                    matched_sent_vecs.append(self.sentence_embeddings[s_idx])

                    rank_factor = 1.0 if rank_i < top_k_base else 0.90
                    prop_score = e_score * s_sim * rank_factor
                    eff_thresh = cfg.iteration_threshold * (0.90 if is_rescue else 1.0)

                    for nxt_e in self.s_idx_to_e_indices.get(s_idx, ()):
                        if nxt_e == e_idx:
                            continue
                        if prop_score < eff_thresh:
                            continue
                        entity_weights[nxt_e] += prop_score

                        old = activated.get(nxt_e)
                        nxt_tier = iteration + 1
                        if old is None:
                            activated[nxt_e] = (prop_score, nxt_tier)
                        else:
                            activated[nxt_e] = (max(old[0], prop_score), min(old[1], nxt_tier))

                        if nxt_e not in seed_indices:
                            new_frontier[nxt_e] = max(new_frontier.get(nxt_e, 0.0), prop_score)

            visited_entities.update(new_frontier.keys())

            for ne_idx, n_sc in new_frontier.items():
                denom = iteration + 1
                for s_idx in self.e_idx_to_s_indices.get(ne_idx, ()):
                    sim_val = float(raw_sent_sims[s_idx])
                    if sim_val > 0.35:
                        val = (n_sc / denom) * sim_val
                        for pi in self.s_idx_to_p_indices.get(s_idx, ()):
                            if val > p_sent_bonus[pi]:
                                p_sent_bonus[pi] = val

            if residual_alpha > 0 and matched_sent_vecs and new_frontier:
                mean_s = np.mean(np.stack(matched_sent_vecs, axis=0), axis=0)
                s_norm = np.linalg.norm(mean_s)
                if s_norm > 1e-6:
                    u_dir = mean_s / s_norm
                    proj = float(np.dot(q_curr, u_dir))
                    if proj > 0:
                        q_res = q_curr - residual_alpha * proj * u_dir
                        rn = np.linalg.norm(q_res)
                        if rn > 1e-6:
                            q_curr = q_res / rn

            current_frontier = new_frontier
            iteration += 1

        return entity_weights, activated, p_sent_bonus

    def anti_attenuation_entity_activation_and_reset(
        self,
        q_emb: np.ndarray,
        dpr_norm_q: np.ndarray,
        seed_indices: List[int],
        seed_scores: List[float],
        substr_occ_cache: Dict[str, np.ndarray],
        use_idf_hub_gate: bool = True,
        surgical_mega_hub_only: bool = False,
        use_ortho_entity_residual: bool = True,
        use_tempered_frontier_shift: bool = True,
        ortho_entity_alpha: float = 0.55,
        ortho_q0_anchor_weight: float = 0.0,
        sent_residual_alpha: float = 0.28,
        stepping_stone_keep: float = 0.68,
        frontier_boost: float = 1.35,
        tier_decay_rate: float = 0.22,
        sent_p_weight: float = 0.35,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Combined Anti-Attenuation Stage-1 + Teleportation Reset Builder:
          - `use_idf_hub_gate`: Calibrates co-seed specificity (damping NORP/date super-hubs
            like 'italian', 'american', '835' when a specific seed exists) and weights entity
            bridges & passage bonuses by IDF specificity.
          - `use_ortho_entity_residual`: Per-entity orthogonal subspace projection q_perp_e
            (isolated per reasoning branch, active from Hop 1!) + novel specific-entity tie-breaker.
          - `use_tempered_frontier_shift`: Path-tempered multi-hop propagation + stepping-stone
            attenuation -> terminal frontier mass transfer + sublinear tier relief + soft
            multi-seed branch balancing.
        Returns:
          - reset_e: np.ndarray (N_E,)
          - reset_p: np.ndarray (N_P,)
        """
        cfg = self.rag.config
        q0 = q_emb.reshape(-1).astype(np.float32)
        q0_norm = float(np.linalg.norm(q0))
        if q0_norm > 1e-6:
            q0 = q0 / q0_norm

        raw_sent_sims = np.dot(self.sentence_embeddings, q0).astype(np.float32)
        active_gate_arr = self.entity_surgical_gate if surgical_mega_hub_only else self.entity_bridge_gate

        # 1. Calibrate Seed Entities & Assign Distinct Specific Seed Branches
        max_seed_idf = max((float(self.entity_idf[ei]) for ei in seed_indices), default=0.0)
        max_seed_sim = max((float(sc) for sc in seed_scores), default=0.0)

        # activated[ei] = (best_score, earliest_tier, branch_id)
        activated: Dict[int, Tuple[float, int, int]] = {}
        raw_frontier: Dict[int, float] = {}
        temp_frontier: Dict[int, float] = {}
        frontier_q: Dict[int, np.ndarray] = {}
        frontier_branch: Dict[int, int] = {}

        specific_branch_count = 0
        seed_set: Set[int] = set()

        for ei, sc in zip(seed_indices, seed_scores):
            fsc = float(sc)
            if use_idf_hub_gate:
                if max_seed_sim >= 0.72 and fsc < 0.54:
                    fsc *= 0.25
                if surgical_mega_hub_only:
                    if max_seed_idf >= 0.40 and active_gate_arr[ei] < 0.50:
                        fsc *= float(active_gate_arr[ei])
                else:
                    if max_seed_idf >= 0.50 and (self.entity_idf[ei] < 0.40 or self.is_temporal_num[ei]):
                        fsc *= float(active_gate_arr[ei]) * 0.65

            is_specific_seed = (active_gate_arr[ei] >= 0.55 and not self.is_temporal_num[ei] and fsc >= 0.45)
            prev = activated.get(ei)
            if prev is not None:
                b_id = prev[2]
                if fsc > prev[0]:
                    activated[ei] = (fsc, 1, b_id)
                    raw_frontier[ei] = fsc
                    temp_frontier[ei] = fsc
            else:
                if is_specific_seed:
                    b_id = specific_branch_count
                    specific_branch_count += 1
                else:
                    b_id = -1
                activated[ei] = (fsc, 1, b_id)
                raw_frontier[ei] = fsc
                temp_frontier[ei] = fsc
                frontier_q[ei] = q0.copy()
                frontier_branch[ei] = b_id
                seed_set.add(ei)

        p_sent_bonus = np.zeros(self.num_passages, dtype=np.float32)
        for ei, (esc, _tier, _bid) in activated.items():
            for s_idx in self.e_idx_to_s_indices.get(ei, ()):
                sv = float(raw_sent_sims[s_idx])
                if sv > 0.35:
                    val = esc * sv
                    for pi in self.s_idx_to_p_indices.get(s_idx, ()):
                        if val > p_sent_bonus[pi]:
                            p_sent_bonus[pi] = val

        used_sentences: Set[int] = set()
        visited_entities: Set[int] = set(activated.keys())
        expanded_parents: Set[int] = set()
        entity_acc_weights = np.zeros(self.num_entities, dtype=np.float32)
        for ei, (esc, _, _) in activated.items():
            entity_acc_weights[ei] = max(entity_acc_weights[ei], esc)

        top_k_base = cfg.top_k_sentence
        global_q_curr = q0.copy()

        iteration = 1
        while raw_frontier and iteration < cfg.max_iterations:
            if not use_ortho_entity_residual:
                fallback_hop_sims = (
                    raw_sent_sims
                    if iteration == 1
                    else np.dot(self.sentence_embeddings, global_q_curr).astype(np.float32)
                )
            else:
                fallback_hop_sims = raw_sent_sims

            next_raw_frontier: Dict[int, float] = {}
            next_temp_frontier: Dict[int, float] = {}
            next_frontier_q: Dict[int, np.ndarray] = {}
            next_frontier_branch: Dict[int, int] = {}
            matched_sent_vecs_global: List[np.ndarray] = []

            for e_idx, e_raw_sc in raw_frontier.items():
                e_temp_sc = temp_frontier.get(e_idx, e_raw_sc)
                active_parent_sc = e_temp_sc if use_tempered_frontier_shift else e_raw_sc
                if active_parent_sc < cfg.iteration_threshold:
                    continue

                cand_s = [si for si in self.e_idx_to_s_indices.get(e_idx, ()) if si not in used_sentences]
                if not cand_s:
                    continue

                q_branch = frontier_q.get(e_idx, q0)
                if use_ortho_entity_residual:
                    # Project out current entity's semantic direction from branch query vector!
                    e_vec = self.entity_embeddings[e_idx]
                    proj_e = float(np.dot(q_branch, e_vec))
                    if proj_e > 0:
                        q_perp = q_branch - ortho_entity_alpha * proj_e * e_vec
                        qp_norm = float(np.linalg.norm(q_perp))
                        q_perp = (q_perp / qp_norm) if qp_norm > 1e-6 else q_branch
                    else:
                        q_perp = q_branch

                    cand_embs = self.sentence_embeddings[cand_s]
                    ortho_sims = np.dot(cand_embs, q_perp).astype(np.float32)
                    raw_local = raw_sent_sims[cand_s]
                    eval_sims = 0.45 * raw_local + 0.55 * ortho_sims

                    # Small tie-breaker favoring sentences that introduce a specific unvisited entity
                    rank_sims = eval_sims.copy()
                    if use_idf_hub_gate:
                        for loc_i, s_id in enumerate(cand_s):
                            best_g = 0.0
                            for ne in self.s_idx_to_e_indices.get(s_id, ()):
                                if ne not in visited_entities and not self.is_temporal_num[ne]:
                                    g = float(active_gate_arr[ne])
                                    if g > best_g:
                                        best_g = g
                            if best_g >= 0.55:
                                rank_sims[loc_i] += 0.025 * best_g
                else:
                    q_perp = q_branch
                    eval_sims = fallback_hop_sims[cand_s]
                    rank_sims = eval_sims

                order = np.argsort(rank_sims)[::-1]
                top1_rank_sim = float(rank_sims[order[0]]) if len(order) > 0 else 0.0

                chosen_pos: List[Tuple[int, bool]] = []
                bridge_picked = 0
                near_tie_added = 0
                for pos in order:
                    s_idx = cand_s[pos]
                    s_val = float(eval_sims[pos])
                    r_val = float(rank_sims[pos])
                    ents_in_s = self.s_idx_to_e_indices.get(s_idx, ())
                    if use_idf_hub_gate:
                        has_new_ent = any(
                            (nxt not in visited_entities and not self.is_temporal_num[nxt] and active_gate_arr[nxt] >= 0.50)
                            for nxt in ents_in_s
                        )
                    else:
                        has_new_ent = any(nxt not in visited_entities for nxt in ents_in_s)

                    if len(chosen_pos) < top_k_base:
                        chosen_pos.append((pos, False))
                        if has_new_ent:
                            bridge_picked += 1
                    elif has_new_ent:
                        if bridge_picked == 0 and s_val >= 0.34:
                            chosen_pos.append((pos, True))
                            bridge_picked += 1
                        elif near_tie_added == 0 and top_k_base == 1 and r_val >= max(0.45, top1_rank_sim - 0.06):
                            chosen_pos.append((pos, False))
                            bridge_picked += 1
                            near_tie_added += 1

                    if len(chosen_pos) >= top_k_base and bridge_picked >= 1 and (
                        top_k_base > 1 or near_tie_added >= 1 or r_val < top1_rank_sim - 0.06
                    ):
                        break

                parent_branch = frontier_branch.get(e_idx, -1)

                for rank_i, (pos, is_rescue) in enumerate(chosen_pos):
                    s_idx = cand_s[pos]
                    s_sim = float(eval_sims[pos])
                    if s_sim <= 0:
                        continue
                    used_sentences.add(s_idx)
                    s_vec = self.sentence_embeddings[s_idx]
                    matched_sent_vecs_global.append(s_vec)

                    rank_factor = 1.0 if rank_i < top_k_base else 0.90
                    eff_thresh = cfg.iteration_threshold * (0.90 if is_rescue else 1.0)
                    raw_prop = e_raw_sc * s_sim * rank_factor

                    # Branch-local residual query update along this specific sentence bridge
                    if use_ortho_entity_residual and sent_residual_alpha > 0:
                        proj_s = float(np.dot(q_perp, s_vec))
                        if proj_s > 0:
                            q_next = q_perp - sent_residual_alpha * proj_s * s_vec
                            qn_norm = float(np.linalg.norm(q_next))
                            q_next = (q_next / qn_norm) if qn_norm > 1e-6 else q_perp
                        else:
                            q_next = q_perp
                        if ortho_q0_anchor_weight > 0.0:
                            q_mix = (1.0 - ortho_q0_anchor_weight) * q_next + ortho_q0_anchor_weight * q0
                            qm_norm = float(np.linalg.norm(q_mix))
                            if qm_norm > 1e-6:
                                q_next = q_mix / qm_norm
                    else:
                        q_next = q_perp

                    for nxt_e in self.s_idx_to_e_indices.get(s_idx, ()):
                        if nxt_e == e_idx:
                            continue

                        g_nxt = float(active_gate_arr[nxt_e]) if use_idf_hub_gate else 1.0
                        gate_mult = (0.30 + 0.70 * g_nxt) if use_idf_hub_gate else 1.0

                        if use_tempered_frontier_shift:
                            # Tempered path propagation: prevents 3-4 hop chains from exponential collapse
                            # while keeping a strict per-hop cosine floor (0.28) against low-similarity noise.
                            temp_prop = (
                                (e_temp_sc ** 0.82)
                                * (s_sim ** 0.72)
                                * rank_factor
                                * gate_mult
                            )
                            passes_raw = (raw_prop * gate_mult) >= eff_thresh
                            passes_tempered = (
                                iteration >= 2
                                and s_sim >= max(0.28, eff_thresh)
                                and g_nxt >= 0.55
                                and temp_prop >= max(0.22, eff_thresh)
                            )
                            if not (passes_raw or passes_tempered):
                                continue
                            store_sc = max(raw_prop * gate_mult, temp_prop)
                        else:
                            adj_raw = raw_prop * gate_mult
                            if adj_raw < eff_thresh:
                                continue
                            temp_prop = adj_raw
                            store_sc = adj_raw

                        entity_acc_weights[nxt_e] += store_sc
                        nxt_tier = iteration + 1

                        if g_nxt >= 0.55 and nxt_e not in seed_set and s_sim >= 0.32:
                            expanded_parents.add(e_idx)

                        old = activated.get(nxt_e)
                        if old is None:
                            activated[nxt_e] = (store_sc, nxt_tier, parent_branch)
                        else:
                            best_b = old[2] if old[0] >= store_sc else parent_branch
                            activated[nxt_e] = (max(old[0], store_sc), min(old[1], nxt_tier), best_b)

                        if nxt_e not in seed_set:
                            prev_t = next_temp_frontier.get(nxt_e, 0.0)
                            if temp_prop > prev_t:
                                next_temp_frontier[nxt_e] = temp_prop
                                next_raw_frontier[nxt_e] = max(next_raw_frontier.get(nxt_e, 0.0), raw_prop)
                                next_frontier_q[nxt_e] = q_next
                                next_frontier_branch[nxt_e] = parent_branch

            visited_entities.update(next_temp_frontier.keys())

            # Update sentence-evidence passage grounding for newly discovered frontier entities
            for ne_idx, n_sc in next_temp_frontier.items():
                denom_s = (1.0 + tier_decay_rate * iteration) if use_tempered_frontier_shift else float(iteration + 1)
                for s_idx in self.e_idx_to_s_indices.get(ne_idx, ()):
                    sv = float(raw_sent_sims[s_idx])
                    if sv > 0.35:
                        val = (n_sc / denom_s) * sv
                        for pi in self.s_idx_to_p_indices.get(s_idx, ()):
                            if val > p_sent_bonus[pi]:
                                p_sent_bonus[pi] = val

            # Global fallback residual update only when per-entity orthogonal residual is disabled
            if (not use_ortho_entity_residual) and sent_residual_alpha > 0 and matched_sent_vecs_global and next_raw_frontier:
                mean_s = np.mean(np.stack(matched_sent_vecs_global, axis=0), axis=0)
                sn = float(np.linalg.norm(mean_s))
                if sn > 1e-6:
                    u_dir = mean_s / sn
                    proj = float(np.dot(global_q_curr, u_dir))
                    if proj > 0:
                        q_res = global_q_curr - sent_residual_alpha * proj * u_dir
                        rn = float(np.linalg.norm(q_res))
                        if rn > 1e-6:
                            global_q_curr = q_res / rn

            raw_frontier = next_raw_frontier
            temp_frontier = next_temp_frontier
            frontier_q = next_frontier_q
            frontier_branch = next_frontier_branch
            iteration += 1

        # 2. Build Frontier-Shifted Entity Reset (reset_e) & Branch-Balanced Passage Reset (reset_p)
        reset_e = np.zeros(self.num_entities, dtype=np.float32)
        use_branch_balance = use_tempered_frontier_shift and specific_branch_count >= 2
        branch_bonuses = (
            [np.zeros(self.num_passages, dtype=np.float64) for _ in range(specific_branch_count)]
            if use_branch_balance
            else None
        )
        unbranched_bonus = np.zeros(self.num_passages, dtype=np.float64)

        for ei, (escore, tier, b_id) in activated.items():
            g_e = float(active_gate_arr[ei]) if use_idf_hub_gate else 1.0
            # Keep full weight if this happen to be the sole seed in the query
            if ei in seed_set and len(seed_set) == 1:
                idf_mult = 1.0
            else:
                idf_mult = (0.25 + 0.75 * g_e) if use_idf_hub_gate else 1.0

            if use_tempered_frontier_shift:
                denom = 1.0 + tier_decay_rate * max(0, tier - 1)
                if ei in expanded_parents:
                    role_mult = stepping_stone_keep
                elif tier >= 2 and g_e >= 0.55:
                    role_mult = frontier_boost
                else:
                    role_mult = 1.0
            else:
                denom = float(max(1, tier))
                role_mult = 1.0

            eff_e_weight = float(entity_acc_weights[ei]) * role_mult * idf_mult
            reset_e[ei] = eff_e_weight

            occ = self.get_entity_passage_occurrences(ei, substr_occ_cache)
            nz = np.nonzero(occ)[0]
            if nz.size > 0:
                contrib = (escore * role_mult * idf_mult / denom) * np.log1p(occ[nz])
                if use_branch_balance and 0 <= b_id < specific_branch_count:
                    branch_bonuses[b_id][nz] += contrib
                else:
                    unbranched_bonus[nz] += contrib

        if use_branch_balance and branch_bonuses:
            peaks = [float(bb.max()) for bb in branch_bonuses]
            max_peak = max(peaks, default=0.0)
            total_bonus = unbranched_bonus.copy()
            for bb, pk in zip(branch_bonuses, peaks):
                if pk > 1e-6 and max_peak > pk:
                    scale_b = min(2.0, math.sqrt(max_peak / pk))
                    total_bonus += scale_b * bb
                else:
                    total_bonus += bb
        else:
            total_bonus = unbranched_bonus

        p_ratio = float(cfg.passage_ratio)
        p_node_w = float(cfg.passage_node_weight)
        reset_p = (
            p_ratio * dpr_norm_q
            + np.log1p(total_bonus)
            + sent_p_weight * p_sent_bonus
        ) * p_node_w

        return reset_e.astype(np.float32), reset_p.astype(np.float32)

    def run_batched_contextual_ppr_gpu(
        self,
        q_embs: np.ndarray,
        reset_e_batch: np.ndarray,
        reset_p_batch: np.ndarray,
        ee_scale_ratio: float = 0.45,
        sent_sim_threshold: float = 0.32,
        sent_sim_power: float = 3.0,
        num_ppr_iters: int = 30,
        query_batch_size: int = 64,
        use_idf_conductance: bool = False,
        diffusion_mode: str = "ppr",
        heat_t: float = 3.5,
        heat_mix: float = 0.40,
        return_multi_modes: Optional[List[str]] = None,
    ) -> Union[
        Tuple[List[List[int]], List[List[float]]],
        Dict[str, Tuple[List[List[int]], List[List[float]]]],
    ]:
        """
        Executes exact Graph Diffusion on G(q) in batches of queries on GPU.
        Supports 3 exact column-stochastic walk kernels accumulated in a SINGLE M-step pass:
          - "ppr":        Geometric Personalized PageRank (1 - alpha) * sum_m alpha^m W^m r0
          - "heat":       Chung's Heat Kernel PageRank exp(-t) * sum_m (t^m / m!) W^m r0
          - "multiscale": (1 - heat_mix) * pi_ppr + heat_mix * pi_heat (local anchor + far wave)
        When `return_multi_modes` is provided (e.g. ["ppr", "heat", "multiscale"]), returns a dict
        mapping each mode name to `(top_indices, top_scores)` in one GPU pass!
        """
        damping = float(self.rag.config.damping)
        top_k = int(self.rag.config.retrieval_top_k)

        active_A_ep = self.A_ep_idf if use_idf_conductance else self.A_ep
        active_A_pe = self.A_pe_idf if use_idf_conductance else self.A_pe
        active_deg_ep_t = self.deg_ep_idf_t if use_idf_conductance else self.deg_ep_t
        active_deg_p_t = self.deg_p_idf_t if use_idf_conductance else self.deg_p_t
        base_med_deg = self.median_deg_ep_idf if use_idf_conductance else self.median_deg_ep
        kappa_ee = float(ee_scale_ratio * base_med_deg) if ee_scale_ratio > 0 else 0.0

        modes_to_compute = list(return_multi_modes) if return_multi_modes else [diffusion_mode]

        # Precompute exact step weights w[m] for m = 0..M (each sums strictly to 1.0)
        M = int(num_ppr_iters)
        w_ppr = [(1.0 - damping) * (damping ** m) for m in range(M)] + [damping ** M]
        exp_neg_t = math.exp(-float(heat_t))
        w_heat_prefix = [exp_neg_t * (float(heat_t) ** m) / math.factorial(m) for m in range(M)]
        w_heat = w_heat_prefix + [max(0.0, 1.0 - sum(w_heat_prefix))]
        w_multi = [(1.0 - heat_mix) * wp + heat_mix * wh for wp, wh in zip(w_ppr, w_heat)]

        mode_weights: Dict[str, List[float]] = {}
        for md in modes_to_compute:
            if md == "ppr":
                mode_weights[md] = w_ppr
            elif md == "heat":
                mode_weights[md] = w_heat
            elif md == "multiscale":
                mode_weights[md] = w_multi
            else:
                raise ValueError(f"Unknown diffusion_mode: {md}")

        num_q = q_embs.shape[0]
        multi_out: Dict[str, Tuple[List[List[int]], List[List[float]]]] = {
            md: ([], []) for md in modes_to_compute
        }

        with torch.no_grad():
            for b0 in range(0, num_q, query_batch_size):
                b1 = min(num_q, b0 + query_batch_size)
                bsz = b1 - b0

                re_t = torch.from_numpy(np.ascontiguousarray(reset_e_batch[b0:b1].T)).to(self.device, dtype=torch.float32)
                rp_t = torch.from_numpy(np.ascontiguousarray(reset_p_batch[b0:b1].T)).to(self.device, dtype=torch.float32)
                re_t = torch.clamp(re_t, min=0.0)
                rp_t = torch.clamp(rp_t, min=0.0)

                tot_r = re_t.sum(dim=0, keepdim=True) + rp_t.sum(dim=0, keepdim=True)
                zero_r_mask = tot_r <= 1e-12
                tot_r_safe = torch.where(zero_r_mask, torch.ones_like(tot_r), tot_r)
                re_norm = re_t / tot_r_safe
                rp_norm = rp_t / tot_r_safe

                if kappa_ee > 0 and self.num_contextual_multi_entity_sentences > 0:
                    q_t = torch.from_numpy(q_embs[b0:b1]).to(self.device, dtype=torch.float32)
                    s_sims = torch.matmul(self.sentence_embeddings_t, q_t.T)
                    r_multi = torch.where(
                        s_sims >= sent_sim_threshold,
                        torch.pow(torch.clamp(s_sims, min=0.0), sent_sim_power),
                        torch.zeros_like(s_sims),
                    ) * self.sent_multi_mask_t.unsqueeze(1)

                    w_s = r_multi * self.sent_inv_clique_t.unsqueeze(1)
                    if use_idf_conductance:
                        # Symmetric IDF-modulated A_EE(q): [A_EE]_{ij} = kappa * sqrt(g_i g_j) * sum_k w_{s,k}
                        g_col = self.entity_gate_t.unsqueeze(1).contiguous()
                        gs_col = self.entity_gate_sqrt_t.unsqueeze(1).contiguous()
                        bt_gs = torch.sparse.mm(self.BT_se, gs_col)  # (N_S, 1)
                        bw_diag = torch.sparse.mm(self.B_es, w_s)  # (N_E, B)
                        deg_ee = kappa_ee * torch.clamp(
                            gs_col * torch.sparse.mm(self.B_es, (w_s * bt_gs).contiguous()) - g_col * bw_diag,
                            min=0.0,
                        )
                        diag_ee = kappa_ee * g_col * bw_diag
                    else:
                        deg_ee = kappa_ee * torch.sparse.mm(self.B_es, r_multi)
                        diag_ee = kappa_ee * torch.sparse.mm(self.B_es, w_s)
                    deg_e_tot = active_deg_ep_t.unsqueeze(1) + deg_ee
                else:
                    w_s = None
                    diag_ee = None
                    deg_e_tot = active_deg_ep_t.unsqueeze(1).expand(self.num_entities, bsz)

                deg_p_tot = active_deg_p_t.unsqueeze(1).expand(self.num_passages, bsz)

                dangling_e = deg_e_tot <= 1e-12
                dangling_p = deg_p_tot <= 1e-12
                dangling_e_f = dangling_e.float()
                dangling_p_f = dangling_p.float()
                deg_e_safe = torch.where(dangling_e, torch.ones_like(deg_e_tot), deg_e_tot)
                deg_p_safe = torch.where(dangling_p, torch.ones_like(deg_p_tot), deg_p_tot)

                x_e = re_norm.clone()
                x_p = rp_norm.clone()

                acc_p: Dict[str, torch.Tensor] = {
                    md: (mode_weights[md][0] * x_p) for md in modes_to_compute
                }

                for step_m in range(1, M + 1):
                    dangling_mass = (
                        (x_e * dangling_e_f).sum(dim=0, keepdim=True)
                        + (x_p * dangling_p_f).sum(dim=0, keepdim=True)
                    )
                    tilde_e = torch.where(dangling_e, torch.zeros_like(x_e), x_e / deg_e_safe)
                    tilde_p = torch.where(dangling_p, torch.zeros_like(x_p), x_p / deg_p_safe)

                    flow_e_from_p = torch.sparse.mm(active_A_ep, tilde_p)
                    if w_s is not None:
                        if use_idf_conductance:
                            gs_col = self.entity_gate_sqrt_t.unsqueeze(1)
                            s_agg = (w_s * torch.sparse.mm(self.BT_se, (gs_col * tilde_e).contiguous())).contiguous()
                            flow_e_from_e = kappa_ee * gs_col * torch.sparse.mm(self.B_es, s_agg) - diag_ee * tilde_e
                        else:
                            s_agg = w_s * torch.sparse.mm(self.BT_se, tilde_e)
                            flow_e_from_e = kappa_ee * torch.sparse.mm(self.B_es, s_agg) - diag_ee * tilde_e
                        next_e = dangling_mass * re_norm + flow_e_from_p + flow_e_from_e
                    else:
                        next_e = dangling_mass * re_norm + flow_e_from_p

                    flow_p = torch.sparse.mm(active_A_pe, tilde_e) + torch.sparse.mm(self.A_pp, tilde_p)
                    next_p = dangling_mass * rp_norm + flow_p

                    x_e, x_p = next_e, next_p
                    for md in modes_to_compute:
                        wm = mode_weights[md][step_m]
                        if wm > 0.0:
                            acc_p[md] = acc_p[md] + wm * x_p

                k_eff = min(top_k, self.num_passages)
                for md in modes_to_compute:
                    p_T = acc_p[md].T
                    top_vals, top_idxs = torch.topk(p_T, k=k_eff, dim=1, largest=True, sorted=True)
                    multi_out[md][0].extend(top_idxs.cpu().tolist())
                    multi_out[md][1].extend(top_vals.cpu().tolist())

        if return_multi_modes:
            return multi_out
        return multi_out[diffusion_mode]
