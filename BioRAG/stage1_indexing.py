"""Stage 1: Indexing (passage/sentence embeddings, sparse BM25, entity-passage graph, and dataset loaders)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .types import (
    _PAREN_DISAMBIG_RE,
    Passage,
    QAExample,
    canonical_passage_hash,
    extract_passage_entities,
    normalize_answer,
    split_passage_sentences,
    tokenize_bm25,
)

class GraphPassageIndexer:
    """
    GPU-vectorized corpus index combining:
      1. Dense passage embeddings and per-sentence embeddings (for sentence MaxSim).
      2. Sparse Okapi BM25 document-term matrix.
      3. IDF-weighted bipartite Entity <-> Passage transition matrices (`W_ep_t`, `W_pe_t`)
         for Personalized PageRank graph diffusion.
    """

    def __init__(self, device: torch.device, mode: str = "graph"):
        assert mode in {"flat", "graph"}
        self.device = device
        self.mode = mode
        self.passages: List[Passage] = []
        self.doc_id_to_idx: Dict[str, int] = {}
        self.doc_embs_np: Optional[np.ndarray] = None
        self.doc_embs_t: Optional[torch.Tensor] = None

        # Sentence-level embeddings and passage-to-sentence span index
        self.sent_embs_np: Optional[np.ndarray] = None        # (num_sents, dim) float16 on CPU
        self.sent_embs_t: Optional[torch.Tensor] = None       # (num_sents, dim) float16 on device
        self.sent_doc_idx_t: Optional[torch.Tensor] = None    # (num_sents,) int64 passage index per sentence
        self.doc_sent_spans: List[Tuple[int, int]] = []
        self.sent_entities: List[List[str]] = []

        # Sparse Okapi BM25 structures
        self.vocab: Dict[str, int] = {}
        self.token_idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.bm25_doc_term_t: Optional[torch.Tensor] = None

        # Sparse bipartite Entity <-> Passage graph structures
        self.ent_to_idx: Dict[str, int] = {}
        self.idx_to_ent: List[str] = []
        self.ent_idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.doc_title_ents: List[List[str]] = []
        self.doc_body_ents: List[List[str]] = []
        self.ent_to_title_docs: Dict[str, List[int]] = defaultdict(list)
        self.W_ep_t: Optional[torch.Tensor] = None            # Passage -> Entity transition matrix
        self.W_pe_t: Optional[torch.Tensor] = None            # Entity -> Passage transition matrix

    def index_passages(
        self,
        passages: List[Passage],
        precomputed_doc_embs: np.ndarray,
        precomputed_sent_embs_fp16: Optional[np.ndarray] = None,
        doc_sent_spans: Optional[List[Tuple[int, int]]] = None,
        sent_entities: Optional[List[List[str]]] = None,
    ) -> None:
        """Build dense, sentence-level, sparse BM25, and bipartite entity-passage graph indices."""
        self.passages = passages
        self.doc_id_to_idx = {passage.doc_id: idx for idx, passage in enumerate(passages)}
        self.doc_embs_np = precomputed_doc_embs
        num_docs = len(passages)
        self.doc_embs_t = torch.from_numpy(precomputed_doc_embs).to(self.device, dtype=torch.float32)

        # Store sentence embeddings and their parent passage indices if provided
        if precomputed_sent_embs_fp16 is not None and doc_sent_spans is not None and sent_entities is not None:
            self.sent_embs_np = precomputed_sent_embs_fp16
            self.doc_sent_spans = doc_sent_spans
            self.sent_entities = sent_entities
            self.sent_embs_t = torch.from_numpy(precomputed_sent_embs_fp16).to(self.device, dtype=torch.float16)
            sent_parent_doc_ids = np.empty(len(precomputed_sent_embs_fp16), dtype=np.int64)
            for doc_idx, (start_sent, end_sent) in enumerate(doc_sent_spans):
                sent_parent_doc_ids[start_sent:end_sent] = doc_idx
            self.sent_doc_idx_t = torch.from_numpy(sent_parent_doc_ids).to(self.device, dtype=torch.long)
        else:
            self.sent_embs_np = None
            self.sent_embs_t = None
            self.sent_doc_idx_t = None
            self.doc_sent_spans = []
            self.sent_entities = []

        # 1. Build Okapi BM25 sparse document-term matrix (title weighted 2x via repetition)
        bm25_k1, bm25_b = 1.5, 0.75
        doc_token_lists: List[List[str]] = []
        term_doc_freq: Counter = Counter()
        total_token_count = 0
        for passage in passages:
            tokens = tokenize_bm25(f"{passage.title} {passage.title} {passage.text}")
            doc_token_lists.append(tokens)
            total_token_count += len(tokens)
            for unique_token in set(tokens):
                term_doc_freq[unique_token] += 1

        avg_doc_len = max(1.0, total_token_count / max(1, num_docs))
        self.vocab = {token: idx for idx, (token, doc_freq) in enumerate(term_doc_freq.items()) if doc_freq >= 1}
        vocab_size = len(self.vocab)
        idf_array = np.zeros(vocab_size, dtype=np.float32)
        for token, term_idx in self.vocab.items():
            doc_freq = term_doc_freq[token]
            idf_array[term_idx] = max(0.05, math.log((num_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0))
        self.token_idf = idf_array

        bm25_rows, bm25_cols, bm25_vals = [], [], []
        for doc_idx, tokens in enumerate(doc_token_lists):
            doc_len = len(tokens)
            length_norm = bm25_k1 * (1.0 - bm25_b + bm25_b * (doc_len / avg_doc_len))
            term_counts = Counter(tokens)
            for token, term_freq in term_counts.items():
                term_idx = self.vocab.get(token)
                if term_idx is not None:
                    saturated_tf = (term_freq * (bm25_k1 + 1.0)) / (term_freq + length_norm)
                    bm25_rows.append(doc_idx)
                    bm25_cols.append(term_idx)
                    bm25_vals.append(float(idf_array[term_idx] * saturated_tf))

        if bm25_rows:
            self.bm25_doc_term_t = torch.sparse_coo_tensor(
                torch.tensor([bm25_rows, bm25_cols], dtype=torch.long, device=self.device),
                torch.tensor(bm25_vals, dtype=torch.float32, device=self.device),
                (num_docs, vocab_size),
                device=self.device,
            ).coalesce()
        else:
            self.bm25_doc_term_t = None

        # 2. Build IDF-weighted bipartite Entity <-> Passage transition matrices
        self.doc_title_ents = []
        self.doc_body_ents = []
        self.ent_to_title_docs = defaultdict(list)
        entity_doc_freq: Counter = Counter()

        for doc_idx, passage in enumerate(passages):
            title_entities, body_entities = extract_passage_entities(passage.title, passage.text)
            self.doc_title_ents.append(title_entities)
            self.doc_body_ents.append(body_entities)
            for title_ent in title_entities:
                self.ent_to_title_docs[title_ent].append(doc_idx)
            for entity in set(title_entities) | set(body_entities):
                entity_doc_freq[entity] += 1

        # Filter out singleton entities (df < 2) and overly generic hub entities (df > max_hub_df)
        max_hub_df = max(80, int(0.035 * num_docs))
        valid_entities = [entity for entity, doc_freq in entity_doc_freq.items() if 2 <= doc_freq <= max_hub_df]
        self.ent_to_idx = {entity: idx for idx, entity in enumerate(valid_entities)}
        self.idx_to_ent = valid_entities
        num_entities = len(valid_entities)

        log_num_docs = math.log(max(2.0, num_docs + 1.0))
        entity_idf_array = np.zeros(num_entities, dtype=np.float32)
        for entity, ent_idx in self.ent_to_idx.items():
            entity_idf_array[ent_idx] = (math.log((num_docs + 1.0) / (entity_doc_freq[entity] + 0.5)) / log_num_docs) ** 1.35
        self.ent_idf = entity_idf_array

        if self.mode == "graph" and num_entities > 0:
            p2e_ent_rows, p2e_doc_cols, p2e_weights = [], [], []
            e2p_doc_rows, e2p_ent_cols, e2p_weights = [], [], []
            doc_outgoing_weight_sum = np.zeros(num_docs, dtype=np.float32)
            ent_outgoing_weight_sum = np.zeros(num_entities, dtype=np.float32)

            raw_edges: List[Tuple[int, int, float, float]] = []
            for doc_idx in range(num_docs):
                title_set = set(self.doc_title_ents[doc_idx])
                body_set = set(self.doc_body_ents[doc_idx])
                for entity in (title_set | body_set):
                    ent_idx = self.ent_to_idx.get(entity)
                    if ent_idx is None:
                        continue
                    idf_weight = float(entity_idf_array[ent_idx])
                    # Favor transitions into passages where the entity is the article title
                    weight_p2e = idf_weight * (1.35 if entity in title_set else 1.0)
                    weight_e2p = idf_weight * (2.80 if entity in title_set else 0.75)
                    raw_edges.append((doc_idx, ent_idx, weight_p2e, weight_e2p))
                    doc_outgoing_weight_sum[doc_idx] += weight_p2e
                    ent_outgoing_weight_sum[ent_idx] += weight_e2p

            for doc_idx, ent_idx, weight_p2e, weight_e2p in raw_edges:
                if doc_outgoing_weight_sum[doc_idx] > 0:
                    p2e_ent_rows.append(ent_idx)
                    p2e_doc_cols.append(doc_idx)
                    p2e_weights.append(weight_p2e / doc_outgoing_weight_sum[doc_idx])
                if ent_outgoing_weight_sum[ent_idx] > 0:
                    e2p_doc_rows.append(doc_idx)
                    e2p_ent_cols.append(ent_idx)
                    e2p_weights.append(weight_e2p / ent_outgoing_weight_sum[ent_idx])

            self.W_ep_t = torch.sparse_coo_tensor(
                torch.tensor([p2e_ent_rows, p2e_doc_cols], dtype=torch.long, device=self.device),
                torch.tensor(p2e_weights, dtype=torch.float32, device=self.device),
                (num_entities, num_docs),
                device=self.device,
            ).coalesce()
            self.W_pe_t = torch.sparse_coo_tensor(
                torch.tensor([e2p_doc_rows, e2p_ent_cols], dtype=torch.long, device=self.device),
                torch.tensor(e2p_weights, dtype=torch.float32, device=self.device),
                (num_docs, num_entities),
                device=self.device,
            ).coalesce()
        else:
            self.W_ep_t = None
            self.W_pe_t = None

    def compute_bm25_batch(self, lexical_queries: List[str]) -> torch.Tensor:
        """Compute saturated normalized BM25 scores of shape `(num_docs, batch_size)`."""
        num_docs = len(self.passages)
        batch_size = len(lexical_queries)
        if self.bm25_doc_term_t is None or batch_size == 0:
            return torch.zeros((num_docs, batch_size), dtype=torch.float32, device=self.device)

        query_term_rows, query_batch_cols, query_term_weights = [], [], []
        query_idf_budgets = np.ones(batch_size, dtype=np.float32)
        for batch_idx, lexical_query in enumerate(lexical_queries):
            query_term_counts = Counter(tokenize_bm25(lexical_query))
            idf_sum = 0.0
            for token, count in query_term_counts.items():
                term_idx = self.vocab.get(token)
                if term_idx is not None:
                    term_weight = min(2.0, 1.0 + 0.35 * (count - 1))
                    query_term_rows.append(term_idx)
                    query_batch_cols.append(batch_idx)
                    query_term_weights.append(term_weight)
                    idf_sum += float(self.token_idf[term_idx])
            query_idf_budgets[batch_idx] = max(4.0, 0.42 * idf_sum)

        if not query_term_rows:
            return torch.zeros((num_docs, batch_size), dtype=torch.float32, device=self.device)

        vocab_size = len(self.vocab)
        query_sparse = torch.sparse_coo_tensor(
            torch.tensor([query_term_rows, query_batch_cols], dtype=torch.long, device=self.device),
            torch.tensor(query_term_weights, dtype=torch.float32, device=self.device),
            (vocab_size, batch_size),
            device=self.device,
        ).coalesce()
        raw_bm25 = torch.sparse.mm(self.bm25_doc_term_t, query_sparse).to_dense()
        saturation_kappa = torch.from_numpy(query_idf_budgets).to(self.device).unsqueeze(0)
        return raw_bm25 / (raw_bm25 + saturation_kappa)

    def compute_dg_sentence_maxsim_batch(self, query_embs_t: torch.Tensor) -> torch.Tensor:
        """Compute per-passage maximum sentence cosine similarity of shape `(num_docs, batch_size)`."""
        num_docs = len(self.passages)
        batch_size = query_embs_t.shape[0]
        if self.sent_embs_t is None or self.sent_doc_idx_t is None:
            assert self.doc_embs_t is not None
            return torch.matmul(self.doc_embs_t, query_embs_t.T)

        sentence_sims = torch.matmul(self.sent_embs_t, query_embs_t.to(torch.float16).T).float()
        max_sent_per_doc = torch.full((num_docs, batch_size), -1.0, dtype=torch.float32, device=self.device)
        doc_index_expanded = self.sent_doc_idx_t.unsqueeze(1).expand(-1, batch_size)
        max_sent_per_doc.scatter_reduce_(0, doc_index_expanded, sentence_sims, reduce="amax", include_self=True)
        return max_sent_per_doc

    def search_gated_batch(
        self,
        clusterer: MacroContextClusterer,
        questions: List[str],
        contexts: List[ContextStateV2],
        gates: List[InhibitoryGateV2],
        cycle_idx: int,
        enable_context_gate: bool = True,
        enable_graph_ppr: bool = True,
        enable_ach_switch: bool = False,
        enable_dg_sentence: bool = False,
        enable_vip_disinhibition: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[bool]]:
        assert self.doc_embs_t is not None and clusterer.doc_gist_embs_t is not None and clusterer.doc_cluster_ids_t is not None
        bsz = len(gates)
        n_docs = len(self.passages)

        with torch.no_grad():
            q_dense_np = np.stack([g.active_dense_vec for g in gates], axis=0).astype(np.float32)
            q_t = torch.from_numpy(q_dense_np).to(self.device)
            q0_np = np.stack([c.query_vector for c in contexts], axis=0).astype(np.float32)
            q0_t = torch.from_numpy(q0_np).to(self.device)

            # 1. Hybrid dense passage + optional sentence MaxSim + sparse BM25 scoring
            dense_nd = torch.matmul(self.doc_embs_t, q_t.T)
            if enable_dg_sentence and self.sent_embs_t is not None:
                sent_maxsim_nd = self.compute_dg_sentence_maxsim_batch(q_t)
                sem_nd = 0.62 * dense_nd + 0.38 * sent_maxsim_nd
            else:
                sem_nd = dense_nd

            bm25_nd = self.compute_bm25_batch([g.lexical_query for g in gates])
            raw_nd = 0.70 * sem_nd + 0.30 * bm25_nd

            # Optional title-match boost for discovered bridge entities
            cued_mask_list: List[List[int]] = [[] for _ in range(bsz)]
            for bi, g in enumerate(gates):
                if g.bridge_entities:
                    for rank_e, bent in enumerate(g.bridge_entities[:6]):
                        decay_e = 0.15 / (1.0 + 0.30 * rank_e)
                        for d_idx in self.ent_to_title_docs.get(bent, ()):
                            raw_nd[d_idx, bi] += decay_e
                            cued_mask_list[bi].append(d_idx)

            # 2. Contextual topic-mismatch and lexical-only penalty gate
            if enable_context_gate:
                probs_np = np.stack([c.macro_cluster_probs for c in contexts], axis=0).astype(np.float32)
                probs_kb = torch.from_numpy(probs_np.T).to(self.device)
                doc_c_prob = probs_kb[clusterer.doc_cluster_ids_t]
                max_c_prob = probs_kb.max(dim=0, keepdim=True).values.clamp(min=1e-6)
                rel_c_prob = doc_c_prob / max_c_prob

                gist_align = torch.max(
                    torch.matmul(clusterer.doc_gist_embs_t, q0_t.T),
                    torch.matmul(clusterer.doc_gist_embs_t, q_t.T),
                )
                k_env = min(20, n_docs)
                top_gist_floor = torch.topk(gist_align, k=k_env, dim=0).values[-1:, :]
                gist_deficit = torch.clamp(top_gist_floor - gist_align, min=0.0)
                macro_deficit = torch.clamp(0.25 - rel_c_prob, min=0.0) / 0.25

                best_dense = torch.max(sem_nd, torch.matmul(self.doc_embs_t, q0_t.T))
                lex_excess = torch.clamp(bm25_nd - best_dense, min=0.0)

                lam_vec = torch.tensor(
                    [g.suppression_weight for g in gates], dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                penalty_nd = lam_vec * (
                    0.60 * gist_deficit * (0.40 + 0.60 * bm25_nd)
                    + 0.32 * lex_excess * (1.0 - 0.75 * rel_c_prob)
                    + 0.08 * macro_deficit * bm25_nd
                )

                for bi, g in enumerate(gates):
                    if g.trap_doc_indices:
                        trap_vecs = self.doc_embs_t[g.trap_doc_indices]
                        trap_sim = torch.matmul(self.doc_embs_t, trap_vecs.T).max(dim=1).values
                        trap_pen = 0.25 * g.suppression_weight * torch.clamp(trap_sim - 0.78, min=0.0) / 0.22
                        penalty_nd[:, bi] = penalty_nd[:, bi] + trap_pen
                    # Reduce penalty by 80% for passages whose title matches a cued bridge entity
                    if enable_vip_disinhibition and cued_mask_list[bi]:
                        penalty_nd[cued_mask_list[bi], bi] *= 0.20
            else:
                penalty_nd = torch.zeros_like(raw_nd)

            flat_net_nd = raw_nd - penalty_nd

            # 3. 6-step Personalized PageRank over the Entity <-> Passage bipartite graph
            verified_direct_comp = [False] * bsz
            if enable_graph_ppr and self.mode == "graph" and self.W_ep_t is not None and self.W_pe_t is not None:
                cond_mask = torch.exp(-4.0 * penalty_nd)
                k_seed = min(32, n_docs)
                top_vals, _ = torch.topk(flat_net_nd, k=k_seed, dim=0)
                floor_vals = top_vals[-1:, :]
                seed_p = (torch.clamp(flat_net_nd - floor_vals, min=0.0) ** 1.35) * cond_mask
                seed_sum = seed_p.sum(dim=0, keepdim=True).clamp(min=1e-8)
                seed_norm = seed_p / seed_sum

                pagerank_scores = seed_norm.clone()
                alpha = 0.65
                last_dangling = torch.zeros((1, bsz), dtype=torch.float32, device=self.device)
                for _ in range(6):
                    entity_scores = torch.sparse.mm(self.W_ep_t, (pagerank_scores * cond_mask).contiguous())
                    passage_flow = cond_mask * torch.sparse.mm(self.W_pe_t, entity_scores.contiguous())
                    flow_sum = passage_flow.sum(dim=0, keepdim=True)
                    last_dangling = torch.clamp(1.0 - flow_sum, min=0.0)
                    pagerank_scores = ((1.0 - alpha) + alpha * last_dangling) * seed_norm + alpha * passage_flow

                zero_hop_base = ((1.0 - alpha) + alpha * last_dangling) * seed_norm
                assoc_flow = torch.clamp(pagerank_scores - zero_hop_base, min=0.0)
                assoc_max = assoc_flow.max(dim=0, keepdim=True).values.clamp(min=1e-8)
                assoc_scaled = assoc_flow / assoc_max
                graph_net_nd = 0.82 * flat_net_nd + 0.18 * assoc_scaled

                if enable_ach_switch and cycle_idx == 1:
                    # Reduce graph diffusion weight on direct two-entity comparison questions
                    top5_flat_idx = torch.topk(flat_net_nd, k=min(5, n_docs), dim=0).indices.cpu().numpy()
                    net_nd = graph_net_nd.clone()
                    for bi, (q_str, ctx) in enumerate(zip(questions, contexts)):
                        if ctx.reasoning_regime == "direct_comparison":
                            q_norm = normalize_answer(q_str)
                            matched_titles: Set[str] = set()
                            for d_i in top5_flat_idx[:, bi]:
                                tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.passages[int(d_i)].title))
                                if len(tb) >= 3 and tb in q_norm:
                                    matched_titles.add(tb)
                            if len(matched_titles) >= 2:
                                verified_direct_comp[bi] = True
                                net_nd[:, bi] = 0.96 * flat_net_nd[:, bi] + 0.04 * assoc_scaled[:, bi]
                            else:
                                ctx.reasoning_regime = "single_bridge"
                else:
                    net_nd = graph_net_nd
            else:
                net_nd = flat_net_nd

            return (
                raw_nd.T.cpu().numpy(),
                penalty_nd.T.cpu().numpy(),
                net_nd.T.cpu().numpy(),
                verified_direct_comp,
            )

def _register_passage(registry: Dict[str, Passage], title: str, text: str, env_id: str, qid: str) -> Passage:
    cid = canonical_passage_hash(title, text)
    existing = registry.get(cid)
    if existing is not None:
        existing.valid_envs.add(env_id)
        return existing
    p = Passage(doc_id=cid, title=title.strip(), text=text.strip(), env_id=env_id, valid_envs={env_id}, source_qid=qid)
    registry[cid] = p
    return p


def load_hotpotqa_subset(registry: Dict[str, Passage], max_samples: int = 1000, seed: int = 42) -> Tuple[List[QAExample], List[Passage]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    pq_path = hf_hub_download("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet", repo_type="dataset", local_dir="/tmp/hf_bio_rag")
    df = pd.read_parquet(pq_path)
    by_type: Dict[str, List[Any]] = defaultdict(list)
    for _, row in df.iterrows():
        by_type[str(row.get("type", "bridge"))].append(row)

    selected = []
    per_stratum = max(1, max_samples // max(1, len(by_type)))
    for _, rows in sorted(by_type.items()):
        rng.shuffle(rows)
        selected.extend(rows[:per_stratum])
    if len(selected) < max_samples:
        used_ids = {str(r["id"]) for r in selected}
        rem = [r for rows in by_type.values() for r in rows if str(r["id"]) not in used_ids]
        rng.shuffle(rem)
        selected.extend(rem[: max_samples - len(selected)])
    rng.shuffle(selected)
    selected = selected[:max_samples]

    ds_corpus_map: Dict[str, Passage] = {}
    examples: List[QAExample] = []
    for row in selected:
        qid = f"hotpot_{row['id']}"
        gold_titles = set(str(t) for t in row["supporting_facts"]["title"])
        gold_ids: Set[str] = set()
        cands: List[Passage] = []
        for title, sents in zip(list(row["context"]["title"]), list(row["context"]["sentences"])):
            t_str = str(title)
            txt = " ".join(str(s) for s in sents).strip()
            if not txt:
                continue
            p = _register_passage(registry, t_str, txt, "hotpotqa", qid)
            ds_corpus_map[p.doc_id] = p
            cands.append(p)
            if t_str in gold_titles:
                gold_ids.add(p.doc_id)
        examples.append(QAExample(qid=qid, dataset="HotpotQA", env_id="hotpotqa", question=str(row["question"]), answers=[str(row["answer"])], is_answerable=True, question_type=str(row.get("type", "bridge")), num_hops=2, gold_doc_ids=gold_ids, candidate_passages=cands))
    return examples, list(ds_corpus_map.values())


def load_2wiki_subset(registry: Dict[str, Passage], max_samples: int = 1000, seed: int = 42) -> Tuple[List[QAExample], List[Passage]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    pq_path = hf_hub_download("xanhho/2WikiMultihopQA", "dev.parquet", repo_type="dataset", local_dir="/tmp/hf_bio_rag")
    df = pd.read_parquet(pq_path)
    by_type: Dict[str, List[Any]] = defaultdict(list)
    for _, row in df.iterrows():
        by_type[str(row.get("type", "compositional"))].append(row)

    selected = []
    per_stratum = max(1, max_samples // max(1, len(by_type)))
    for _, rows in sorted(by_type.items()):
        rng.shuffle(rows)
        selected.extend(rows[:per_stratum])
    if len(selected) < max_samples:
        used_ids = {str(r["_id"]) for r in selected}
        rem = [r for rows in by_type.values() for r in rows if str(r["_id"]) not in used_ids]
        rng.shuffle(rem)
        selected.extend(rem[: max_samples - len(selected)])
    rng.shuffle(selected)
    selected = selected[:max_samples]

    ds_corpus_map: Dict[str, Passage] = {}
    examples: List[QAExample] = []
    for i, row in enumerate(selected):
        qid = f"2wiki_{row.get('_id', i)}"
        sf = json.loads(row["supporting_facts"]) if isinstance(row["supporting_facts"], str) else row["supporting_facts"]
        ctx = json.loads(row["context"]) if isinstance(row["context"], str) else row["context"]
        gold_titles = set(str(x[0]) for x in sf)
        gold_ids: Set[str] = set()
        cands: List[Passage] = []
        for pair in ctx:
            t_str = str(pair[0])
            sents = pair[1]
            txt = " ".join(str(s) for s in sents).strip() if isinstance(sents, list) else str(sents).strip()
            if not txt:
                continue
            p = _register_passage(registry, t_str, txt, "2wikimultihopqa", qid)
            ds_corpus_map[p.doc_id] = p
            cands.append(p)
            if t_str in gold_titles:
                gold_ids.add(p.doc_id)
        qtype = str(row.get("type", "compositional"))
        examples.append(QAExample(qid=qid, dataset="2WikiMultiHopQA", env_id="2wikimultihopqa", question=str(row["question"]), answers=[str(row["answer"])], is_answerable=True, question_type=qtype, num_hops=(4 if qtype == "bridge_comparison" else 2), gold_doc_ids=gold_ids, candidate_passages=cands))
    return examples, list(ds_corpus_map.values())


def load_musique_subset(
    registry: Dict[str, Passage],
    max_samples: int = 1000,
    unanswerable_ratio: float = 0.20,
    seed: int = 42,
    local_path: Optional[str] = None,
) -> Tuple[List[QAExample], List[Passage]]:
    """Sample a hop-stratified MuSiQue subset. `local_path` points to any MuSiQue-format JSONL (e.g. a train split);
    by default the official MuSiQue-Full dev file is downloaded."""
    rng = random.Random(seed)
    if local_path is not None:
        jl_path = local_path
    else:
        from huggingface_hub import hf_hub_download

        try:
            jl_path = hf_hub_download("bdsaglam/musique", "musique_full_v1.0_dev.jsonl", repo_type="dataset", local_dir="/tmp/hf_bio_rag")
        except Exception:
            jl_path = hf_hub_download("dgslibisey/MuSiQue", "musique_ans_v1.0_dev.jsonl", repo_type="dataset", local_dir="/tmp/hf_bio_rag")

    answerable_by_hop: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    unanswerable_rows: List[Dict[str, Any]] = []
    with open(jl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            is_ans = bool(row.get("answerable", True))
            decomp = row.get("question_decomposition", [])
            hops = min(4, max(2, len(decomp))) if decomp else 2
            if is_ans:
                answerable_by_hop[hops].append(row)
            else:
                unanswerable_rows.append(row)

    target_unans = int(max_samples * unanswerable_ratio) if unanswerable_rows else 0
    target_ans = max_samples - target_unans
    selected_ans: List[Dict[str, Any]] = []
    per_hop = max(1, target_ans // max(1, len(answerable_by_hop)))
    for _, rows in sorted(answerable_by_hop.items()):
        rng.shuffle(rows)
        selected_ans.extend(rows[:per_hop])
    if len(selected_ans) < target_ans:
        used_ids = {str(r["id"]) for r in selected_ans}
        rem = [r for rows in answerable_by_hop.values() for r in rows if str(r["id"]) not in used_ids]
        rng.shuffle(rem)
        selected_ans.extend(rem[: target_ans - len(selected_ans)])
    rng.shuffle(selected_ans)
    selected_ans = selected_ans[:target_ans]
    rng.shuffle(unanswerable_rows)
    combined = selected_ans + unanswerable_rows[:target_unans]
    rng.shuffle(combined)

    ds_corpus_map: Dict[str, Passage] = {}
    examples: List[QAExample] = []
    for i, row in enumerate(combined):
        qid = f"musique_{row.get('id', i)}"
        is_ans = bool(row.get("answerable", True))
        decomp = row.get("question_decomposition", [])
        hops = min(4, max(2, len(decomp))) if decomp else 2
        gold_ids: Set[str] = set()
        cands: List[Passage] = []
        for idx, para in enumerate(row.get("paragraphs", [])):
            t_str = str(para.get("title", f"Passage {idx}"))
            txt = str(para.get("paragraph_text", "")).strip()
            if not txt:
                continue
            p = _register_passage(registry, t_str, txt, "musique", qid)
            ds_corpus_map[p.doc_id] = p
            cands.append(p)
            if para.get("is_supporting", False) and is_ans:
                gold_ids.add(p.doc_id)
        ans_list = ([str(row["answer"])] + [str(a) for a in row.get("answer_aliases", [])]) if is_ans else ["UNANSWERABLE"]
        examples.append(QAExample(qid=qid, dataset="MuSiQue", env_id="musique", question=str(row["question"]), answers=ans_list, is_answerable=is_ans, question_type=(f"{hops}hop" if is_ans else "unanswerable"), num_hops=hops, gold_doc_ids=gold_ids, candidate_passages=cands))
    return examples, list(ds_corpus_map.values())
