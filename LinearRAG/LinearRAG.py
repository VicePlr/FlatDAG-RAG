from LinearRAG.embedding_store import EmbeddingStore
from LinearRAG.utils import min_max_normalize
import os
import json
from collections import defaultdict
import numpy as np
import math
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from LinearRAG.ner import SpacyNER
from LinearRAG.attention_coref_ner import SelfAttentionCorefNER
from LinearRAG.contextual_edge_graph import ContextualEdgeGraphEngine
import igraph as ig
import re
import logging
import time
import torch
logger = logging.getLogger(__name__)


class LinearRAG:
    def __init__(self, global_config):
        self.config = global_config
        logger.info(f"Initializing LinearRAG with config: {self.config}")
        retrieval_method = "Vectorized Matrix-based" if self.config.use_vectorized_retrieval else "BFS Iteration"
        logger.info(f"Using retrieval method: {retrieval_method}")
        
        # Setup device for GPU acceleration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.config.use_vectorized_retrieval:
            logger.info(f"Using device: {self.device} for vectorized retrieval")
        
        self.dataset_name = global_config.dataset_name
        self.load_embedding_store()
        self.llm_model = self.config.llm_model
        self.spacy_ner = SpacyNER(self.config.spacy_model)
        self.coref_passage_entity_counts = {}
        self.sentence_to_contextual_text = {}
        self.sentence_to_passage_ids = {}
        self.graph = ig.Graph(directed=False)

    def load_embedding_store(self):
        self.passage_embedding_store = EmbeddingStore(self.config.embedding_model, db_filename=os.path.join(self.config.working_dir,self.dataset_name, "passage_embedding.parquet"), batch_size=self.config.batch_size, namespace="passage")
        self.entity_embedding_store = EmbeddingStore(self.config.embedding_model, db_filename=os.path.join(self.config.working_dir,self.dataset_name, "entity_embedding.parquet"), batch_size=self.config.batch_size, namespace="entity")
        self.sentence_embedding_store = EmbeddingStore(self.config.embedding_model, db_filename=os.path.join(self.config.working_dir,self.dataset_name, "sentence_embedding.parquet"), batch_size=self.config.batch_size, namespace="sentence")

    def load_existing_data(self,passage_hash_ids):
        if self.config.enable_attention_coref:
            subj_tag = "_subj" if getattr(self.config, "enable_subject_priority", True) else "_nosubj"
            alias_tag = "_alias" if getattr(self.config, "enable_alias_unification", False) else ""
            ner_fname = f"ner_attn_coref_k{self.config.attention_coref_window_k}{subj_tag}{alias_tag}.json"
        else:
            ner_fname = "ner_results.json"
        self.ner_results_path = os.path.join(self.config.working_dir,self.dataset_name, ner_fname)
        if os.path.exists(self.ner_results_path):
            existing_ner_reuslts = json.load(open(self.ner_results_path))
            existing_passage_hash_id_to_entities = existing_ner_reuslts["passage_hash_id_to_entities"]
            existing_sentence_to_entities = existing_ner_reuslts["sentence_to_entities"]
            self.coref_passage_entity_counts = existing_ner_reuslts.get("coref_passage_entity_counts", {})
            self.sentence_to_contextual_text = existing_ner_reuslts.get("sentence_to_contextual_text", {})
            self.sentence_to_passage_ids = existing_ner_reuslts.get("sentence_to_passage_ids", {})
            existing_passage_hash_ids = set(existing_passage_hash_id_to_entities.keys())
            new_passage_hash_ids = set(passage_hash_ids) - existing_passage_hash_ids
            return existing_passage_hash_id_to_entities, existing_sentence_to_entities, new_passage_hash_ids
        else:
            return {}, {}, passage_hash_ids

    def qa(self, questions):
        retrieval_results = self.retrieve(questions)
        system_prompt = f"""As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. Your response start after "Thought: ", where you will methodically break down the reasoning process, illustrating how you arrive at conclusions. Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations."""
        all_messages = []
        for retrieval_result in retrieval_results:
            question = retrieval_result["question"]
            sorted_passage = retrieval_result["sorted_passage"]
            prompt_user = """"""
            for passage in sorted_passage:
                prompt_user += f"{passage}\n"
            prompt_user += f"Question: {question}\n Thought: "
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_user}
            ]
            all_messages.append(messages)
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            all_qa_results = list(tqdm(
                executor.map(self.llm_model.infer, all_messages),
                total=len(all_messages),
                desc="QA Reading (Parallel)"
            ))

        for qa_result,question_info in zip(all_qa_results,retrieval_results):
            try:
                pred_ans = qa_result.split('Answer:')[1].strip()
            except:
                pred_ans = qa_result
            question_info["pred_answer"] = pred_ans
        return retrieval_results
        
    def retrieve(self, questions):
        if getattr(self.config, "enable_contextual_edge_graph", False):
            return self.retrieve_contextual_edge_graph(questions)

        self.entity_hash_ids = list(self.entity_embedding_store.hash_id_to_text.keys())
        self.entity_embeddings = np.array(self.entity_embedding_store.embeddings)
        self.passage_hash_ids = list(self.passage_embedding_store.hash_id_to_text.keys())
        self.passage_embeddings = np.array(self.passage_embedding_store.embeddings)
        self.sentence_hash_ids = list(self.sentence_embedding_store.hash_id_to_text.keys())
        self.sentence_embeddings = np.array(self.sentence_embedding_store.embeddings)
        self.node_name_to_vertex_idx = {v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()}
        self.vertex_idx_to_node_name = {v.index: v["name"] for v in self.graph.vs if "name" in v.attributes()}

        # Precompute sparse matrices for vectorized retrieval if needed
        if self.config.use_vectorized_retrieval:
            logger.info("Precomputing sparse adjacency matrices for vectorized retrieval...")
            self._precompute_sparse_matrices()
            e2s_shape = self.entity_to_sentence_sparse.shape
            s2e_shape = self.sentence_to_entity_sparse.shape
            e2s_nnz = self.entity_to_sentence_sparse._nnz()
            s2e_nnz = self.sentence_to_entity_sparse._nnz()
            logger.info(f"Matrices built: Entity-Sentence {e2s_shape}, Sentence-Entity {s2e_shape}")
            logger.info(f"E2S Sparsity: {(1 - e2s_nnz / (e2s_shape[0] * e2s_shape[1])) * 100:.2f}% (nnz={e2s_nnz})")
            logger.info(f"S2E Sparsity: {(1 - s2e_nnz / (s2e_shape[0] * s2e_shape[1])) * 100:.2f}% (nnz={s2e_nnz})")
            logger.info(f"Device: {self.device}")

        retrieval_results = []
        for question_info in tqdm(questions, desc="Retrieving"):
            question = question_info["question"]
            question_embedding = self.config.embedding_model.encode(question,normalize_embeddings=True,show_progress_bar=False,batch_size=self.config.batch_size)
            seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores = self.get_seed_entities(question)
            if len(seed_entities) != 0:
                sorted_passage_hash_ids,sorted_passage_scores = self.graph_search_with_seed_entities(question,question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores)
                final_passage_hash_ids = sorted_passage_hash_ids[:self.config.retrieval_top_k]
                final_passage_scores = sorted_passage_scores[:self.config.retrieval_top_k]
                final_passages = [self.passage_embedding_store.hash_id_to_text[passage_hash_id] for passage_hash_id in final_passage_hash_ids]
            else:
                sorted_passage_indices,sorted_passage_scores = self.dense_passage_retrieval(question_embedding)
                final_passage_indices = sorted_passage_indices[:self.config.retrieval_top_k]
                final_passage_scores = sorted_passage_scores[:self.config.retrieval_top_k]
                final_passages = [self.passage_embedding_store.texts[idx] for idx in final_passage_indices]
            result = {
                "question": question,
                "sorted_passage": final_passages,
                "sorted_passage_scores": final_passage_scores,
                "gold_answer": question_info["answer"]
            }
            retrieval_results.append(result)
        return retrieval_results

    def retrieve_contextual_edge_graph(
        self,
        questions,
        precomputed_q_embs=None,
        precomputed_q_ent_lists=None,
        precomputed_q_ent_emb_map=None,
        substr_occ_cache=None,
        engine: ContextualEdgeGraphEngine = None,
        return_multi_modes=None,
    ):
        """
        Architecture 1 Online Retrieval: Unified Query-Modulated Contextual-Edge Graph G(q).
        """
        if engine is None:
            engine = ContextualEdgeGraphEngine(self, device=self.device)
        if substr_occ_cache is None:
            substr_occ_cache = {}

        num_q = len(questions)
        q_texts = [q["question"] for q in questions]
        if precomputed_q_embs is not None:
            q_embs = precomputed_q_embs
        else:
            q_embs = np.asarray(
                self.config.embedding_model.encode(
                    q_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=self.config.batch_size
                ),
                dtype=np.float32,
            )

        if precomputed_q_ent_lists is not None and precomputed_q_ent_emb_map is not None:
            q_ent_lists = precomputed_q_ent_lists
            q_ent_emb_map = precomputed_q_ent_emb_map
        else:
            q_docs = list(self.spacy_ner.spacy_model.pipe(q_texts, batch_size=64))
            q_ent_lists = []
            uq = set()
            for qd in q_docs:
                ents = [ent.text.lower() for ent in qd.ents if ent.label_ not in ("ORDINAL", "CARDINAL")]
                dedup = list(dict.fromkeys(ents))
                q_ent_lists.append(dedup)
                uq.update(dedup)
            uq_list = list(uq)
            if uq_list:
                uq_embs = np.asarray(
                    self.config.embedding_model.encode(
                        uq_list, normalize_embeddings=True, show_progress_bar=False, batch_size=self.config.batch_size
                    ),
                    dtype=np.float32,
                )
                q_ent_emb_map = {e: uq_embs[i] for i, e in enumerate(uq_list)}
            else:
                q_ent_emb_map = {}

        all_dpr_sims = np.dot(q_embs, engine.passage_embeddings.T)
        dpr_mins = all_dpr_sims.min(axis=1, keepdims=True)
        dpr_maxs = all_dpr_sims.max(axis=1, keepdims=True)
        dpr_spans = np.where((dpr_maxs - dpr_mins) == 0, 1.0, (dpr_maxs - dpr_mins))
        all_dpr_norm = np.where((dpr_maxs - dpr_mins) == 0, 1.0, (all_dpr_sims - dpr_mins) / dpr_spans)

        reset_e_batch = np.zeros((num_q, engine.num_entities), dtype=np.float32)
        reset_p_batch = np.zeros((num_q, engine.num_passages), dtype=np.float32)
        has_seed_mask = np.zeros(num_q, dtype=bool)

        pure_1stage = getattr(self.config, "contextual_ppr_pure_1stage", False)
        sent_p_weight = float(getattr(self.config, "contextual_sent_passage_weight", 0.35))
        res_alpha = float(getattr(self.config, "residual_query_alpha", 0.30))
        p_ratio = float(self.config.passage_ratio)
        p_node_w = float(self.config.passage_node_weight)

        use_idf_hub = bool(getattr(self.config, "enable_idf_hub_gating", False))
        use_ortho_res = bool(getattr(self.config, "enable_orthogonal_query_residual", False))
        use_frontier = bool(getattr(self.config, "enable_frontier_shifting", False))
        use_anti_attenuation = (not pure_1stage) and (use_idf_hub or use_ortho_res or use_frontier)

        for qi in range(num_q):
            q_ents = q_ent_lists[qi]
            if not q_ents:
                continue
            has_seed_mask[qi] = True

            q_ent_embs = np.stack([q_ent_emb_map[e] for e in q_ents], axis=0)
            sims = np.dot(engine.entity_embeddings, q_ent_embs.T)
            best_indices = np.argmax(sims, axis=0).tolist()
            seed_scores = [float(sims[best_indices[m], m]) for m in range(len(q_ents))]

            if use_anti_attenuation:
                re_vec, rp_vec = engine.anti_attenuation_entity_activation_and_reset(
                    q_emb=q_embs[qi],
                    dpr_norm_q=all_dpr_norm[qi],
                    seed_indices=best_indices,
                    seed_scores=seed_scores,
                    substr_occ_cache=substr_occ_cache,
                    use_idf_hub_gate=use_idf_hub,
                    surgical_mega_hub_only=bool(getattr(self.config, "surgical_mega_hub_only", False)),
                    use_ortho_entity_residual=use_ortho_res,
                    use_tempered_frontier_shift=use_frontier,
                    ortho_entity_alpha=float(getattr(self.config, "ortho_entity_alpha", 0.55)),
                    ortho_q0_anchor_weight=float(getattr(self.config, "ortho_q0_anchor_weight", 0.0)),
                    sent_residual_alpha=res_alpha,
                    stepping_stone_keep=float(getattr(self.config, "stepping_stone_keep", 0.68)),
                    frontier_boost=float(getattr(self.config, "frontier_boost", 1.35)),
                    tier_decay_rate=float(getattr(self.config, "tier_decay_rate", 0.22)),
                    sent_p_weight=sent_p_weight,
                )
                reset_e_batch[qi] = re_vec
                reset_p_batch[qi] = rp_vec
                continue

            if pure_1stage:
                # Pure 1-Stage Architecture 1: zero BFS loop — PPR itself traverses A_EE(q)!
                activated_map: Dict[int, Tuple[float, int]] = {}
                for ei, sc in zip(best_indices, seed_scores):
                    reset_e_batch[qi, ei] = max(reset_e_batch[qi, ei], sc)
                    prev = activated_map.get(ei)
                    if prev is None or sc > prev[0]:
                        activated_map[ei] = (sc, 1)

                p_sent_bonus = np.zeros(engine.num_passages, dtype=np.float32)
                if sent_p_weight > 0:
                    raw_s_sims = np.dot(engine.sentence_embeddings, q_embs[qi])
                    for ei, (esc, _) in activated_map.items():
                        for si in engine.e_idx_to_s_indices.get(ei, ()):
                            sv = float(raw_s_sims[si])
                            if sv > 0.35:
                                val = esc * sv
                                for pi in engine.s_idx_to_p_indices.get(si, ()):
                                    if val > p_sent_bonus[pi]:
                                        p_sent_bonus[pi] = val
            else:
                # Hybrid Architecture 1: Bridge-Aware Residual Hop + Entity-Grounded Sentence Evidence + A_EE(q) PPR
                ew_vec, activated_map, p_sent_bonus = engine.bridge_aware_residual_entity_activation(
                    q_emb=q_embs[qi],
                    seed_indices=best_indices,
                    seed_scores=seed_scores,
                    residual_alpha=res_alpha,
                    min_bridge_sentences=max(2, self.config.top_k_sentence),
                )
                reset_e_batch[qi] = ew_vec

            total_bonus = np.zeros(engine.num_passages, dtype=np.float64)
            for ei, (escore, tier) in activated_map.items():
                occ = engine.get_entity_passage_occurrences(ei, substr_occ_cache)
                nz = np.nonzero(occ)[0]
                if nz.size > 0:
                    denom = tier if tier >= 1 else 1
                    total_bonus[nz] += (escore / denom) * np.log1p(occ[nz])

            p_scores = (
                p_ratio * all_dpr_norm[qi]
                + np.log1p(total_bonus)
                + sent_p_weight * p_sent_bonus
            ) * p_node_w
            reset_p_batch[qi] = p_scores.astype(np.float32)

        seed_q_indices = np.nonzero(has_seed_mask)[0]

        def _build_res_list(top_p_idxs, top_p_vals):
            out_list = [None] * num_q
            if seed_q_indices.size > 0:
                for local_i, qi in enumerate(seed_q_indices.tolist()):
                    p_idxs = top_p_idxs[local_i]
                    p_vals = top_p_vals[local_i]
                    p_texts = [
                        self.passage_embedding_store.hash_id_to_text[engine.passage_hash_ids[pi]]
                        for pi in p_idxs
                    ]
                    out_list[qi] = {
                        "question": questions[qi]["question"],
                        "sorted_passage": p_texts,
                        "sorted_passage_scores": p_vals,
                        "gold_answer": questions[qi]["answer"],
                    }
            for qi in range(num_q):
                if out_list[qi] is None:
                    sims_q = all_dpr_sims[qi]
                    top_idx = np.argsort(sims_q)[::-1][: self.config.retrieval_top_k]
                    out_list[qi] = {
                        "question": questions[qi]["question"],
                        "sorted_passage": [self.passage_embedding_store.texts[i] for i in top_idx],
                        "sorted_passage_scores": sims_q[top_idx].tolist(),
                        "gold_answer": questions[qi]["answer"],
                    }
            return out_list

        if seed_q_indices.size > 0:
            gpu_out = engine.run_batched_contextual_ppr_gpu(
                q_embs=q_embs[seed_q_indices],
                reset_e_batch=reset_e_batch[seed_q_indices],
                reset_p_batch=reset_p_batch[seed_q_indices],
                ee_scale_ratio=float(getattr(self.config, "contextual_ee_scale_ratio", 0.45)),
                sent_sim_threshold=float(getattr(self.config, "contextual_sent_sim_threshold", 0.32)),
                sent_sim_power=float(getattr(self.config, "contextual_sent_sim_power", 3.0)),
                use_idf_conductance=(use_idf_hub and not bool(getattr(self.config, "surgical_mega_hub_only", False))),
                diffusion_mode=str(getattr(self.config, "diffusion_mode", "ppr")),
                heat_t=float(getattr(self.config, "heat_kernel_t", 3.5)),
                heat_mix=float(getattr(self.config, "heat_kernel_mix", 0.40)),
                return_multi_modes=return_multi_modes,
            )
            if return_multi_modes:
                return {md: _build_res_list(idxs, vals) for md, (idxs, vals) in gpu_out.items()}
            return _build_res_list(gpu_out[0], gpu_out[1])

        if return_multi_modes:
            empty_res = _build_res_list([], [])
            return {md: empty_res for md in return_multi_modes}
        return _build_res_list([], [])
    
    def _precompute_sparse_matrices(self):
        """
        Precompute and cache sparse adjacency matrices for efficient vectorized retrieval using PyTorch.
        This is called once at the beginning of retrieve() to avoid rebuilding matrices per query.
        """
        num_entities = len(self.entity_hash_ids)
        num_sentences = len(self.sentence_hash_ids)
        
        # Build entity-to-sentence matrix (Mention matrix) using COO format
        entity_to_sentence_indices = []
        entity_to_sentence_values = []
        
        for entity_hash_id, sentence_hash_ids in self.entity_hash_id_to_sentence_hash_ids.items():
            entity_idx = self.entity_embedding_store.hash_id_to_idx[entity_hash_id]
            for sentence_hash_id in sentence_hash_ids:
                sentence_idx = self.sentence_embedding_store.hash_id_to_idx[sentence_hash_id]
                entity_to_sentence_indices.append([entity_idx, sentence_idx])
                entity_to_sentence_values.append(1.0)
        
        # Build sentence-to-entity matrix
        sentence_to_entity_indices = []
        sentence_to_entity_values = []
        
        for sentence_hash_id, entity_hash_ids in self.sentence_hash_id_to_entity_hash_ids.items():
            sentence_idx = self.sentence_embedding_store.hash_id_to_idx[sentence_hash_id]
            for entity_hash_id in entity_hash_ids:
                entity_idx = self.entity_embedding_store.hash_id_to_idx[entity_hash_id]
                sentence_to_entity_indices.append([sentence_idx, entity_idx])
                sentence_to_entity_values.append(1.0)
        
        # Convert to PyTorch sparse tensors (COO format, then convert to CSR for efficiency)
        if len(entity_to_sentence_indices) > 0:
            e2s_indices = torch.tensor(entity_to_sentence_indices, dtype=torch.long).t()
            e2s_values = torch.tensor(entity_to_sentence_values, dtype=torch.float32)
            self.entity_to_sentence_sparse = torch.sparse_coo_tensor(
                e2s_indices, e2s_values, (num_entities, num_sentences), device=self.device
            ).coalesce()
        else:
            self.entity_to_sentence_sparse = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, dtype=torch.float32),
                (num_entities, num_sentences), device=self.device
            )
        
        if len(sentence_to_entity_indices) > 0:
            s2e_indices = torch.tensor(sentence_to_entity_indices, dtype=torch.long).t()
            s2e_values = torch.tensor(sentence_to_entity_values, dtype=torch.float32)
            self.sentence_to_entity_sparse = torch.sparse_coo_tensor(
                s2e_indices, s2e_values, (num_sentences, num_entities), device=self.device
            ).coalesce()
        else:
            self.sentence_to_entity_sparse = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, dtype=torch.float32),
                (num_sentences, num_entities), device=self.device
            )
            
    def graph_search_with_seed_entities(self, question, question_embedding, seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores):
        if self.config.use_vectorized_retrieval:
            entity_weights, actived_entities = self.calculate_entity_scores_vectorized(question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores)
        else:
            entity_weights, actived_entities = self.calculate_entity_scores(question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores)
        passage_weights = self.calculate_passage_scores(question, question_embedding, actived_entities)
        node_weights = entity_weights + passage_weights
        ppr_sorted_passage_indices,ppr_sorted_passage_scores = self.run_ppr(node_weights)
        return ppr_sorted_passage_indices,ppr_sorted_passage_scores

    def run_ppr(self, node_weights):        
        reset_prob = np.where(np.isnan(node_weights) | (node_weights < 0), 0, node_weights)
        pagerank_scores = self.graph.personalized_pagerank(
            vertices=range(len(self.node_name_to_vertex_idx)),
            damping=self.config.damping,
            directed=False,
            weights='weight',
            reset=reset_prob,
            implementation='prpack'
        )
        
        doc_scores = np.array([pagerank_scores[idx] for idx in self.passage_node_indices])
        sorted_indices_in_doc_scores = np.argsort(doc_scores)[::-1]
        sorted_passage_scores = doc_scores[sorted_indices_in_doc_scores]
        
        sorted_passage_hash_ids = [
            self.vertex_idx_to_node_name[self.passage_node_indices[i]] 
            for i in sorted_indices_in_doc_scores
        ]
        
        return sorted_passage_hash_ids, sorted_passage_scores.tolist()

    def calculate_entity_scores(self,question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores):
        actived_entities = {}
        entity_weights = np.zeros(len(self.graph.vs["name"]))
        for seed_entity_idx,seed_entity,seed_entity_hash_id,seed_entity_score in zip(seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores):
            actived_entities[seed_entity_hash_id] = (seed_entity_idx, seed_entity_score, 1)
            seed_entity_node_idx = self.node_name_to_vertex_idx[seed_entity_hash_id]
            entity_weights[seed_entity_node_idx] = seed_entity_score    
        used_sentence_hash_ids = set()
        current_entities = actived_entities.copy()
        iteration = 1
        while len(current_entities) > 0 and iteration < self.config.max_iterations:
            new_entities = {}
            for entity_hash_id, (entity_id, entity_score, tier) in current_entities.items():
                if entity_score < self.config.iteration_threshold:
                    continue
                sentence_hash_ids = [sid for sid in list(self.entity_hash_id_to_sentence_hash_ids[entity_hash_id]) if sid not in used_sentence_hash_ids]
                if not sentence_hash_ids:
                    continue
                sentence_indices = [self.sentence_embedding_store.hash_id_to_idx[sid] for sid in sentence_hash_ids]
                sentence_embeddings = self.sentence_embeddings[sentence_indices]
                question_emb = question_embedding.reshape(-1, 1) if len(question_embedding.shape) == 1 else question_embedding
                sentence_similarities = np.dot(sentence_embeddings, question_emb).flatten()
                top_sentence_indices = np.argsort(sentence_similarities)[::-1][:self.config.top_k_sentence]
                for top_sentence_index in top_sentence_indices:
                    top_sentence_hash_id = sentence_hash_ids[top_sentence_index]
                    top_sentence_score = sentence_similarities[top_sentence_index]
                    used_sentence_hash_ids.add(top_sentence_hash_id)
                    entity_hash_ids_in_sentence = self.sentence_hash_id_to_entity_hash_ids[top_sentence_hash_id]
                    for next_entity_hash_id in entity_hash_ids_in_sentence:
                        next_entity_score = entity_score * top_sentence_score
                        if next_entity_score < self.config.iteration_threshold:
                            continue
                        next_enitity_node_idx = self.node_name_to_vertex_idx[next_entity_hash_id]
                        entity_weights[next_enitity_node_idx] += next_entity_score
                        new_entities[next_entity_hash_id] = (next_enitity_node_idx, next_entity_score, iteration+1)
            actived_entities.update(new_entities)
            current_entities = new_entities.copy()
            iteration += 1
        return entity_weights, actived_entities

    def calculate_entity_scores_vectorized(self,question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores):
        """
        GPU-accelerated vectorized version using PyTorch sparse tensors.
        Uses sparse representation for both matrices and entity score vectors for maximum efficiency.
        Now includes proper dynamic pruning to match BFS behavior:
        - Sentence deduplication (tracks used sentences)
        - Per-entity top-k sentence selection
        - Proper threshold-based pruning
        """
        # Initialize entity weights
        entity_weights = np.zeros(len(self.graph.vs["name"]))
        num_entities = len(self.entity_hash_ids)
        num_sentences = len(self.sentence_hash_ids)
        
        # Compute all sentence similarities with the question at once
        question_emb = question_embedding.reshape(-1, 1) if len(question_embedding.shape) == 1 else question_embedding
        sentence_similarities_np = np.dot(self.sentence_embeddings, question_emb).flatten()
        
        # Convert to torch tensors and move to device
        sentence_similarities = torch.from_numpy(sentence_similarities_np).float().to(self.device)
        
        # Track used sentences for deduplication (like BFS version)
        used_sentence_mask = torch.zeros(num_sentences, dtype=torch.bool, device=self.device)
        
        # Initialize seed entity scores as sparse tensor
        seed_indices = torch.tensor([[idx] for idx in seed_entity_indices], dtype=torch.long).t()
        seed_values = torch.tensor(seed_entity_scores, dtype=torch.float32)
        entity_scores_sparse = torch.sparse_coo_tensor(
            seed_indices, seed_values, (num_entities,), device=self.device
        ).coalesce()
        
        # Also maintain a dense accumulator for total scores
        entity_scores_dense = torch.zeros(num_entities, dtype=torch.float32, device=self.device)
        entity_scores_dense.scatter_(0, torch.tensor(seed_entity_indices, device=self.device), 
                                     torch.tensor(seed_entity_scores, dtype=torch.float32, device=self.device))
        
        # Initialize actived_entities
        actived_entities = {}
        for seed_entity_idx, seed_entity, seed_entity_hash_id, seed_entity_score in zip(
            seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores
        ):
            actived_entities[seed_entity_hash_id] = (seed_entity_idx, seed_entity_score, 0)
            seed_entity_node_idx = self.node_name_to_vertex_idx[seed_entity_hash_id]
            entity_weights[seed_entity_node_idx] = seed_entity_score
        
        current_entity_scores_sparse = entity_scores_sparse
        
        # Iterative matrix-based propagation using sparse matrices on GPU
        for iteration in range(1, self.config.max_iterations):
            # Convert sparse tensor to dense for threshold operation
            current_entity_scores_dense = current_entity_scores_sparse.to_dense()
            
            # Apply threshold to current scores
            current_entity_scores_dense = torch.where(
                current_entity_scores_dense >= self.config.iteration_threshold, 
                current_entity_scores_dense, 
                torch.zeros_like(current_entity_scores_dense)
            )
            
            # Get non-zero indices for sparse representation
            nonzero_mask = current_entity_scores_dense > 0
            nonzero_indices = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1)
            
            if len(nonzero_indices) == 0:
                break
            
            # Extract non-zero values and create sparse tensor
            nonzero_values = current_entity_scores_dense[nonzero_indices]
            current_entity_scores_sparse = torch.sparse_coo_tensor(
                nonzero_indices.unsqueeze(0), nonzero_values, (num_entities,), device=self.device
            ).coalesce()
            
            # Step 1: Sparse entity scores @ Sparse E2S matrix
            # Convert sparse vector to 2D for matrix multiplication
            current_scores_2d = torch.sparse_coo_tensor(
                torch.stack([nonzero_indices, torch.zeros_like(nonzero_indices)]),
                nonzero_values,
                (num_entities, 1),
                device=self.device
            ).coalesce()
            
            # E @ E2S -> sentence activation scores (sparse @ sparse = dense)
            sentence_activation = torch.sparse.mm(
                self.entity_to_sentence_sparse.t(),
                current_scores_2d
            )
            # Convert to dense before squeeze to avoid CUDA sparse tensor issues
            if sentence_activation.is_sparse:
                sentence_activation = sentence_activation.to_dense()
            sentence_activation = sentence_activation.squeeze()
            
            # Apply sentence deduplication: mask out used sentences
            sentence_activation = torch.where(
                used_sentence_mask,
                torch.zeros_like(sentence_activation),
                sentence_activation
            )
            
            # Step 2: Per-entity top-k sentence selection
            # This matches BFS behavior: each entity independently selects its top-k sentences
            selected_sentence_indices_list = []
            
            if len(nonzero_indices) > 0 and self.config.top_k_sentence > 0:
                # Iterate through each active entity
                for i, entity_idx in enumerate(nonzero_indices):
                    entity_score = nonzero_values[i]
                    
                    # Get sentences connected to this entity from the sparse matrix
                    # entity_to_sentence_sparse shape: (num_entities, num_sentences)
                    entity_row = self.entity_to_sentence_sparse[entity_idx].coalesce()
                    entity_sentence_indices = entity_row.indices()[0]  # Get column indices
                    
                    if len(entity_sentence_indices) == 0:
                        continue
                    
                    # Filter out already used sentences
                    sentence_mask = ~used_sentence_mask[entity_sentence_indices]
                    available_sentence_indices = entity_sentence_indices[sentence_mask]
                    
                    if len(available_sentence_indices) == 0:
                        continue
                    
                    # Get sentence similarities (for ranking)
                    sentence_sims = sentence_similarities[available_sentence_indices]
                    
                    # Select top-k sentences based ONLY on sentence similarity (matches BFS line 240)
                    # NOT weighted by entity_score at selection time
                    k = min(self.config.top_k_sentence, len(sentence_sims))
                    if k > 0:
                        top_k_values, top_k_local_indices = torch.topk(sentence_sims, k)
                        top_k_sentence_indices = available_sentence_indices[top_k_local_indices]
                        selected_sentence_indices_list.append(top_k_sentence_indices)
                
                # Merge all selected sentences (with deduplication via unique)
                if len(selected_sentence_indices_list) > 0:
                    all_selected_sentences = torch.cat(selected_sentence_indices_list)
                    unique_selected_sentences = torch.unique(all_selected_sentences)
                    
                    # Mark selected sentences as used
                    used_sentence_mask[unique_selected_sentences] = True
                    
                    # Compute weighted sentence scores for propagation
                    # weighted_score = sentence_activation * sentence_similarity
                    weighted_sentence_scores = sentence_activation * sentence_similarities
                    
                    # Zero out non-selected sentences
                    mask = torch.zeros(num_sentences, dtype=torch.bool, device=self.device)
                    mask[unique_selected_sentences] = True
                    weighted_sentence_scores = torch.where(
                        mask,
                        weighted_sentence_scores,
                        torch.zeros_like(weighted_sentence_scores)
                    )
                else:
                    # No sentences selected, create zero vector
                    weighted_sentence_scores = torch.zeros(num_sentences, dtype=torch.float32, device=self.device)
            else:
                # No active entities or top_k_sentence is 0
                weighted_sentence_scores = torch.zeros(num_sentences, dtype=torch.float32, device=self.device)
            
            # Step 3: Weighted sentences @ S2E -> propagate to next entities
            # Convert to sparse for more efficient computation
            weighted_nonzero_mask = weighted_sentence_scores > 0
            weighted_nonzero_indices = torch.nonzero(weighted_nonzero_mask, as_tuple=False).squeeze(-1)
            
            if len(weighted_nonzero_indices) > 0:
                weighted_nonzero_values = weighted_sentence_scores[weighted_nonzero_indices]
                weighted_scores_2d = torch.sparse_coo_tensor(
                    torch.stack([weighted_nonzero_indices, torch.zeros_like(weighted_nonzero_indices)]),
                    weighted_nonzero_values,
                    (num_sentences, 1),
                    device=self.device
                ).coalesce()
                
                next_entity_scores_result = torch.sparse.mm(
                    self.sentence_to_entity_sparse.t(),
                    weighted_scores_2d
                )
                # Convert to dense before squeeze to avoid CUDA sparse tensor issues
                if next_entity_scores_result.is_sparse:
                    next_entity_scores_result = next_entity_scores_result.to_dense()
                next_entity_scores_dense = next_entity_scores_result.squeeze()
            else:
                next_entity_scores_dense = torch.zeros(num_entities, dtype=torch.float32, device=self.device)
            
            # Update entity scores (accumulate in dense format)
            entity_scores_dense += next_entity_scores_dense
            
            # Update actived_entities dictionary (record last trigger like BFS)
            # This matches BFS behavior: unconditionally update for entities above threshold
            next_entity_scores_np = next_entity_scores_dense.cpu().numpy()
            active_indices = np.where(next_entity_scores_np >= self.config.iteration_threshold)[0]
            for entity_idx in active_indices:
                score = next_entity_scores_np[entity_idx]
                entity_hash_id = self.entity_hash_ids[entity_idx]
                # Unconditionally update to record the last trigger (matches BFS line 252)
                actived_entities[entity_hash_id] = (entity_idx, float(score), iteration)
            
            # Prepare sparse tensor for next iteration
            next_nonzero_mask = next_entity_scores_dense > 0
            next_nonzero_indices = torch.nonzero(next_nonzero_mask, as_tuple=False).squeeze(-1)
            if len(next_nonzero_indices) > 0:
                next_nonzero_values = next_entity_scores_dense[next_nonzero_indices]
                current_entity_scores_sparse = torch.sparse_coo_tensor(
                    next_nonzero_indices.unsqueeze(0), next_nonzero_values, 
                    (num_entities,), device=self.device
                ).coalesce()
            else:
                break
        
        # Convert back to numpy for final processing
        entity_scores_final = entity_scores_dense.cpu().numpy()
        
        # Map entity scores to graph node weights (only for non-zero scores)
        nonzero_indices = np.where(entity_scores_final > 0)[0]
        for entity_idx in nonzero_indices:
            score = entity_scores_final[entity_idx]
            entity_hash_id = self.entity_hash_ids[entity_idx]
            entity_node_idx = self.node_name_to_vertex_idx[entity_hash_id]
            entity_weights[entity_node_idx] = float(score)
        
        return entity_weights, actived_entities

    def calculate_passage_scores(self, question, question_embedding, actived_entities):
        passage_weights = np.zeros(len(self.graph.vs["name"]))
        dpr_passage_indices, dpr_passage_scores = self.dense_passage_retrieval(question_embedding)
        dpr_passage_scores = min_max_normalize(dpr_passage_scores)
        apply_attribute_boost = (
            self.config.enable_hybrid_attribute_fallback
            and self._is_attribute_query(question)
        )
        question_lower = question.lower()

        for i, dpr_passage_index in enumerate(dpr_passage_indices):
            total_entity_bonus = 0
            passage_hash_id = self.passage_embedding_store.hash_ids[dpr_passage_index]
            dpr_passage_score = dpr_passage_scores[i]
            passage_text_lower = self.passage_embedding_store.hash_id_to_text[passage_hash_id].lower()
            for entity_hash_id, (entity_id, entity_score, tier) in actived_entities.items():
                entity_raw = self.entity_embedding_store.hash_id_to_text[entity_hash_id]
                entity_lower = entity_raw.lower()
                coref_bonus = (
                    self.coref_passage_entity_counts.get(passage_hash_id, {}).get(entity_raw, 0)
                    if self.config.enable_attention_coref
                    else 0
                )
                entity_occurrences = passage_text_lower.count(entity_lower) + coref_bonus
                if entity_occurrences > 0:
                    denom = tier if tier >= 1 else 1
                    entity_bonus = entity_score * math.log(1 + entity_occurrences) / denom
                    total_entity_bonus += entity_bonus

            passage_score = self.config.passage_ratio * dpr_passage_score + math.log(1 + total_entity_bonus)

            if apply_attribute_boost:
                overlap = self._attribute_keyword_overlap(question_lower, passage_text_lower)
                if overlap > 0:
                    passage_score += self.config.attribute_keyword_boost * math.log(1 + overlap)

            passage_node_idx = self.node_name_to_vertex_idx[passage_hash_id]
            passage_weights[passage_node_idx] = passage_score * self.config.passage_node_weight
        return passage_weights

    def dense_passage_retrieval(self, question_embedding):
        question_emb = question_embedding.reshape(1, -1)
        question_passage_similarities = np.dot(self.passage_embeddings, question_emb.T).flatten()
        sorted_passage_indices = np.argsort(question_passage_similarities)[::-1]
        sorted_passage_scores = question_passage_similarities[sorted_passage_indices].tolist()
        return sorted_passage_indices, sorted_passage_scores

    def _is_attribute_query(self, question):
        tokens = set(re.findall(r"\w+", question.lower()))
        return any(keyword in tokens for keyword in self.config.attribute_query_keywords)

    def _attribute_keyword_overlap(self, question_lower, passage_text_lower):
        overlap = 0
        for keyword in self.config.attribute_query_keywords:
            if keyword in question_lower and keyword in passage_text_lower:
                overlap += 1
        return overlap
    
    def get_seed_entities(self, question):
        question_entities = list(self.spacy_ner.question_ner(question))
        if len(question_entities) == 0:
            return [],[],[],[]
        question_entity_embeddings = self.config.embedding_model.encode(question_entities,normalize_embeddings=True,show_progress_bar=False,batch_size=self.config.batch_size)
        similarities = np.dot(self.entity_embeddings, question_entity_embeddings.T)
        seed_entity_indices = []
        seed_entity_texts = []
        seed_entity_hash_ids = []
        seed_entity_scores = []       
        for query_entity_idx in range(len(question_entities)):
            entity_scores = similarities[:, query_entity_idx]
            best_entity_idx = np.argmax(entity_scores)
            best_entity_score = entity_scores[best_entity_idx]
            best_entity_hash_id = self.entity_hash_ids[best_entity_idx]
            best_entity_text = self.entity_embedding_store.hash_id_to_text[best_entity_hash_id]
            seed_entity_indices.append(best_entity_idx)
            seed_entity_texts.append(best_entity_text)
            seed_entity_hash_ids.append(best_entity_hash_id)
            seed_entity_scores.append(best_entity_score)
        return seed_entity_indices, seed_entity_texts, seed_entity_hash_ids, seed_entity_scores

    def index(self, passages, precomputed_spacy_docs=None):
        def _sync():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        _sync()
        t_all0 = time.perf_counter()
        self.node_to_node_stats = defaultdict(dict)
        self.entity_to_sentence_stats = defaultdict(dict)

        t_p0 = time.perf_counter()
        self.passage_embedding_store.insert_text(passages)
        _sync()
        passage_embed_sec = time.perf_counter() - t_p0

        hash_id_to_passage = self.passage_embedding_store.get_hash_id_to_text()
        existing_passage_hash_id_to_entities,existing_sentence_to_entities, new_passage_hash_ids = self.load_existing_data(hash_id_to_passage.keys())

        ner_sub_timings = {}
        t_ner0 = time.perf_counter()
        if len(new_passage_hash_ids) > 0:
            new_hash_id_to_passage = {k : hash_id_to_passage[k] for k in new_passage_hash_ids}
            if self.config.enable_attention_coref:
                attn_coref = SelfAttentionCorefNER(
                    spacy_ner=self.spacy_ner,
                    embedding_model=self.config.embedding_model,
                    window_k=self.config.attention_coref_window_k,
                    enable_subject_priority=getattr(self.config, "enable_subject_priority", True),
                    enable_alias_unification=getattr(self.config, "enable_alias_unification", False),
                )
                (
                    new_passage_hash_id_to_entities,
                    new_sentence_to_entities,
                    new_coref_counts,
                    new_ctx_map,
                ) = attn_coref.batch_ner_with_attention_coref(
                    new_hash_id_to_passage,
                    max_workers=self.config.max_workers,
                    precomputed_docs=precomputed_spacy_docs if len(new_passage_hash_ids) == len(hash_id_to_passage) else None,
                    cache_for_ablation=getattr(self.config, "cache_for_ablation", False),
                )
                if getattr(self.config, "cache_for_ablation", False):
                    self._last_attn_coref = attn_coref
                ner_sub_timings = getattr(attn_coref, "last_timings", {})
                self.coref_passage_entity_counts.update(new_coref_counts)
                self.sentence_to_contextual_text.update(new_ctx_map)
                self.sentence_to_passage_ids.update(getattr(attn_coref, "last_sentence_to_passage_ids", {}))
            else:
                new_passage_hash_id_to_entities,new_sentence_to_entities = self.spacy_ner.batch_ner(
                    new_hash_id_to_passage,
                    self.config.max_workers,
                    precomputed_docs=precomputed_spacy_docs if len(new_passage_hash_ids) == len(hash_id_to_passage) else None,
                )
            self.merge_ner_results(existing_passage_hash_id_to_entities, existing_sentence_to_entities, new_passage_hash_id_to_entities, new_sentence_to_entities)
        self.save_ner_results(existing_passage_hash_id_to_entities, existing_sentence_to_entities)
        _sync()
        ner_and_coref_total_sec = time.perf_counter() - t_ner0

        t_ext0 = time.perf_counter()
        entity_nodes, sentence_nodes,passage_hash_id_to_entities,self.entity_to_sentence,self.sentence_to_entity = self.extract_nodes_and_edges(existing_passage_hash_id_to_entities, existing_sentence_to_entities)
        extract_sec = time.perf_counter() - t_ext0

        t_s0 = time.perf_counter()
        encode_map = self.sentence_to_contextual_text if (self.config.enable_attention_coref and self.config.enable_coref_sentence_embedding) else None
        self.sentence_embedding_store.insert_text(list(sentence_nodes), encode_text_map=encode_map)
        _sync()
        sentence_embed_sec = time.perf_counter() - t_s0

        t_e0 = time.perf_counter()
        self.entity_embedding_store.insert_text(list(entity_nodes))
        _sync()
        entity_embed_sec = time.perf_counter() - t_e0

        t_g0 = time.perf_counter()
        self.entity_hash_id_to_sentence_hash_ids = {}
        for entity, sentence in self.entity_to_sentence.items():
            entity_hash_id = self.entity_embedding_store.text_to_hash_id[entity]
            self.entity_hash_id_to_sentence_hash_ids[entity_hash_id] = [self.sentence_embedding_store.text_to_hash_id[s] for s in sentence]
        self.sentence_hash_id_to_entity_hash_ids = {}
        for sentence, entities in self.sentence_to_entity.items():
            sentence_hash_id = self.sentence_embedding_store.text_to_hash_id[sentence]
            self.sentence_hash_id_to_entity_hash_ids[sentence_hash_id] = [self.entity_embedding_store.text_to_hash_id[e] for e in entities]
        self.add_entity_to_passage_edges(passage_hash_id_to_entities)
        self.add_adjacent_passage_edges()
        self.augment_graph()
        if not getattr(self.config, "skip_graphml_export", False):
            output_graphml_path = os.path.join(self.config.working_dir,self.dataset_name, "LinearRAG.graphml")
            os.makedirs(os.path.dirname(output_graphml_path), exist_ok=True)
            self.graph.write_graphml(output_graphml_path)
        _sync()
        graph_build_sec = extract_sec + (time.perf_counter() - t_g0)
        total_index_sec = time.perf_counter() - t_all0

        self.last_index_timings = {
            "total_index_sec": round(total_index_sec, 3),
            "passage_embed_sec": round(passage_embed_sec, 3),
            "ner_and_coref_total_sec": round(ner_and_coref_total_sec, 3),
            "spacy_ner_sec": ner_sub_timings.get("spacy_ner_sec", round(ner_and_coref_total_sec, 3)),
            "anaphor_and_window_prep_sec": ner_sub_timings.get("anaphor_and_window_prep_sec", 0.0),
            "self_attention_forward_and_span_sec": ner_sub_timings.get("self_attention_forward_and_span_sec", 0.0),
            "chained_resolution_and_hash_unify_sec": ner_sub_timings.get("chained_resolution_and_hash_unify_sec", 0.0),
            "sentence_embed_sec": round(sentence_embed_sec, 3),
            "entity_embed_sec": round(entity_embed_sec, 3),
            "graph_build_sec": round(graph_build_sec, 3),
            "coref_details": ner_sub_timings,
        }

    def add_adjacent_passage_edges(self):
        passage_id_to_text = self.passage_embedding_store.get_hash_id_to_text()
        index_pattern = re.compile(r'^(\d+):')
        indexed_items = [
            (int(match.group(1)), node_key)
            for node_key, text in passage_id_to_text.items()
            if (match := index_pattern.match(text.strip()))
        ]
        indexed_items.sort(key=lambda x: x[0])
        for i in range(len(indexed_items) - 1):
            current_node = indexed_items[i][1]
            next_node = indexed_items[i + 1][1]
            self.node_to_node_stats[current_node][next_node] = 1.0

    def augment_graph(self):
        self.add_nodes()
        self.add_edges()

    def add_nodes(self):
        existing_nodes = {v["name"]: v for v in self.graph.vs if "name" in v.attributes()} 
        entity_hash_id_to_text = self.entity_embedding_store.get_hash_id_to_text()
        passage_hash_id_to_text = self.passage_embedding_store.get_hash_id_to_text()
        all_hash_id_to_text = {**entity_hash_id_to_text, **passage_hash_id_to_text}
        
        passage_hash_ids = set(passage_hash_id_to_text.keys())
        
        for hash_id, text in all_hash_id_to_text.items():
            if hash_id not in existing_nodes:
                self.graph.add_vertex(name=hash_id, content=text)
        
        self.node_name_to_vertex_idx = {v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()}   
        self.passage_node_indices = [
            self.node_name_to_vertex_idx[passage_id] 
            for passage_id in passage_hash_ids 
            if passage_id in self.node_name_to_vertex_idx
        ]

    def add_edges(self):
        edges = []
        weights = []
        
        for node_hash_id, node_to_node_stats in self.node_to_node_stats.items():
            for neighbor_hash_id, weight in node_to_node_stats.items():
                if node_hash_id == neighbor_hash_id:
                    continue
                edges.append((node_hash_id, neighbor_hash_id))
                weights.append(weight)
        self.graph.add_edges(edges)
        self.graph.es['weight'] = weights

    def add_entity_to_passage_edges(self, passage_hash_id_to_entities):
        passage_to_entity_count ={} 
        passage_to_all_score = defaultdict(int)
        for passage_hash_id, entities in passage_hash_id_to_entities.items():
            passage = self.passage_embedding_store.hash_id_to_text[passage_hash_id]
            for entity in entities:
                entity_hash_id = self.entity_embedding_store.text_to_hash_id[entity]
                coref_bonus = (
                    self.coref_passage_entity_counts.get(passage_hash_id, {}).get(entity, 0)
                    if self.config.enable_attention_coref
                    else 0
                )
                count = passage.count(entity) + coref_bonus
                if count <= 0 and self.config.enable_attention_coref:
                    count = 1
                passage_to_entity_count[(passage_hash_id, entity_hash_id)] = count
                passage_to_all_score[passage_hash_id] += count
        for (passage_hash_id, entity_hash_id), count in passage_to_entity_count.items():
            denom = passage_to_all_score[passage_hash_id]
            score = (count / denom) if denom > 0 else 0.0
            self.node_to_node_stats[passage_hash_id][entity_hash_id] = score

    def extract_nodes_and_edges(self, existing_passage_hash_id_to_entities, existing_sentence_to_entities):
        entity_nodes = set()
        sentence_nodes = set()
        passage_hash_id_to_entities = defaultdict(set)
        entity_to_sentence= defaultdict(set)
        sentence_to_entity = defaultdict(set)
        for passage_hash_id, entities in existing_passage_hash_id_to_entities.items():
            for entity in entities:
                entity_nodes.add(entity)
                passage_hash_id_to_entities[passage_hash_id].add(entity)
        for sentence,entities in existing_sentence_to_entities.items():
            sentence_nodes.add(sentence)
            for entity in entities:
                entity_to_sentence[entity].add(sentence)
                sentence_to_entity[sentence].add(entity)
        return entity_nodes, sentence_nodes, passage_hash_id_to_entities, entity_to_sentence, sentence_to_entity

    def merge_ner_results(self, existing_passage_hash_id_to_entities, existing_sentence_to_entities, new_passage_hash_id_to_entities, new_sentence_to_entities):
        existing_passage_hash_id_to_entities.update(new_passage_hash_id_to_entities)
        existing_sentence_to_entities.update(new_sentence_to_entities)
        return existing_passage_hash_id_to_entities, existing_sentence_to_entities

    def save_ner_results(self, existing_passage_hash_id_to_entities, existing_sentence_to_entities):
        payload = {
            "passage_hash_id_to_entities": existing_passage_hash_id_to_entities,
            "sentence_to_entities": existing_sentence_to_entities,
        }
        if self.config.enable_attention_coref:
            payload["coref_passage_entity_counts"] = self.coref_passage_entity_counts
            payload["sentence_to_contextual_text"] = self.sentence_to_contextual_text
            payload["sentence_to_passage_ids"] = self.sentence_to_passage_ids
        with open(self.ner_results_path, "w") as f:
            json.dump(payload, f)
