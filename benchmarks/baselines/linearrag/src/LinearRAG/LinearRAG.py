from LinearRAG.embedding_store import EmbeddingStore
from LinearRAG.ner import SpacyNER
from LinearRAG.utils import min_max_normalize
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import igraph as ig
import json
import logging
import math
import numpy as np
import os
import re
import time
import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)


class LinearRAG:
    """Official LinearRAG implementation (SpaCy NER + Tri-Graph + Iterative Entity Activation + PPR)."""

    def __init__(self, global_config):
        self.config = global_config
        logger.info(f"Initializing LinearRAG with config: {self.config}")
        self.dataset_name = global_config.dataset_name
        self.load_embedding_store()
        self.llm_model = self.config.llm_model
        self.spacy_ner = SpacyNER(self.config.spacy_model)
        self.graph = ig.Graph(directed=False)

    def load_embedding_store(self):
        base_dir = os.path.join(self.config.working_dir, self.dataset_name)
        self.passage_embedding_store = EmbeddingStore(
            self.config.embedding_model,
            db_filename=os.path.join(base_dir, "passage_embedding.parquet"),
            batch_size=self.config.batch_size,
            namespace="passage",
        )
        self.entity_embedding_store = EmbeddingStore(
            self.config.embedding_model,
            db_filename=os.path.join(base_dir, "entity_embedding.parquet"),
            batch_size=self.config.batch_size,
            namespace="entity",
        )
        self.sentence_embedding_store = EmbeddingStore(
            self.config.embedding_model,
            db_filename=os.path.join(base_dir, "sentence_embedding.parquet"),
            batch_size=self.config.batch_size,
            namespace="sentence",
        )

    def load_existing_data(self, passage_hash_ids):
        self.ner_results_path = os.path.join(self.config.working_dir, self.dataset_name, "ner_results.json")
        if os.path.exists(self.ner_results_path):
            with open(self.ner_results_path, "r", encoding="utf-8") as f:
                existing_ner_results = json.load(f)
            existing_passage_hash_id_to_entities = existing_ner_results["passage_hash_id_to_entities"]
            existing_sentence_to_entities = existing_ner_results["sentence_to_entities"]
            existing_passage_hash_ids = set(existing_passage_hash_id_to_entities.keys())
            new_passage_hash_ids = set(passage_hash_ids) - existing_passage_hash_ids
            return existing_passage_hash_id_to_entities, existing_sentence_to_entities, new_passage_hash_ids
        return {}, {}, passage_hash_ids

    def qa(self, questions):
        retrieval_results = self.retrieve(questions)
        system_prompt = (
            'As an advanced reading comprehension assistant, your task is to analyze text passages and '
            'corresponding questions meticulously. Your response start after "Thought: ", where you will '
            'methodically break down the reasoning process, illustrating how you arrive at conclusions. '
            'Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations.'
        )
        all_messages = []
        for retrieval_result in retrieval_results:
            question = retrieval_result["question"]
            prompt_user = "".join(f"{p}\n" for p in retrieval_result["sorted_passage"])
            prompt_user += f"Question: {question}\n Thought: "
            all_messages.append([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_user},
            ])
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            all_qa_results = list(tqdm(
                executor.map(self.llm_model.infer, all_messages),
                total=len(all_messages),
                desc="QA Reading (Parallel)",
            ))
        for qa_result, question_info in zip(all_qa_results, retrieval_results):
            try:
                pred_ans = qa_result.split("Answer:")[1].strip()
            except Exception:
                pred_ans = qa_result
            question_info["pred_answer"] = pred_ans
        return retrieval_results

    def retrieve(self, questions):
        self.entity_hash_ids = list(self.entity_embedding_store.hash_id_to_text.keys())
        self.entity_embeddings = np.array(self.entity_embedding_store.embeddings)
        self.passage_hash_ids = list(self.passage_embedding_store.hash_id_to_text.keys())
        self.passage_embeddings = np.array(self.passage_embedding_store.embeddings)
        self.sentence_hash_ids = list(self.sentence_embedding_store.hash_id_to_text.keys())
        self.sentence_embeddings = np.array(self.sentence_embedding_store.embeddings)
        self.node_name_to_vertex_idx = {v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()}
        self.vertex_idx_to_node_name = {v.index: v["name"] for v in self.graph.vs if "name" in v.attributes()}

        retrieval_results = []
        for question_info in tqdm(questions, desc="Retrieving"):
            question = question_info["question"]
            question_embedding = self.config.embedding_model.encode(
                question, normalize_embeddings=True, show_progress_bar=False, batch_size=self.config.batch_size
            )
            seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores = self.get_seed_entities(question)
            if len(seed_entities) != 0:
                sorted_passage_hash_ids, sorted_passage_scores = self.graph_search_with_seed_entities(
                    question, question_embedding, seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores
                )
                final_passage_hash_ids = sorted_passage_hash_ids[: self.config.retrieval_top_k]
                final_passage_scores = sorted_passage_scores[: self.config.retrieval_top_k]
                final_passages = [self.passage_embedding_store.hash_id_to_text[pid] for pid in final_passage_hash_ids]
            else:
                sorted_passage_indices, sorted_passage_scores = self.dense_passage_retrieval(question_embedding)
                final_passage_indices = sorted_passage_indices[: self.config.retrieval_top_k]
                final_passage_scores = sorted_passage_scores[: self.config.retrieval_top_k]
                final_passages = [self.passage_embedding_store.texts[idx] for idx in final_passage_indices]

            retrieval_results.append({
                "question": question,
                "sorted_passage": final_passages,
                "sorted_passage_scores": final_passage_scores,
                "gold_answer": question_info["answer"],
            })
        return retrieval_results

    def graph_search_with_seed_entities(
        self, question, question_embedding, seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores
    ):
        entity_weights, actived_entities = self.calculate_entity_scores(
            question_embedding, seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores
        )
        passage_weights = self.calculate_passage_scores(question, question_embedding, actived_entities)
        node_weights = entity_weights + passage_weights
        return self.run_ppr(node_weights)

    def run_ppr(self, node_weights):
        reset_prob = np.where(np.isnan(node_weights) | (node_weights < 0), 0, node_weights)
        pagerank_scores = self.graph.personalized_pagerank(
            vertices=range(len(self.node_name_to_vertex_idx)),
            damping=self.config.damping,
            directed=False,
            weights="weight",
            reset=reset_prob,
            implementation="prpack",
        )
        doc_scores = np.array([pagerank_scores[idx] for idx in self.passage_node_indices])
        sorted_indices = np.argsort(doc_scores)[::-1]
        sorted_passage_scores = doc_scores[sorted_indices]
        sorted_passage_hash_ids = [
            self.vertex_idx_to_node_name[self.passage_node_indices[i]] for i in sorted_indices
        ]
        return sorted_passage_hash_ids, sorted_passage_scores.tolist()

    def calculate_entity_scores(
        self, question_embedding, seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores
    ):
        actived_entities = {}
        entity_weights = np.zeros(len(self.graph.vs["name"]))
        for seed_idx, _seed_ent, seed_hash, seed_score in zip(
            seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores
        ):
            actived_entities[seed_hash] = (seed_idx, seed_score, 1)
            entity_weights[self.node_name_to_vertex_idx[seed_hash]] = seed_score

        used_sentence_hash_ids = set()
        current_entities = actived_entities.copy()
        iteration = 1
        while len(current_entities) > 0 and iteration < self.config.max_iterations:
            new_entities = {}
            for entity_hash_id, (_entity_id, entity_score, _tier) in current_entities.items():
                if entity_score < self.config.iteration_threshold:
                    continue
                sentence_hash_ids = [
                    sid for sid in self.entity_hash_id_to_sentence_hash_ids[entity_hash_id] if sid not in used_sentence_hash_ids
                ]
                if not sentence_hash_ids:
                    continue
                sentence_indices = [self.sentence_embedding_store.hash_id_to_idx[sid] for sid in sentence_hash_ids]
                sentence_embeddings = self.sentence_embeddings[sentence_indices]
                q_emb = question_embedding.reshape(-1, 1) if len(question_embedding.shape) == 1 else question_embedding
                sentence_similarities = np.dot(sentence_embeddings, q_emb).flatten()
                top_sent_indices = np.argsort(sentence_similarities)[::-1][: self.config.top_k_sentence]
                for top_idx in top_sent_indices:
                    top_sent_hash = sentence_hash_ids[top_idx]
                    top_sent_score = sentence_similarities[top_idx]
                    used_sentence_hash_ids.add(top_sent_hash)
                    for next_ent_hash in self.sentence_hash_id_to_entity_hash_ids[top_sent_hash]:
                        next_score = entity_score * top_sent_score
                        if next_score < self.config.iteration_threshold:
                            continue
                        next_node_idx = self.node_name_to_vertex_idx[next_ent_hash]
                        entity_weights[next_node_idx] += next_score
                        new_entities[next_ent_hash] = (next_node_idx, next_score, iteration + 1)
            actived_entities.update(new_entities)
            current_entities = new_entities.copy()
            iteration += 1
        return entity_weights, actived_entities

    def calculate_passage_scores(self, question, question_embedding, actived_entities):
        passage_weights = np.zeros(len(self.graph.vs["name"]))
        dpr_passage_indices, dpr_passage_scores = self.dense_passage_retrieval(question_embedding)
        dpr_passage_scores = min_max_normalize(dpr_passage_scores)

        for i, dpr_passage_index in enumerate(dpr_passage_indices):
            total_entity_bonus = 0.0
            passage_hash_id = self.passage_embedding_store.hash_ids[dpr_passage_index]
            dpr_passage_score = dpr_passage_scores[i]
            passage_text_lower = self.passage_embedding_store.hash_id_to_text[passage_hash_id].lower()
            for entity_hash_id, (_entity_id, entity_score, tier) in actived_entities.items():
                entity_lower = self.entity_embedding_store.hash_id_to_text[entity_hash_id].lower()
                entity_occurrences = passage_text_lower.count(entity_lower)
                if entity_occurrences > 0:
                    denom = tier if tier >= 1 else 1
                    total_entity_bonus += entity_score * math.log(1 + entity_occurrences) / denom

            passage_score = self.config.passage_ratio * dpr_passage_score + math.log(1 + total_entity_bonus)
            passage_node_idx = self.node_name_to_vertex_idx[passage_hash_id]
            passage_weights[passage_node_idx] = passage_score * self.config.passage_node_weight
        return passage_weights

    def dense_passage_retrieval(self, question_embedding):
        question_emb = question_embedding.reshape(1, -1)
        sims = np.dot(self.passage_embeddings, question_emb.T).flatten()
        sorted_indices = np.argsort(sims)[::-1]
        return sorted_indices, sims[sorted_indices].tolist()

    def get_seed_entities(self, question):
        question_entities = list(self.spacy_ner.question_ner(question))
        if len(question_entities) == 0:
            return [], [], [], []
        q_ent_embs = self.config.embedding_model.encode(
            question_entities, normalize_embeddings=True, show_progress_bar=False, batch_size=self.config.batch_size
        )
        similarities = np.dot(self.entity_embeddings, q_ent_embs.T)
        seed_indices, seed_texts, seed_hash_ids, seed_scores = [], [], [], []
        for q_idx in range(len(question_entities)):
            ent_scores = similarities[:, q_idx]
            best_idx = int(np.argmax(ent_scores))
            best_hash = self.entity_hash_ids[best_idx]
            seed_indices.append(best_idx)
            seed_texts.append(self.entity_embedding_store.hash_id_to_text[best_hash])
            seed_hash_ids.append(best_hash)
            seed_scores.append(ent_scores[best_idx])
        return seed_indices, seed_texts, seed_hash_ids, seed_scores

    def index(self, passages):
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
        existing_p2e, existing_s2e, new_passage_hash_ids = self.load_existing_data(hash_id_to_passage.keys())

        t_ner0 = time.perf_counter()
        if len(new_passage_hash_ids) > 0:
            new_hash_id_to_passage = {k: hash_id_to_passage[k] for k in new_passage_hash_ids}
            new_p2e, new_s2e = self.spacy_ner.batch_ner(new_hash_id_to_passage, self.config.max_workers)
            self.merge_ner_results(existing_p2e, existing_s2e, new_p2e, new_s2e)
        self.save_ner_results(existing_p2e, existing_s2e)
        _sync()
        spacy_ner_sec = time.perf_counter() - t_ner0

        t_ext0 = time.perf_counter()
        entity_nodes, sentence_nodes, passage_hash_id_to_entities, self.entity_to_sentence, self.sentence_to_entity = (
            self.extract_nodes_and_edges(existing_p2e, existing_s2e)
        )
        extract_sec = time.perf_counter() - t_ext0

        t_s0 = time.perf_counter()
        self.sentence_embedding_store.insert_text(list(sentence_nodes))
        _sync()
        sentence_embed_sec = time.perf_counter() - t_s0

        t_e0 = time.perf_counter()
        self.entity_embedding_store.insert_text(list(entity_nodes))
        _sync()
        entity_embed_sec = time.perf_counter() - t_e0

        t_g0 = time.perf_counter()
        self.entity_hash_id_to_sentence_hash_ids = {
            self.entity_embedding_store.text_to_hash_id[ent]: [
                self.sentence_embedding_store.text_to_hash_id[s] for s in sents
            ]
            for ent, sents in self.entity_to_sentence.items()
        }
        self.sentence_hash_id_to_entity_hash_ids = {
            self.sentence_embedding_store.text_to_hash_id[sent]: [
                self.entity_embedding_store.text_to_hash_id[e] for e in ents
            ]
            for sent, ents in self.sentence_to_entity.items()
        }
        self.add_entity_to_passage_edges(passage_hash_id_to_entities)
        self.add_adjacent_passage_edges()
        self.augment_graph()
        if not getattr(self.config, "skip_graphml_export", False):
            output_graphml_path = os.path.join(self.config.working_dir, self.dataset_name, "LinearRAG.graphml")
            os.makedirs(os.path.dirname(output_graphml_path), exist_ok=True)
            self.graph.write_graphml(output_graphml_path)
        _sync()

        self.last_index_timings = {
            "total_index_sec": round(time.perf_counter() - t_all0, 3),
            "passage_embed_sec": round(passage_embed_sec, 3),
            "spacy_ner_sec": round(spacy_ner_sec, 3),
            "sentence_embed_sec": round(sentence_embed_sec, 3),
            "entity_embed_sec": round(entity_embed_sec, 3),
            "graph_build_sec": round(extract_sec + (time.perf_counter() - t_g0), 3),
        }

    def add_adjacent_passage_edges(self):
        passage_id_to_text = self.passage_embedding_store.get_hash_id_to_text()
        index_pattern = re.compile(r"^(\d+):")
        indexed_items = [
            (int(match.group(1)), node_key)
            for node_key, text in passage_id_to_text.items()
            if (match := index_pattern.match(text.strip()))
        ]
        indexed_items.sort(key=lambda x: x[0])
        for i in range(len(indexed_items) - 1):
            self.node_to_node_stats[indexed_items[i][1]][indexed_items[i + 1][1]] = 1.0

    def augment_graph(self):
        self.add_nodes()
        self.add_edges()

    def add_nodes(self):
        existing_nodes = {v["name"]: v for v in self.graph.vs if "name" in v.attributes()}
        entity_hash_id_to_text = self.entity_embedding_store.get_hash_id_to_text()
        passage_hash_id_to_text = self.passage_embedding_store.get_hash_id_to_text()
        all_hash_id_to_text = {**entity_hash_id_to_text, **passage_hash_id_to_text}

        for hash_id, text in all_hash_id_to_text.items():
            if hash_id not in existing_nodes:
                self.graph.add_vertex(name=hash_id, content=text)

        self.node_name_to_vertex_idx = {v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()}
        self.passage_node_indices = [
            self.node_name_to_vertex_idx[pid]
            for pid in passage_hash_id_to_text.keys()
            if pid in self.node_name_to_vertex_idx
        ]

    def add_edges(self):
        edges, weights = [], []
        for node_hash_id, neighbors in self.node_to_node_stats.items():
            for neighbor_hash_id, weight in neighbors.items():
                if node_hash_id != neighbor_hash_id:
                    edges.append((node_hash_id, neighbor_hash_id))
                    weights.append(weight)
        self.graph.add_edges(edges)
        self.graph.es["weight"] = weights

    def add_entity_to_passage_edges(self, passage_hash_id_to_entities):
        passage_to_entity_count = {}
        passage_to_all_score = defaultdict(int)
        for passage_hash_id, entities in passage_hash_id_to_entities.items():
            passage = self.passage_embedding_store.hash_id_to_text[passage_hash_id]
            for entity in entities:
                entity_hash_id = self.entity_embedding_store.text_to_hash_id[entity]
                count = passage.count(entity)
                passage_to_entity_count[(passage_hash_id, entity_hash_id)] = count
                passage_to_all_score[passage_hash_id] += count
        for (passage_hash_id, entity_hash_id), count in passage_to_entity_count.items():
            denom = passage_to_all_score[passage_hash_id]
            self.node_to_node_stats[passage_hash_id][entity_hash_id] = (count / denom) if denom > 0 else 0.0

    def extract_nodes_and_edges(self, existing_p2e, existing_s2e):
        entity_nodes, sentence_nodes = set(), set()
        passage_hash_id_to_entities = defaultdict(set)
        entity_to_sentence = defaultdict(set)
        sentence_to_entity = defaultdict(set)
        for passage_hash_id, entities in existing_p2e.items():
            for entity in entities:
                entity_nodes.add(entity)
                passage_hash_id_to_entities[passage_hash_id].add(entity)
        for sentence, entities in existing_s2e.items():
            sentence_nodes.add(sentence)
            for entity in entities:
                entity_to_sentence[entity].add(sentence)
                sentence_to_entity[sentence].add(entity)
        return entity_nodes, sentence_nodes, passage_hash_id_to_entities, entity_to_sentence, sentence_to_entity

    def merge_ner_results(self, existing_p2e, existing_s2e, new_p2e, new_s2e):
        existing_p2e.update(new_p2e)
        existing_s2e.update(new_s2e)
        return existing_p2e, existing_s2e

    def save_ner_results(self, existing_p2e, existing_s2e):
        os.makedirs(os.path.dirname(self.ner_results_path), exist_ok=True)
        with open(self.ner_results_path, "w", encoding="utf-8") as f:
            json.dump(
                {"passage_hash_id_to_entities": existing_p2e, "sentence_to_entities": existing_s2e},
                f,
            )
