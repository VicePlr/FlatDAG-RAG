"""Stage 2: Clustering (unsupervised topic clustering and coarse passage gist vectors)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from .types import ContextStateV2


class MacroContextClusterer:
    """
    Groups corpus passages into unsupervised spherical k-means topic clusters and builds
    coarse gist vectors (`0.65 * doc_embedding + 0.35 * cluster_centroid`) for optional
    context-mismatch gating.
    """

    COMP_CUES = (
        "both ", "same ", "older", "younger", "earlier", "later", "first,", "first ",
        "more ", "less ", "between ", " or ", "taller", "shorter", "larger", "smaller",
    )
    PERSON_ROLE_BRIDGES = (
        "has the director", "director of", "who directed", "directed by",
        "mother", "father", "spouse", "husband", "wife", "child of", "son of", "daughter of",
        "composer of", "who composed", "composed by", "author of", "who wrote", "written by",
        "founder of", "founded by", "producer of", "creator of", "performer of", "cast member",
        "leader of", "ruler of", "president of", "mayor of", "governor of",
    )

    def __init__(self, num_macro_clusters: int = 48, temperature: float = 14.0, seed: int = 42):
        self.num_macro_clusters = num_macro_clusters
        self.temperature = temperature
        self.seed = seed
        self.centroids_t: Optional[torch.Tensor] = None
        self.doc_cluster_ids_t: Optional[torch.Tensor] = None
        self.doc_gist_embs_t: Optional[torch.Tensor] = None

    def fit_unsupervised_macro_fields(self, doc_embs_t: torch.Tensor, num_iters: int = 18) -> None:
        """Fit spherical k-means centroids over document embeddings and compute coarse gist vectors."""
        num_docs, _ = doc_embs_t.shape
        num_clusters = min(self.num_macro_clusters, max(2, num_docs // 20))
        rng_generator = torch.Generator(device="cpu")
        rng_generator.manual_seed(self.seed)
        init_indices = torch.randperm(num_docs, generator=rng_generator)[:num_clusters].to(doc_embs_t.device)
        centroids = doc_embs_t[init_indices].clone()

        with torch.no_grad():
            for _ in range(num_iters):
                doc_centroid_sims = torch.matmul(doc_embs_t, centroids.T)
                cluster_assignments = torch.argmax(doc_centroid_sims, dim=1)
                assignment_mask = torch.zeros((num_clusters, num_docs), dtype=doc_embs_t.dtype, device=doc_embs_t.device)
                assignment_mask.scatter_(0, cluster_assignments.unsqueeze(0), 1.0)
                cluster_counts = assignment_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                updated_centroids = torch.matmul(assignment_mask, doc_embs_t) / cluster_counts
                centroids = updated_centroids / torch.norm(updated_centroids, dim=1, keepdim=True).clamp(min=1e-6)

            final_sims = torch.matmul(doc_embs_t, centroids.T)
            final_assignments = torch.argmax(final_sims, dim=1)
            # Blend each passage embedding with its assigned topic centroid to form a coarse gist vector.
            coarse_gist = 0.65 * doc_embs_t + 0.35 * centroids[final_assignments]
            coarse_gist = coarse_gist / torch.norm(coarse_gist, dim=1, keepdim=True).clamp(min=1e-6)

        self.centroids_t = centroids
        self.doc_cluster_ids_t = final_assignments
        self.doc_gist_embs_t = coarse_gist

    @classmethod
    def infer_reasoning_regime(cls, question: str, enable_ach_switch: bool = True) -> str:
        """Classify surface question phrasing into a coarse reasoning category."""
        question_lower = question.lower()
        has_comparison_cue = any(cue in question_lower for cue in cls.COMP_CUES)
        if has_comparison_cue:
            if enable_ach_switch and any(bridge in question_lower for bridge in cls.PERSON_ROLE_BRIDGES):
                return "bridge_comparison"
            return "direct_comparison" if enable_ach_switch else "entity_comparison"
        num_relative_clauses = sum(
            question_lower.count(marker) for marker in (" who ", " where ", " which ", " whose ", " that ", " whom ")
        )
        if num_relative_clauses >= 2 or len(question_lower.split()) >= 17:
            return "deep_multi_hop"
        return "single_bridge"

    def encode_situation_batch(
        self,
        questions: List[str],
        q_vecs_np: np.ndarray,
        device: torch.device,
        enable_ach_switch: bool = True,
    ) -> List[ContextStateV2]:
        """Compute topic-cluster probability distributions for a batch of query embeddings."""
        assert self.centroids_t is not None
        with torch.no_grad():
            query_tensor = torch.from_numpy(q_vecs_np).to(device, dtype=torch.float32)
            query_centroid_sims = torch.matmul(query_tensor, self.centroids_t.T)
            cluster_probs = torch.softmax(self.temperature * query_centroid_sims, dim=1).cpu().numpy()
            top_cluster_indices = (
                torch.topk(query_centroid_sims, k=min(5, self.centroids_t.shape[0]), dim=1).indices.cpu().tolist()
            )
            max_cluster_sim = query_centroid_sims.max(dim=1).values.cpu().numpy()

        return [
            ContextStateV2(
                macro_cluster_probs=cluster_probs[query_idx],
                top_macro_clusters=top_cluster_indices[query_idx],
                reasoning_regime=self.infer_reasoning_regime(question_text, enable_ach_switch=enable_ach_switch),
                query_vector=q_vecs_np[query_idx],
                macro_coherence=float(max_cluster_sim[query_idx]),
            )
            for query_idx, question_text in enumerate(questions)
        ]
