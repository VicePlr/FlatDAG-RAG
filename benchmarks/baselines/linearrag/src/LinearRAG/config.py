from dataclasses import dataclass, field
from LinearRAG.utils import LLM_Model
@dataclass
class LinearRAGConfig:
    dataset_name: str
    embedding_model: str = "all-mpnet-base-v2"
    llm_model: LLM_Model = None
    chunk_token_size: int = 1000
    chunk_overlap_token_size: int = 100
    spacy_model: str = "en_core_web_trf"
    working_dir: str = "./import"
    batch_size: int = 128
    max_workers: int = 16
    retrieval_top_k: int = 5
    max_iterations: int = 3
    top_k_sentence: int = 1
    passage_ratio: float = 1.5
    passage_node_weight: float = 0.05
    damping: float = 0.5
    iteration_threshold: float = 0.5
    use_vectorized_retrieval: bool = False  # True for vectorized matrix computation, False for BFS iteration
    enable_hybrid_attribute_fallback: bool = False
    attribute_keyword_boost: float = 0.25
    attribute_query_keywords: list[str] = field(default_factory=lambda: [
        "born", "birth", "where", "when", "located", "location", "founded", "founder",
        "died", "death", "nationality", "capital", "date", "year"
    ])
    enable_attention_coref: bool = False
    attention_coref_window_k: int = 4
    enable_subject_priority: bool = True
    enable_alias_unification: bool = False
    enable_coref_sentence_embedding: bool = False
    # Architecture 1: Query-Modulated Contextual-Edge Graph
    enable_contextual_edge_graph: bool = False
    contextual_ppr_pure_1stage: bool = False
    contextual_ee_scale_ratio: float = 0.45
    contextual_sent_sim_threshold: float = 0.32
    contextual_sent_sim_power: float = 3.0
    contextual_sent_passage_weight: float = 0.35
    residual_query_alpha: float = 0.30
    # Combined Anti-Attenuation Extensions (IDF Conductance + Orthogonal Residual + Frontier Shift + Multi-Scale Heat Diffusion)
    enable_idf_hub_gating: bool = False
    surgical_mega_hub_only: bool = False
    enable_orthogonal_query_residual: bool = False
    ortho_entity_alpha: float = 0.55
    ortho_q0_anchor_weight: float = 0.0
    enable_frontier_shifting: bool = False
    stepping_stone_keep: float = 0.68
    frontier_boost: float = 1.35
    tier_decay_rate: float = 0.22
    diffusion_mode: str = "ppr"  # "ppr", "heat", or "multiscale"
    heat_kernel_t: float = 3.5
    heat_kernel_mix: float = 0.40
    skip_graphml_export: bool = False