"""Shared data structures, text normalization, and accelerator/encoder wrappers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import re
import string
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

@dataclass
class Passage:
    doc_id: str
    title: str
    text: str
    env_id: str
    valid_envs: Set[str] = field(default_factory=set)
    source_qid: str = ""


@dataclass
class QAExample:
    qid: str
    dataset: str
    env_id: str
    question: str
    answers: List[str]
    is_answerable: bool
    question_type: str
    num_hops: int
    gold_doc_ids: Set[str]
    candidate_passages: List[Passage] = field(default_factory=list)


@dataclass
class ContextStateV2:
    macro_cluster_probs: np.ndarray
    top_macro_clusters: List[int]
    reasoning_regime: str  # "direct_comparison", "bridge_comparison", "deep_multi_hop", "single_bridge"
    query_vector: np.ndarray
    macro_coherence: float


@dataclass
class InhibitoryGateV2:
    active_dense_vec: np.ndarray
    orth_residual_vec: np.ndarray
    lexical_query: str
    bridge_entities: List[str]
    all_discovered_bridges: List[str]
    trap_doc_indices: List[int]
    suppression_weight: float
    lateral_branch_penalty: float


@dataclass
class ScoredPassage:
    passage: Passage
    doc_idx: int
    raw_score: float
    intrusion_penalty: float
    net_score: float
    calibrated_z: float
    hop_source: str = "cycle_1"


@dataclass
class RetrievalTraceV2:
    final_passages: List[ScoredPassage]
    cycle_1_doc_ids: List[str]
    final_doc_ids: List[str]
    top28_pool_indices: List[int]
    top28_synaptic_scores: List[float]
    discovered_bridges: List[str]
    verified_direct_comp: bool
    verified_dual_branch: bool
    cycles_executed: int
    latency_ms: float
    pre_gate_top_distractor_score: float
    pre_gate_min_gold_score: float
    post_gate_top_distractor_score: float
    post_gate_min_gold_score: float
    pruned_gold_ids_at_5: Set[str]
    pre_top5_gold_ids: Set[str]
    abstain_predicted: bool
    evidence_confidence: float

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNC_TABLE = str.maketrans({ch: " " for ch in string.punctuation})
_PROPER_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9\-']*(?:\s+(?:of|the|de|von|van|and|&|[A-Z][a-zA-Z0-9\-']*))*\b")
_QUOTED_SPAN_RE = re.compile(r'"([^"\n]{3,60})"')
_PAREN_DISAMBIG_RE = re.compile(r"\s*\([^)]*\)\s*$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "of", "off", "over", "under", "and", "or", "but",
    "as", "such", "that", "this", "these", "those", "it", "its", "he", "she",
    "they", "his", "her", "their", "them", "him", "who", "whom", "whose",
    "which", "what", "where", "when", "why", "how", "also", "most", "more",
    "other", "some", "many", "First", "Second", "Third", "However", "Although",
    "While", "After", "Before", "During", "Since", "Between", "Among", "Under",
}
STOPWORDS_LOWER = {w.lower() for w in STOPWORDS}
MONTHS_LOWER = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}


def normalize_answer(text: str) -> str:
    """Lowercase text, strip punctuation and English articles, and collapse whitespace."""
    cleaned = text.lower().translate(_PUNC_TABLE)
    cleaned = _ARTICLES_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def tokenize_bm25(text: str) -> List[str]:
    """Tokenize normalized text into non-stopword terms of length >= 2 for BM25."""
    return [token for token in normalize_answer(text).split() if len(token) >= 2 and token not in STOPWORDS_LOWER]


def canonical_passage_hash(title: str, text: str) -> str:
    """Create a deterministic content hash used to deduplicate identical passages."""
    key = f"{normalize_answer(title)}||{normalize_answer(text)}"
    return "doc_" + hashlib.md5(key.encode("utf-8")).hexdigest()[:16]


def split_passage_sentences(text: str, max_sents: int = 8) -> List[str]:
    """Split a passage into at most `max_sents` sentences, merging very short fragments."""
    raw_sentences = [segment.strip() for segment in _SENT_SPLIT_RE.split(text.strip()) if segment.strip()]
    if not raw_sentences:
        return [text.strip() or "EMPTY"]
    merged_sentences: List[str] = []
    for segment in raw_sentences:
        if merged_sentences and len(segment) < 28:
            merged_sentences[-1] = f"{merged_sentences[-1]} {segment}"
        else:
            merged_sentences.append(segment)
    if len(merged_sentences) > max_sents:
        head = merged_sentences[: max_sents - 1]
        tail = " ".join(merged_sentences[max_sents - 1 :])
        merged_sentences = head + [tail]
    return merged_sentences


def extract_passage_entities(title: str, text: str) -> Tuple[List[str], List[str]]:
    """Extract normalized title entities and capitalized/quoted body entities from a passage."""
    title_entities: List[str] = []
    clean_title = normalize_answer(title)
    if clean_title and len(clean_title) >= 2:
        title_entities.append(clean_title)
    base_title = normalize_answer(_PAREN_DISAMBIG_RE.sub("", title))
    if base_title and len(base_title) >= 2 and base_title != clean_title:
        title_entities.append(base_title)

    body_entities: Set[str] = set()
    full_text = f"{title}. {text}" if title else text
    for proper_span in _PROPER_SPAN_RE.findall(full_text):
        raw_entity = proper_span.strip()
        if raw_entity in STOPWORDS or len(raw_entity) < 3:
            continue
        words = raw_entity.split()
        while words and words[0].lower() in STOPWORDS_LOWER:
            words = words[1:]
        if not words:
            continue
        normalized_entity = normalize_answer(" ".join(words))
        if (
            not normalized_entity
            or len(normalized_entity) < 3
            or normalized_entity in STOPWORDS_LOWER
            or normalized_entity in MONTHS_LOWER
            or normalized_entity.isdigit()
        ):
            continue
        body_entities.add(normalized_entity)

    for quoted_span in _QUOTED_SPAN_RE.findall(full_text):
        normalized_quote = normalize_answer(quoted_span)
        if normalized_quote and 3 <= len(normalized_quote) <= 55 and not normalized_quote.isdigit():
            body_entities.add(normalized_quote)

    return title_entities, list(body_entities)

def detect_accelerators() -> Tuple[torch.device, torch.dtype, bool, torch.device, str]:
    """
    Detect available hardware and return `(nn_device, nn_dtype, use_xla, graph_sparse_device, hw_description)`.
      - Dense Transformers (bi-encoder, span reader, cross-encoder) run on `nn_device` (CUDA / TPU / CPU).
      - Sparse CSR BM25 and graph Personalized PageRank run on `graph_sparse_device` (CUDA or multi-core CPU).
    """
    import os as _os

    if torch.cuda.is_available():
        cuda_device = torch.device("cuda")
        return cuda_device, torch.float16, False, cuda_device, f"CUDA GPU ({torch.cuda.get_device_name(0)})"

    _os.environ.setdefault("PJRT_DEVICE", "TPU")
    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        xla_device = xm.xla_device()
        # Verify XLA device allocation and synchronization before proceeding.
        probe_tensor = torch.ones((2, 2), dtype=torch.bfloat16, device=xla_device) @ torch.ones((2, 2), dtype=torch.bfloat16, device=xla_device)
        xm.mark_step()
        _ = float(probe_tensor.float().cpu()[0, 0])
        num_threads = min(32, max(4, (_os.cpu_count() or 16) // 2))
        torch.set_num_threads(num_threads)
        return xla_device, torch.bfloat16, True, torch.device("cpu"), f"TPU XLA ({xla_device}, BF16) + {num_threads}-Thread CPU"
    except Exception as exc:
        num_threads = min(48, max(4, _os.cpu_count() or 16))
        torch.set_num_threads(num_threads)
        return torch.device("cpu"), torch.bfloat16, False, torch.device("cpu"), f"Multi-Core CPU BF16 ({num_threads} threads; XLA unavailable: {exc})"


def _xla_mark_step(use_xla: bool) -> None:
    if use_xla:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        xm.mark_step()


class StaticShapeBiEncoder:
    """
    Bitwise-equivalent BGE CLS-pooling Bi-Encoder (`BAAI/bge-base-en-v1.5`) using fixed
    `(batch_size, max_length)` tensor shapes for zero-recompilation TPU v5e / GPU inference.
    """

    def __init__(self, model_name: str, nn_device: torch.device, nn_dtype: torch.dtype, use_xla: bool):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name)
        if nn_device.type != "cpu":
            self.model = self.model.to(dtype=nn_dtype).to(nn_device)
        self.model.eval()
        self.nn_device = nn_device
        self.nn_dtype = nn_dtype
        self.use_xla = use_xla

    def encode(
        self,
        texts: List[str],
        batch_size: int = 256,
        max_length: int = 256,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        encoded_batches: List[np.ndarray] = []
        total_texts = len(texts)
        for batch_start in range(0, total_texts, batch_size):
            batch_texts = texts[batch_start : batch_start + batch_size]
            actual_batch_size = len(batch_texts)
            if self.use_xla and actual_batch_size < batch_size:
                batch_texts = batch_texts + [batch_texts[0]] * (batch_size - actual_batch_size)

            tokenized = self.tokenizer(
                batch_texts,
                padding="max_length" if self.use_xla else True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            model_inputs = {key: val.to(self.nn_device) for key, val in tokenized.items()}
            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        outputs = self.model(**model_inputs)
                else:
                    outputs = self.model(**model_inputs)
                cls_embeddings = outputs.last_hidden_state[:, 0].float()
                if normalize_embeddings:
                    cls_embeddings = torch.nn.functional.normalize(cls_embeddings, p=2, dim=-1)
                _xla_mark_step(self.use_xla)
                batch_embeddings = cls_embeddings.cpu().numpy()[:actual_batch_size]
                _xla_mark_step(self.use_xla)
            encoded_batches.append(batch_embeddings)

        return np.concatenate(encoded_batches, axis=0).astype(np.float32)


class StaticShapeCrossEncoder:
    """
    Bitwise-equivalent Sequence-Classification Cross-Encoder (`BAAI/bge-reranker-base`, raw Identity logits)
    using fixed `(batch_size, max_length)` shapes for single-compile TPU v5e MXU throughput.
    """

    def __init__(self, model_name: str, max_length: int, nn_device: torch.device, nn_dtype: torch.dtype, use_xla: bool):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        if nn_device.type != "cpu":
            self.model = self.model.to(dtype=nn_dtype).to(nn_device)
        self.model.eval()
        self.max_length = max_length
        self.nn_device = nn_device
        self.nn_dtype = nn_dtype
        self.use_xla = use_xla

    def predict(
        self,
        pairs: List[Tuple[str, str]],
        batch_size: int = 512,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)

        score_batches: List[np.ndarray] = []
        for batch_start in range(0, len(pairs), batch_size):
            batch_pairs = pairs[batch_start : batch_start + batch_size]
            actual_batch_size = len(batch_pairs)
            if self.use_xla and actual_batch_size < batch_size:
                batch_pairs = batch_pairs + [batch_pairs[0]] * (batch_size - actual_batch_size)

            query_texts = [pair[0] for pair in batch_pairs]
            doc_texts = [pair[1] for pair in batch_pairs]
            tokenized = self.tokenizer(
                query_texts,
                doc_texts,
                padding="max_length" if self.use_xla else True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            model_inputs = {key: val.to(self.nn_device) for key, val in tokenized.items()}
            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        logits = self.model(**model_inputs).logits.squeeze(-1).float()
                else:
                    logits = self.model(**model_inputs).logits.squeeze(-1).float()
                _xla_mark_step(self.use_xla)
                batch_scores = logits.cpu().numpy()[:actual_batch_size]
                _xla_mark_step(self.use_xla)
            score_batches.append(batch_scores)

        return np.concatenate(score_batches, axis=0).astype(np.float32)

@dataclass
class VerifiedSubQueryV32:
    text: str
    slot_answer: str
    confidence: float
    source_doc_idx: int
    cycle_idx: int
    slot_id: int
    is_deep_chain: bool


@dataclass
class RetrievalTraceV32:
    final_passages: List[ScoredPassage]
    cycle_1_doc_ids: List[str]
    final_doc_ids: List[str]
    pool_indices: List[int]
    pool_synaptic_scores: List[float]
    pool_cycle_pots: np.ndarray
    instantiated_subqueries: List[str]
    verified_subqueries: List[VerifiedSubQueryV32]
    ordered_bridges: List[str]
    neural_link_pairs: List[Tuple[int, int]]
    is_decomposed: bool
    num_dag_nodes: int
    num_dag_layers: int
    verified_direct_comp: bool
    verified_dual_branch: bool
    cycles_executed: int
    latency_ms: float
    pre_gate_top_distractor_score: float
    pre_gate_min_gold_score: float
    post_gate_top_distractor_score: float
    post_gate_min_gold_score: float
    pruned_gold_ids_at_5: Set[str]
    pre_top5_gold_ids: Set[str]
    abstain_predicted: bool
    evidence_confidence: float
