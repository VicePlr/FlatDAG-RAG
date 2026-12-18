"""Shared data structures, text normalization, and hardware-adaptive encoder wrappers for FlatDAG."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import re
import string
from typing import List, Set, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Standard Text Normalization Regexes
# ---------------------------------------------------------------------------

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNC_TABLE = str.maketrans({ch: " " for ch in string.punctuation})
_PAREN_DISAMBIG_RE = re.compile(r"\s*\([^)]*\)\s*$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass
class Passage:
    """Single corpus passage with a deterministic content-hash `doc_id`."""

    doc_id: str
    title: str
    text: str
    env_id: str
    valid_envs: Set[str] = field(default_factory=set)
    source_qid: str = ""


@dataclass
class QAExample:
    """Benchmark question with gold supporting passage IDs and acceptable answers."""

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
class ScoredPassage:
    """Retrieved passage together with its retrieval/reranking scores and originating cycle."""

    passage: Passage
    doc_idx: int
    raw_score: float
    net_score: float
    calibrated_z: float
    hop_source: str = "cycle_1"
    intrusion_penalty: float = 0.0


@dataclass
class VerifiedSubQuery:
    """A resolved DAG subquery whose `[SLOT_k]` placeholder was bound by an extracted span."""

    text: str
    slot_answer: str
    confidence: float
    source_doc_idx: int
    cycle_idx: int
    slot_id: int
    is_deep_chain: bool


@dataclass
class RetrievalTrace:
    """Full per-query retrieval output, candidate pool, DAG execution trace, and diagnostics."""

    final_passages: List[ScoredPassage]
    cycle_1_doc_ids: List[str]
    final_doc_ids: List[str]
    pool_indices: List[int]
    pool_scores: List[float]
    pool_cycle_pots: np.ndarray
    instantiated_subqueries: List[str]
    verified_subqueries: List[VerifiedSubQuery]
    ordered_bridges: List[str]
    neural_link_pairs: List[Tuple[int, int]]
    is_decomposed: bool
    num_dag_nodes: int
    num_dag_layers: int
    verified_direct_comp: bool
    verified_dual_branch: bool
    cycles_executed: int
    latency_ms: float
    abstain_predicted: bool
    evidence_confidence: float
    pre_gate_top_distractor_score: float = 0.0
    pre_gate_min_gold_score: float = 0.0
    post_gate_top_distractor_score: float = 0.0
    post_gate_min_gold_score: float = 0.0
    pruned_gold_ids_at_5: Set[str] = field(default_factory=set)
    pre_top5_gold_ids: Set[str] = field(default_factory=set)

    @property
    def pool_synaptic_scores(self) -> List[float]:
        """Backward-compatible alias for `pool_scores`."""
        return self.pool_scores


# Backward-compatible type aliases
VerifiedSubQueryV32 = VerifiedSubQuery
RetrievalTraceV32 = RetrievalTrace


# ---------------------------------------------------------------------------
# Text & Title Helpers (Zero Custom Stopword Lists, Zero Regex NER)
# ---------------------------------------------------------------------------


def normalize_answer(text: str) -> str:
    """Standard QA normalization: lowercase, strip punctuation and English articles, collapse whitespace."""
    cleaned = text.lower().translate(_PUNC_TABLE)
    cleaned = _ARTICLES_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def strip_title_disambiguation(title: str) -> str:
    """Remove trailing Wikipedia parenthetical disambiguation (e.g. 'Mercury (planet)' -> 'mercury')."""
    return normalize_answer(_PAREN_DISAMBIG_RE.sub("", title))


def extract_title_forms(title: str) -> List[str]:
    """Return normalized title forms (full title and disambiguation-stripped base title)."""
    forms: List[str] = []
    full = normalize_answer(title)
    if full and len(full) >= 2:
        forms.append(full)
    base = strip_title_disambiguation(title)
    if base and len(base) >= 2 and base != full:
        forms.append(base)
    return forms


def tokenize_bm25(text: str) -> List[str]:
    """Stopword-free BM25 tokenizer: returns normalized tokens of length >= 2 (Okapi IDF handles weighting)."""
    return [tok for tok in normalize_answer(text).split() if len(tok) >= 2]


def canonical_passage_hash(title: str, text: str) -> str:
    """Create a deterministic content hash used to deduplicate identical passages."""
    key = f"{normalize_answer(title)}||{normalize_answer(text)}"
    return "doc_" + hashlib.md5(key.encode("utf-8")).hexdigest()[:16]


def split_passage_sentences(text: str, max_sents: int = 8) -> List[str]:
    """Split a passage into at most `max_sents` sentences, merging very short fragments."""
    raw_sentences = [seg.strip() for seg in _SENT_SPLIT_RE.split(text.strip()) if seg.strip()]
    if not raw_sentences:
        return [text.strip() or "EMPTY"]

    merged: List[str] = []
    for seg in raw_sentences:
        if merged and len(seg) < 28:
            merged[-1] = f"{merged[-1]} {seg}"
        else:
            merged.append(seg)

    if len(merged) > max_sents:
        merged = merged[: max_sents - 1] + [" ".join(merged[max_sents - 1 :])]
    return merged


# ---------------------------------------------------------------------------
# Accelerator Detection & Fixed-Shape Encoder Wrappers
# ---------------------------------------------------------------------------


def detect_accelerators() -> Tuple[torch.device, torch.dtype, bool, torch.device, str]:
    """
    Detect available hardware and return `(nn_device, nn_dtype, use_xla, sparse_device, hw_description)`.
      - Dense Transformers (bi-encoder, span reader, cross-encoder) run on `nn_device` (CUDA / TPU / CPU).
      - Sparse CSR BM25 matrix ops run on `sparse_device` (CUDA or multi-core CPU).
    """
    if torch.cuda.is_available():
        cuda_dev = torch.device("cuda")
        return cuda_dev, torch.float16, False, cuda_dev, f"CUDA GPU ({torch.cuda.get_device_name(0)})"

    os.environ.setdefault("PJRT_DEVICE", "TPU")
    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        xla_dev = xm.xla_device()
        probe = torch.ones((2, 2), dtype=torch.bfloat16, device=xla_dev) @ torch.ones(
            (2, 2), dtype=torch.bfloat16, device=xla_dev
        )
        xm.mark_step()
        _ = float(probe.float().cpu()[0, 0])
        num_threads = min(32, max(4, (os.cpu_count() or 16) // 2))
        torch.set_num_threads(num_threads)
        return xla_dev, torch.bfloat16, True, torch.device("cpu"), f"TPU XLA ({xla_dev}, BF16) + {num_threads}-Thread CPU"
    except Exception as exc:
        num_threads = min(48, max(4, os.cpu_count() or 16))
        torch.set_num_threads(num_threads)
        return (
            torch.device("cpu"),
            torch.bfloat16,
            False,
            torch.device("cpu"),
            f"Multi-Core CPU BF16 ({num_threads} threads; XLA unavailable: {exc})",
        )


def _xla_mark_step(use_xla: bool) -> None:
    if use_xla:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        xm.mark_step()


class StaticShapeBiEncoder:
    """
    CLS-pooling Bi-Encoder (e.g. `BAAI/bge-base-en-v1.5`) with optional fixed-shape padding
    for zero-recompilation TPU XLA or high-throughput GPU inference.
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

        batches: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            real_len = len(chunk)
            if self.use_xla and real_len < batch_size:
                chunk = chunk + [chunk[0]] * (batch_size - real_len)

            encoded = self.tokenizer(
                chunk,
                padding="max_length" if self.use_xla else True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.nn_device) for k, v in encoded.items()}
            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        outputs = self.model(**inputs)
                else:
                    outputs = self.model(**inputs)
                cls_vecs = outputs.last_hidden_state[:, 0].float()
                if normalize_embeddings:
                    cls_vecs = torch.nn.functional.normalize(cls_vecs, p=2, dim=-1)
                _xla_mark_step(self.use_xla)
                batch_np = cls_vecs.cpu().numpy()[:real_len]
                _xla_mark_step(self.use_xla)
            batches.append(batch_np)

        return np.concatenate(batches, axis=0).astype(np.float32)


class StaticShapeCrossEncoder:
    """
    Sequence-Classification Cross-Encoder (e.g. `BAAI/bge-reranker-base`, raw logits)
    with optional fixed-shape padding for TPU XLA or batched GPU reranking.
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

        batches: List[np.ndarray] = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            real_len = len(chunk)
            if self.use_xla and real_len < batch_size:
                chunk = chunk + [chunk[0]] * (batch_size - real_len)

            encoded = self.tokenizer(
                [p[0] for p in chunk],
                [p[1] for p in chunk],
                padding="max_length" if self.use_xla else True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.nn_device) for k, v in encoded.items()}
            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        logits = self.model(**inputs).logits.squeeze(-1).float()
                else:
                    logits = self.model(**inputs).logits.squeeze(-1).float()
                _xla_mark_step(self.use_xla)
                batch_scores = logits.cpu().numpy()[:real_len]
                _xla_mark_step(self.use_xla)
            batches.append(batch_scores)

        return np.concatenate(batches, axis=0).astype(np.float32)
