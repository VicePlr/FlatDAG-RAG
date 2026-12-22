"""Stage 1: Flat Hybrid Indexing (dense passage/sentence embeddings, sparse BM25, title lookup, and dataset loaders)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .types import (
    Passage,
    QAExample,
    canonical_passage_hash,
    extract_title_forms,
    normalize_answer,
    tokenize_bm25,
)


class FlatPassageIndexer:
    """
    Graph-free, GPU-vectorized flat corpus index combining:
      1. Dense passage embeddings (`doc_embs_t`) and per-sentence embeddings (`sent_embs_t`) for Sentence MaxSim.
      2. Sparse Okapi BM25 document-term matrix (`bm25_doc_term_t`, stopword-free; IDF handles term weighting).
      3. Lightweight title-only lookup (`title_to_docs`, `doc_title_forms`, `title_idf`, `doc_norm_texts`)
         for span-to-title linking and SQuAD2-abstention fallback (no graph edges, no regex NER).
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.passages: List[Passage] = []
        self.doc_id_to_idx: Dict[str, int] = {}

        # 1. Dense passage & sentence embeddings
        self.doc_embs_np: Optional[np.ndarray] = None
        self.doc_embs_t: Optional[torch.Tensor] = None
        self.sent_embs_np: Optional[np.ndarray] = None      # (num_sents, dim) float16 on CPU
        self.sent_embs_t: Optional[torch.Tensor] = None     # (num_sents, dim) float16 on device
        self.sent_doc_idx_t: Optional[torch.Tensor] = None  # (num_sents,) int64 parent doc index
        self.doc_sent_spans: List[Tuple[int, int]] = []

        # 2. Sparse Okapi BM25 structures
        self.vocab: Dict[str, int] = {}
        self.token_idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.bm25_doc_term_t: Optional[torch.Tensor] = None

        # 3. Title-only lookup (zero graph edges, zero regex NER)
        self.doc_title_forms: List[List[str]] = []
        self.title_to_docs: Dict[str, List[int]] = defaultdict(list)
        self.title_idf: Dict[str, float] = {}
        self.doc_norm_texts: List[str] = []
        self.max_title_tokens: int = 1

    def index_passages(
        self,
        passages: List[Passage],
        precomputed_doc_embs: np.ndarray,
        precomputed_sent_embs_fp16: Optional[np.ndarray] = None,
        doc_sent_spans: Optional[List[Tuple[int, int]]] = None,
        sent_entities: Optional[List[List[str]]] = None,  # kept for backward signature compatibility
    ) -> None:
        """Build the flat dense, sentence-level, sparse BM25, and title-only lookup indices."""
        self.passages = passages
        self.doc_id_to_idx = {p.doc_id: idx for idx, p in enumerate(passages)}
        self.doc_embs_np = precomputed_doc_embs
        self.doc_embs_t = torch.from_numpy(precomputed_doc_embs).to(self.device, dtype=torch.float32)

        self._index_sentences(precomputed_sent_embs_fp16, doc_sent_spans)
        self._build_bm25_index(passages)
        self._build_title_lookup(passages)

    def _index_sentences(
        self,
        sent_embs_fp16: Optional[np.ndarray],
        doc_sent_spans: Optional[List[Tuple[int, int]]],
    ) -> None:
        """Register sentence embeddings and their parent passage indices for Sentence MaxSim."""
        if sent_embs_fp16 is None or doc_sent_spans is None:
            self.sent_embs_np = None
            self.sent_embs_t = None
            self.sent_doc_idx_t = None
            self.doc_sent_spans = []
            return

        self.sent_embs_np = sent_embs_fp16
        self.doc_sent_spans = doc_sent_spans
        self.sent_embs_t = torch.from_numpy(sent_embs_fp16).to(self.device, dtype=torch.float16)

        parent_doc_ids = np.empty(len(sent_embs_fp16), dtype=np.int64)
        for doc_idx, (start, end) in enumerate(doc_sent_spans):
            parent_doc_ids[start:end] = doc_idx
        self.sent_doc_idx_t = torch.from_numpy(parent_doc_ids).to(self.device, dtype=torch.long)

    def _build_bm25_index(self, passages: List[Passage], k1: float = 1.5, b: float = 0.75) -> None:
        """Build the sparse Okapi BM25 document-term matrix (title weighted 2x via repetition)."""
        num_docs = len(passages)
        doc_tokens: List[List[str]] = []
        term_doc_freq: Counter = Counter()
        total_tokens = 0

        for passage in passages:
            tokens = tokenize_bm25(f"{passage.title} {passage.title} {passage.text}")
            doc_tokens.append(tokens)
            total_tokens += len(tokens)
            for unique_tok in set(tokens):
                term_doc_freq[unique_tok] += 1

        avg_doc_len = max(1.0, total_tokens / max(1, num_docs))
        self.vocab = {tok: idx for idx, (tok, df) in enumerate(term_doc_freq.items()) if df >= 1}
        vocab_size = len(self.vocab)

        idf = np.zeros(vocab_size, dtype=np.float32)
        for tok, term_idx in self.vocab.items():
            df = term_doc_freq[tok]
            idf[term_idx] = max(0.05, math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0))
        self.token_idf = idf

        rows, cols, vals = [], [], []
        for doc_idx, tokens in enumerate(doc_tokens):
            length_norm = k1 * (1.0 - b + b * (len(tokens) / avg_doc_len))
            for tok, tf in Counter(tokens).items():
                term_idx = self.vocab.get(tok)
                if term_idx is not None:
                    saturated_tf = (tf * (k1 + 1.0)) / (tf + length_norm)
                    rows.append(doc_idx)
                    cols.append(term_idx)
                    vals.append(float(idf[term_idx] * saturated_tf))

        if rows:
            self.bm25_doc_term_t = torch.sparse_coo_tensor(
                torch.tensor([rows, cols], dtype=torch.long, device=self.device),
                torch.tensor(vals, dtype=torch.float32, device=self.device),
                (num_docs, vocab_size),
                device=self.device,
            ).coalesce()
        else:
            self.bm25_doc_term_t = None

    def _build_title_lookup(self, passages: List[Passage]) -> None:
        """Build a title-only lookup table and normalized text cache (zero graph edges, zero regex NER)."""
        num_docs = len(passages)
        self.doc_title_forms = []
        self.title_to_docs = defaultdict(list)
        self.doc_norm_texts = []
        max_toks = 1

        for doc_idx, passage in enumerate(passages):
            forms = extract_title_forms(passage.title)
            self.doc_title_forms.append(forms)
            for form in forms:
                self.title_to_docs[form].append(doc_idx)
                tok_len = len(form.split())
                if tok_len > max_toks:
                    max_toks = tok_len
            self.doc_norm_texts.append(f" {normalize_answer(passage.text)} ")

        self.max_title_tokens = min(6, max_toks)
        log_n = math.log(max(2.0, num_docs + 1.0))
        self.title_idf = {
            title: float((math.log((num_docs + 1.0) / (len(doc_ids) + 0.5)) / log_n) ** 1.35)
            for title, doc_ids in self.title_to_docs.items()
        }

    def find_mentioned_titles(self, text: str) -> List[str]:
        """Return unique corpus titles appearing as exact token n-grams in `text` (no regex NER)."""
        tokens = normalize_answer(text).split()
        if not tokens:
            return []
        found: List[str] = []
        seen: Set[str] = set()
        n_toks = len(tokens)
        max_n = min(self.max_title_tokens, n_toks)
        for i in range(n_toks):
            for length in range(1, min(max_n, n_toks - i) + 1):
                cand = " ".join(tokens[i : i + length])
                if cand in self.title_to_docs and cand not in seen:
                    seen.add(cand)
                    found.append(cand)
        return found

    def get_token_idf_map(self) -> Tuple[Dict[str, float], float]:
        """Return `(token -> corpus IDF, default_oov_idf)` derived purely from the BM25 index."""
        if len(self.token_idf) == 0:
            return {}, 1.0
        idf_map = {tok: float(self.token_idf[idx]) for tok, idx in self.vocab.items()}
        default_idf = float(np.median(self.token_idf))
        return idf_map, default_idf

    def compute_bm25_batch(self, lexical_queries: List[str]) -> torch.Tensor:
        """Compute saturated normalized BM25 scores of shape `(num_docs, batch_size)`."""
        num_docs = len(self.passages)
        batch_size = len(lexical_queries)
        if self.bm25_doc_term_t is None or batch_size == 0:
            return torch.zeros((num_docs, batch_size), dtype=torch.float32, device=self.device)

        rows, cols, weights = [], [], []
        idf_budgets = np.ones(batch_size, dtype=np.float32)
        for b_idx, query in enumerate(lexical_queries):
            idf_sum = 0.0
            for tok, count in Counter(tokenize_bm25(query)).items():
                term_idx = self.vocab.get(tok)
                if term_idx is not None:
                    rows.append(term_idx)
                    cols.append(b_idx)
                    weights.append(min(2.0, 1.0 + 0.35 * (count - 1)))
                    idf_sum += float(self.token_idf[term_idx])
            idf_budgets[b_idx] = max(4.0, 0.42 * idf_sum)

        if not rows:
            return torch.zeros((num_docs, batch_size), dtype=torch.float32, device=self.device)

        query_sparse = torch.sparse_coo_tensor(
            torch.tensor([rows, cols], dtype=torch.long, device=self.device),
            torch.tensor(weights, dtype=torch.float32, device=self.device),
            (len(self.vocab), batch_size),
            device=self.device,
        ).coalesce()
        raw_bm25 = torch.sparse.mm(self.bm25_doc_term_t, query_sparse).to_dense()
        saturation = torch.from_numpy(idf_budgets).to(self.device).unsqueeze(0)
        return raw_bm25 / (raw_bm25 + saturation)

    def compute_sentence_maxsim_batch(self, query_embs_t: torch.Tensor) -> torch.Tensor:
        """Compute per-passage maximum sentence cosine similarity of shape `(num_docs, batch_size)`."""
        num_docs = len(self.passages)
        batch_size = query_embs_t.shape[0]
        if self.sent_embs_t is None or self.sent_doc_idx_t is None:
            assert self.doc_embs_t is not None
            return torch.matmul(self.doc_embs_t, query_embs_t.T)

        sent_sims = torch.matmul(self.sent_embs_t, query_embs_t.to(torch.float16).T).float()
        max_per_doc = torch.full((num_docs, batch_size), -1.0, dtype=torch.float32, device=self.device)
        doc_idx_exp = self.sent_doc_idx_t.unsqueeze(1).expand(-1, batch_size)
        max_per_doc.scatter_reduce_(0, doc_idx_exp, sent_sims, reduce="amax", include_self=True)
        return max_per_doc

    # Backward-compatible method alias
    compute_dg_sentence_maxsim_batch = compute_sentence_maxsim_batch

    def compute_hybrid_scores(
        self,
        query_vecs_np: np.ndarray,
        lexical_queries: List[str],
        w_dense: float = 0.70,
        w_sparse: float = 0.30,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute flat hybrid retrieval scores of shape `(num_docs, batch_size)`:
          semantic = 0.60 * passage_cosine + 0.40 * sentence_maxsim
          hybrid   = w_dense * semantic + w_sparse * saturated_bm25
        """
        assert self.doc_embs_t is not None
        query_t = torch.from_numpy(query_vecs_np.astype(np.float32)).to(self.device)
        passage_sims = torch.matmul(self.doc_embs_t, query_t.T)
        sent_maxsim = self.compute_sentence_maxsim_batch(query_t)
        semantic_scores = 0.60 * passage_sims + 0.40 * sent_maxsim
        bm25_scores = self.compute_bm25_batch(lexical_queries)
        hybrid_scores = w_dense * semantic_scores + w_sparse * bm25_scores
        return hybrid_scores, semantic_scores, bm25_scores

    def release_device_tensors(self) -> None:
        """Free GPU/device tensors while retaining CPU metadata for downstream reranking."""
        self.doc_embs_t = None
        self.sent_embs_t = None
        self.sent_doc_idx_t = None
        self.bm25_doc_term_t = None


# Backward-compatible class alias
GraphPassageIndexer = FlatPassageIndexer


# ---------------------------------------------------------------------------
# Benchmark Dataset Loaders (HotpotQA, 2WikiMultiHopQA, MuSiQue-Full)
# ---------------------------------------------------------------------------


def _register_passage(registry: Dict[str, Passage], title: str, text: str, env_id: str, qid: str) -> Passage:
    doc_id = canonical_passage_hash(title, text)
    existing = registry.get(doc_id)
    if existing is not None:
        existing.valid_envs.add(env_id)
        return existing
    passage = Passage(
        doc_id=doc_id,
        title=title.strip(),
        text=text.strip(),
        env_id=env_id,
        valid_envs={env_id},
        source_qid=qid,
    )
    registry[doc_id] = passage
    return passage


def _stratified_sample(
    groups: Dict[Any, List[Any]],
    target_count: int,
    id_getter: Any,
    rng: random.Random,
) -> List[Any]:
    """Sample `target_count` items evenly across strata, filling any remainder uniformly."""
    selected: List[Any] = []
    per_stratum = max(1, target_count // max(1, len(groups)))
    for _, rows in sorted(groups.items()):
        rng.shuffle(rows)
        selected.extend(rows[:per_stratum])
    if len(selected) < target_count:
        used_ids = {id_getter(row) for row in selected}
        remainder = [row for rows in groups.values() for row in rows if id_getter(row) not in used_ids]
        rng.shuffle(remainder)
        selected.extend(remainder[: target_count - len(selected)])
    rng.shuffle(selected)
    return selected[:target_count]


def load_hotpotqa_subset(
    registry: Dict[str, Passage], max_samples: int = 1000, seed: int = 42
) -> Tuple[List[QAExample], List[Passage]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    pq_path = hf_hub_download(
        "hotpotqa/hotpot_qa",
        "distractor/validation-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir="/tmp/hf_flatdag",
    )
    df = pd.read_parquet(pq_path)
    by_type: Dict[str, List[Any]] = defaultdict(list)
    for _, row in df.iterrows():
        by_type[str(row.get("type", "bridge"))].append(row)

    selected = _stratified_sample(by_type, max_samples, lambda r: str(r["id"]), rng)
    ds_corpus: Dict[str, Passage] = {}
    examples: List[QAExample] = []

    for row in selected:
        qid = f"hotpot_{row['id']}"
        gold_titles = {str(t) for t in row["supporting_facts"]["title"]}
        gold_ids: Set[str] = set()
        candidates: List[Passage] = []
        for title, sents in zip(list(row["context"]["title"]), list(row["context"]["sentences"])):
            title_str = str(title)
            body = " ".join(str(s) for s in sents).strip()
            if not body:
                continue
            passage = _register_passage(registry, title_str, body, "hotpotqa", qid)
            ds_corpus[passage.doc_id] = passage
            candidates.append(passage)
            if title_str in gold_titles:
                gold_ids.add(passage.doc_id)
        examples.append(
            QAExample(
                qid=qid,
                dataset="HotpotQA",
                env_id="hotpotqa",
                question=str(row["question"]),
                answers=[str(row["answer"])],
                is_answerable=True,
                question_type=str(row.get("type", "bridge")),
                num_hops=2,
                gold_doc_ids=gold_ids,
                candidate_passages=candidates,
            )
        )
    return examples, list(ds_corpus.values())


def load_2wiki_subset(
    registry: Dict[str, Passage], max_samples: int = 1000, seed: int = 42
) -> Tuple[List[QAExample], List[Passage]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    pq_path = hf_hub_download(
        "xanhho/2WikiMultihopQA", "dev.parquet", repo_type="dataset", local_dir="/tmp/hf_flatdag"
    )
    df = pd.read_parquet(pq_path)
    by_type: Dict[str, List[Any]] = defaultdict(list)
    for _, row in df.iterrows():
        by_type[str(row.get("type", "compositional"))].append(row)

    selected = _stratified_sample(by_type, max_samples, lambda r: str(r["_id"]), rng)
    ds_corpus: Dict[str, Passage] = {}
    examples: List[QAExample] = []

    for idx, row in enumerate(selected):
        qid = f"2wiki_{row.get('_id', idx)}"
        sf = json.loads(row["supporting_facts"]) if isinstance(row["supporting_facts"], str) else row["supporting_facts"]
        ctx = json.loads(row["context"]) if isinstance(row["context"], str) else row["context"]
        gold_titles = {str(x[0]) for x in sf}
        gold_ids: Set[str] = set()
        candidates: List[Passage] = []
        for title, sents in ctx:
            title_str = str(title)
            body = " ".join(str(s) for s in sents).strip() if isinstance(sents, list) else str(sents).strip()
            if not body:
                continue
            passage = _register_passage(registry, title_str, body, "2wikimultihopqa", qid)
            ds_corpus[passage.doc_id] = passage
            candidates.append(passage)
            if title_str in gold_titles:
                gold_ids.add(passage.doc_id)
        qtype = str(row.get("type", "compositional"))
        examples.append(
            QAExample(
                qid=qid,
                dataset="2WikiMultiHopQA",
                env_id="2wikimultihopqa",
                question=str(row["question"]),
                answers=[str(row["answer"])],
                is_answerable=True,
                question_type=qtype,
                num_hops=4 if qtype == "bridge_comparison" else 2,
                gold_doc_ids=gold_ids,
                candidate_passages=candidates,
            )
        )
    return examples, list(ds_corpus.values())


def load_musique_subset(
    registry: Dict[str, Passage],
    max_samples: int = 1000,
    unanswerable_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[List[QAExample], List[Passage]]:
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    try:
        jl_path = hf_hub_download(
            "bdsaglam/musique", "musique_full_v1.0_dev.jsonl", repo_type="dataset", local_dir="/tmp/hf_flatdag"
        )
    except Exception:
        jl_path = hf_hub_download(
            "dgslibisey/MuSiQue", "musique_ans_v1.0_dev.jsonl", repo_type="dataset", local_dir="/tmp/hf_flatdag"
        )

    answerable_by_hop: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    unanswerable_rows: List[Dict[str, Any]] = []
    with open(jl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            decomp = row.get("question_decomposition", [])
            hops = min(4, max(2, len(decomp))) if decomp else 2
            if bool(row.get("answerable", True)):
                answerable_by_hop[hops].append(row)
            else:
                unanswerable_rows.append(row)

    target_unans = int(max_samples * unanswerable_ratio) if unanswerable_rows else 0
    target_ans = max_samples - target_unans
    selected_ans = _stratified_sample(answerable_by_hop, target_ans, lambda r: str(r["id"]), rng)
    rng.shuffle(unanswerable_rows)
    combined = selected_ans + unanswerable_rows[:target_unans]
    rng.shuffle(combined)

    ds_corpus: Dict[str, Passage] = {}
    examples: List[QAExample] = []
    for idx, row in enumerate(combined):
        qid = f"musique_{row.get('id', idx)}"
        is_ans = bool(row.get("answerable", True))
        decomp = row.get("question_decomposition", [])
        hops = min(4, max(2, len(decomp))) if decomp else 2
        gold_ids: Set[str] = set()
        candidates: List[Passage] = []
        for p_idx, para in enumerate(row.get("paragraphs", [])):
            title_str = str(para.get("title", f"Passage {p_idx}"))
            body = str(para.get("paragraph_text", "")).strip()
            if not body:
                continue
            passage = _register_passage(registry, title_str, body, "musique", qid)
            ds_corpus[passage.doc_id] = passage
            candidates.append(passage)
            if para.get("is_supporting", False) and is_ans:
                gold_ids.add(passage.doc_id)
        answers = (
            [str(row["answer"])] + [str(a) for a in row.get("answer_aliases", [])]
            if is_ans
            else ["UNANSWERABLE"]
        )
        examples.append(
            QAExample(
                qid=qid,
                dataset="MuSiQue",
                env_id="musique",
                question=str(row["question"]),
                answers=answers,
                is_answerable=is_ans,
                question_type=f"{hops}hop" if is_ans else "unanswerable",
                num_hops=hops,
                gold_doc_ids=gold_ids,
                candidate_passages=candidates,
            )
        )
    return examples, list(ds_corpus.values())
