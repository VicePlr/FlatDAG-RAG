"""Official LinearRAG (all-mpnet-base-v2 + en_core_web_trf) baseline runner on MuSiQue-Full Open-Corpus."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from common import save_baseline_result, score_baseline_rankings
from FlatDAG import load_musique_subset
from LinearRAG.config import LinearRAGConfig
from LinearRAG.LinearRAG import LinearRAG

MUSIQUE_PAPER_PRESET = {
    "spacy_model": "en_core_web_trf",
    "max_iterations": 3,
    "iteration_threshold": 0.4,
    "passage_ratio": 2.0,
    "top_k_sentence": 3,
    "damping": 0.5,
    "passage_node_weight": 0.05,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Official LinearRAG baseline on MuSiQue-Full.")
    parser.add_argument("--work_dir", default="/tmp/linearrag_musique_work", help="Working directory for LinearRAG index")
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="Optional output JSON path")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    registry = {}
    examples, corpus = load_musique_subset(registry, max_samples=args.max_samples, unanswerable_ratio=0.20, seed=args.seed)
    passage_texts, text_to_doc_idx = [], {}
    for idx, p in enumerate(corpus):
        cand = f"{p.title}: {p.text}"
        while cand in text_to_doc_idx:
            cand += " "
        passage_texts.append(cand)
        text_to_doc_idx[cand] = idx

    shutil.rmtree(args.work_dir, ignore_errors=True)
    os.makedirs(os.path.join(args.work_dir, "musique"), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mpnet_st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)
    cfg = LinearRAGConfig(
        working_dir=args.work_dir,
        dataset_name="musique",
        embedding_model=mpnet_st,
        spacy_model=MUSIQUE_PAPER_PRESET["spacy_model"],
        batch_size=128,
        max_workers=max(1, len(passage_texts) // 32),
        llm_model=None,
        retrieval_top_k=20,
        max_iterations=MUSIQUE_PAPER_PRESET["max_iterations"],
        iteration_threshold=MUSIQUE_PAPER_PRESET["iteration_threshold"],
        passage_ratio=MUSIQUE_PAPER_PRESET["passage_ratio"],
        top_k_sentence=MUSIQUE_PAPER_PRESET["top_k_sentence"],
        damping=MUSIQUE_PAPER_PRESET["damping"],
        passage_node_weight=MUSIQUE_PAPER_PRESET["passage_node_weight"],
        enable_attention_coref=False,
        use_vectorized_retrieval=False,
        skip_graphml_export=True,
    )
    rag = LinearRAG(global_config=cfg)
    rag.index(passage_texts)

    t0 = time.perf_counter()
    questions_lr = [{"id": ex.qid, "question": ex.question, "answer": ex.answers[0]} for ex in examples]
    ret_results = rag.retrieve(questions_lr)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(examples))

    ranked_indices = [[text_to_doc_idx[txt] for txt in res["sorted_passage"] if txt in text_to_doc_idx] for res in ret_results]
    ov, hop_bd, sub_bd = score_baseline_rankings(examples, corpus, ranked_indices, latency_ms=lat_ms)
    out_p = save_baseline_result("linearrag", "Official LinearRAG (all-mpnet-base-v2 + en_core_web_trf)", ov, hop_bd, sub_bd, out_path=args.out)
    print(f"[LinearRAG] All@5={ov['All@5 (%)']}% | R@5={ov['Recall@5 (%)']}% | MRR={ov['MRR (%)']}% -> {out_p}")


if __name__ == "__main__":
    main()
