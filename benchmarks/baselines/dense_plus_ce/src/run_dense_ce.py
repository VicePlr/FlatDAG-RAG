"""Dense + Cross-Encoder (BGE-base Top-32 -> BAAI/bge-reranker-base) baseline on MuSiQue-Full Open-Corpus."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from common import (
    load_cached_musique_index,
    rerank_pool_with_cross_encoder,
    save_baseline_result,
    score_baseline_rankings,
    top_k_indices_per_query,
)
from FlatDAG import StaticShapeCrossEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dense + Cross-Encoder baseline on MuSiQue-Full.")
    parser.add_argument("--index", required=True, help="Path to cached biorag_musique_index.pt")
    parser.add_argument("--ce_batch_size", type=int, default=512)
    parser.add_argument("--out", default=None, help="Optional output JSON path")
    args = parser.parse_args()

    eng, examples, q_embs, (nn_device, nn_dtype, use_xla, _hw) = load_cached_musique_index(args.index)
    t0 = time.perf_counter()
    doc_embs_t = eng.indexer.doc_embs_t
    q_embs_t = torch.from_numpy(q_embs).to(doc_embs_t.device, dtype=doc_embs_t.dtype)
    dense_mat = torch.matmul(doc_embs_t, q_embs_t.T).detach().float().cpu().numpy()
    top32 = top_k_indices_per_query(dense_mat, k=32)

    ce_model = StaticShapeCrossEncoder("BAAI/bge-reranker-base", max_length=256, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)
    reranked = rerank_pool_with_cross_encoder(ce_model, examples, eng.indexer.passages, top32, k_pool=32, batch_size=args.ce_batch_size)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(examples))

    ov, hop_bd, sub_bd = score_baseline_rankings(examples, eng.indexer.passages, reranked, latency_ms=lat_ms)
    out_p = save_baseline_result("dense_plus_ce", "Dense + Cross-Encoder (BGE + Reranker)", ov, hop_bd, sub_bd, out_path=args.out)
    print(f"[Dense+CE] All@5={ov['All@5 (%)']}% | R@5={ov['Recall@5 (%)']}% | MRR={ov['MRR (%)']}% -> {out_p}")


if __name__ == "__main__":
    main()
