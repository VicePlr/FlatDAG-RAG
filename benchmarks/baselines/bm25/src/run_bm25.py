"""BM25 (Sparse Lexical) baseline on MuSiQue-Full Open-Corpus."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from common import load_cached_musique_index, save_baseline_result, score_baseline_rankings, top_k_indices_per_query


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BM25 baseline on MuSiQue-Full.")
    parser.add_argument("--index", required=True, help="Path to cached biorag_musique_index.pt")
    parser.add_argument("--out", default=None, help="Optional output JSON path")
    args = parser.parse_args()

    eng, examples, _q_embs, _hw = load_cached_musique_index(args.index)
    t0 = time.perf_counter()
    bm25_mat = eng.indexer.compute_bm25_batch([ex.question for ex in examples]).detach().float().cpu().numpy()
    top32 = top_k_indices_per_query(bm25_mat, k=32)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(examples))

    ov, hop_bd, sub_bd = score_baseline_rankings(examples, eng.indexer.passages, top32, latency_ms=lat_ms)
    out_p = save_baseline_result("bm25", "BM25 (Sparse Lexical)", ov, hop_bd, sub_bd, out_path=args.out)
    print(f"[BM25] All@5={ov['All@5 (%)']}% | R@5={ov['Recall@5 (%)']}% | MRR={ov['MRR (%)']}% -> {out_p}")


if __name__ == "__main__":
    main()
