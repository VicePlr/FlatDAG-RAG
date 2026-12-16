"""G3RAG (Geometric Gain Graph, arXiv 2026) baseline runner on MuSiQue-Full Open-Corpus.

Uses the official cloned `baselines/g3rag/G3RAG/geo_gain_graph.py` formulation with the paper's
exact MuSiQue hyperparameters (beta=0.7, k=10, s=2, sim_min=0.1, sim_max=0.7).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

G3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(G3_DIR / "G3RAG"))
sys.path.insert(0, str(G3_DIR.parent.parent))

from common import (
    load_cached_musique_index,
    rerank_pool_with_cross_encoder,
    save_baseline_result,
    score_baseline_rankings,
)
from FlatDAG import StaticShapeCrossEncoder


def build_g3_transition_matrix(
    doc_embs: np.ndarray,
    beta: float = 0.7,
    sim_min: float = 0.1,
    sim_max: float = 0.7,
    device: str = "cuda",
) -> tuple[np.ndarray, float]:
    """Vectorized exact implementation of GeoGainGraph.build_graph() transition matrix."""
    t0 = time.perf_counter()
    emb_t = torch.from_numpy(doc_embs).to(device=device, dtype=torch.float32)
    norms = torch.linalg.norm(emb_t, dim=1, keepdim=True).clamp(min=1e-9)
    norm_emb = emb_t / norms

    sim = torch.matmul(norm_emb, norm_emb.T)
    sim.fill_diagonal_(0.0)

    # Local density & asymmetric sparsity excitation (GeoGainGraph lines 171-185)
    local_density = torch.clamp(sim, min=0.0).mean(dim=1)
    d_min, d_max = local_density.min(), local_density.max()
    norm_density = (local_density - d_min) / (d_max - d_min + 1e-9)
    sparsity_excitation = torch.exp(-beta * norm_density)

    sim_clipped = torch.clamp(sim, 0.0, 1.0)
    base_gain = sim_clipped * torch.sqrt(torch.clamp(1.0 - sim_clipped * sim_clipped, min=0.0))
    directed_gain = base_gain * sparsity_excitation.unsqueeze(0)

    # Apply similarity band mask (sim_min <= sim <= sim_max)
    mask = (sim >= sim_min) & (sim <= sim_max)
    directed_gain = directed_gain * mask.to(directed_gain.dtype)

    row_sums = directed_gain.sum(dim=1, keepdim=True)
    row_sums = torch.where(row_sums == 0, torch.ones_like(row_sums), row_sums)
    transition = (directed_gain / row_sums).detach().cpu().numpy()
    build_s = round(time.perf_counter() - t0, 3)
    return transition, build_s


def run_g3_diffusion(
    transition_matrix: np.ndarray,
    sim_matrix_q_d: np.ndarray,
    seed_indices_list: list[list[int]],
    qa_top_k: int = 20,
) -> list[list[int]]:
    """Exact GeoGainGraph.retrieve_exact_diffusion() 1-step diffusion with strict seed masking."""
    n_q, n_docs = sim_matrix_q_d.shape
    out: list[list[int]] = []
    for i in range(n_q):
        seeds = seed_indices_list[i]
        p_vec = np.zeros(n_docs, dtype=np.float32)
        p_vec[seeds] = 1.0 / max(1, len(seeds))
        diffused = p_vec @ transition_matrix
        diffused[seeds] = -np.inf
        needed = max(0, qa_top_k - len(seeds))
        if needed > 0:
            part = np.argpartition(diffused, -needed)[-needed:]
            top_diff = part[np.argsort(-diffused[part])].tolist()
        else:
            top_diff = []
        out.append(list(seeds) + top_diff[:needed])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run G3RAG baseline on MuSiQue-Full.")
    parser.add_argument("--index", required=True, help="Path to cached biorag_musique_index.pt")
    parser.add_argument("--beta", type=float, default=0.7, help="MuSiQue paper default beta=0.7")
    parser.add_argument("--seed_k", type=int, default=2, help="MuSiQue paper default s=2")
    parser.add_argument("--retrieve_topk", type=int, default=10, help="MuSiQue paper default k=10")
    parser.add_argument("--use_ce_seed_filter", action="store_true", help="Filter top-k seeds with bge-reranker-base")
    parser.add_argument("--out", default=None, help="Optional output JSON path")
    args = parser.parse_args()

    eng, examples, q_embs, (nn_device, nn_dtype, use_xla, _hw) = load_cached_musique_index(args.index)
    doc_embs_np = eng.indexer.doc_embs_t.detach().float().cpu().numpy()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    transition, build_s = build_g3_transition_matrix(doc_embs_np, beta=args.beta, device=device)
    print(f"[G3RAG] Built 10,347-node Geometric Gain Graph in {build_s}s (beta={args.beta})")

    t0 = time.perf_counter()
    sim_qd = np.maximum(0.0, q_embs @ doc_embs_np.T)
    cand_top_k = [np.argpartition(sim_qd[i], -args.retrieve_topk)[-args.retrieve_topk:][np.argsort(-sim_qd[i, np.argpartition(sim_qd[i], -args.retrieve_topk)[-args.retrieve_topk:]])].tolist() for i in range(len(examples))]

    if args.use_ce_seed_filter:
        ce_model = StaticShapeCrossEncoder("BAAI/bge-reranker-base", max_length=256, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)
        reranked = rerank_pool_with_cross_encoder(ce_model, examples, eng.indexer.passages, cand_top_k, k_pool=args.retrieve_topk, batch_size=512)
        seeds = [r[: args.seed_k] for r in reranked]
        key, label = "g3rag_ce_seed", "G3RAG (beta=0.7, s=2 + CE Seed Filter)"
    else:
        seeds = [c[: args.seed_k] for c in cand_top_k]
        key, label = "g3rag", "G3RAG (Pure Geometric Gain Diffusion, beta=0.7, s=2)"

    ranked = run_g3_diffusion(transition, sim_qd, seeds, qa_top_k=20)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(examples))

    ov, hop_bd, sub_bd = score_baseline_rankings(examples, eng.indexer.passages, ranked, latency_ms=lat_ms)
    ov["Graph Build (s)"] = build_s
    out_p = save_baseline_result(key, label, ov, hop_bd, sub_bd, out_path=args.out)
    print(f"[{key}] All@5={ov['All@5 (%)']}% | R@5={ov['Recall@5 (%)']}% | MRR={ov['MRR (%)']}% -> {out_p}")


if __name__ == "__main__":
    main()
