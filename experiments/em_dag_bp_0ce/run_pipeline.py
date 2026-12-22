"""One-command standalone runner for EM-DAG-BP (0-CE, lambda=0.20)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from FlatDAG import (
    FlatDAGPipeline,
    FlanT5QuestionDecomposer,
    NeuralSpanBinderBeam2,
    StaticShapeBiEncoder,
    load_2wiki_subset,
    load_decomposed_plans,
    load_hotpotqa_subset,
    load_musique_subset,
    score_traces,
    split_passage_sentences,
)
from em_dag_bp_engine import EMDAGBPEngine


def main() -> None:
    ap = argparse.ArgumentParser(description="Run standalone EM-DAG-BP (0-CE, lambda=0.20) pipeline.")
    ap.add_argument("--dataset", choices=["musique", "2wiki", "hotpotqa"], default="musique")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--precomputed_dags", default=None, help="Optional cached Stage 2 DAG JSON path")
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    s1 = cfg["stage1_indexing"]
    s2 = cfg["stage2_decompose"]
    s3 = cfg["stage3_retrieve"]
    bp = cfg["stage3_5_em_dag_bp"]
    ev = cfg["evaluation"]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if (dev.type == "cuda" and s1.get("dtype") == "float16") else torch.float32
    print(f"[Setup] Device: {dev} | Dataset: {args.dataset} | Pipeline: {cfg['pipeline_name']}", flush=True)

    # 1. Load Benchmark
    reg = {}
    if args.dataset == "musique":
        examples, corpus = load_musique_subset(
            reg, max_samples=ev["max_samples"], unanswerable_ratio=ev["musique_unanswerable_ratio"], seed=ev["seed"]
        )
    elif args.dataset == "2wiki":
        examples, corpus = load_2wiki_subset(reg, max_samples=ev["max_samples"], seed=ev["seed"])
    else:
        examples, corpus = load_hotpotqa_subset(reg, max_samples=ev["max_samples"], seed=ev["seed"])
    qs = [ex.question for ex in examples]
    print(f"[Data] {len(examples)} queries, {len(corpus)} passages", flush=True)

    # 2. Stage 2: Question Decomposition (Local FLAN-T5-Large Checkpoint or Precomputed DAGs)
    if args.precomputed_dags:
        plan_map = load_decomposed_plans(args.precomputed_dags)
        s2_ms = 0.0
        s2_meta = {"precomputed_dags": str(args.precomputed_dags)}
    else:
        ckpt_path = Path(s2["checkpoint_dir"])
        if not ckpt_path.is_absolute():
            ckpt_path = HERE / ckpt_path
        decomp = FlanT5QuestionDecomposer(
            str(ckpt_path), device=str(dev), max_nodes=s2["max_nodes"], max_input_length=s2["max_input_length"]
        )
        t_s2 = time.perf_counter()
        plans, s2_meta = decomp.decompose_batch(
            qs, batch_size=s2["batch_size"], max_new_tokens=s2["max_new_tokens"], log_every=250
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        s2_ms = round((time.perf_counter() - t_s2) * 1000.0 / max(1, len(qs)), 2)
        plan_map = {ex.qid: pl for ex, pl in zip(examples, plans)}
        del decomp
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Stage 1: Flat Passage Indexing + Bridge Entity Metadata
    bi = StaticShapeBiEncoder(s1["bi_encoder_model"], nn_device=dev, nn_dtype=dtype, use_xla=False)
    t_idx = time.perf_counter()
    doc_embs = bi.encode(
        [f"{p.title}: {p.text}" for p in corpus], batch_size=s1["doc_batch_size"], max_length=s1["doc_max_length"]
    )
    passage_sents = [split_passage_sentences(p.text) for p in corpus]
    all_sents, sent_spans = [], []
    for sl in passage_sents:
        st = len(all_sents)
        all_sents.extend(sl)
        sent_spans.append((st, len(all_sents)))
    sent_embs_fp16 = bi.encode(
        all_sents, batch_size=s1["sent_batch_size"], max_length=s1["sent_max_length"]
    ).astype(np.float16)

    eng = FlatDAGPipeline(
        device=dev,
        strict_one_node_per_cycle=s3["strict_one_node_per_cycle"],
        w_dense=s3["w_dense"],
        w_sparse=s3["w_sparse"],
    )
    eng.index_corpus(corpus, doc_embs, sent_embs_fp16, sent_spans, passage_sentences=passage_sents)

    bp_engine = EMDAGBPEngine(bp)
    bp_engine.index_bridge_metadata(corpus, doc_embs, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    idx_s = round(time.perf_counter() - t_idx, 2)

    # 4. Stage 3: Iterative Retrieval (0-CE)
    t_q = time.perf_counter()
    q_embs = bi.encode(qs, batch_size=s1["query_batch_size"], max_length=s1["query_max_length"])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    q_enc_ms = round((time.perf_counter() - t_q) * 1000.0 / max(1, len(qs)), 2)

    binder = NeuralSpanBinderBeam2(model_name=s3["span_binder_model"], nn_device=dev, nn_dtype=dtype, use_xla=False)
    t_s3 = time.perf_counter()
    base_0ce = eng.retrieve_batch(
        examples, q_embs, embedder=bi, span_binder=binder, top_k_eval=s3["top_k_eval"], precomputed_plans=plan_map
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    s3_ms = round((time.perf_counter() - t_s3) * 1000.0 / max(1, len(examples)), 2)
    ov_base, _ = score_traces(examples, base_0ce, pooled_mode=False)

    # 5. Stage 3.5: EM-DAG-BP (0-CE, lambda=0.20)
    bp_traces, bp_stats = bp_engine.refine_batch(
        examples=examples,
        base_traces_0ce=base_0ce,
        plan_map=plan_map,
        flatdag_engine=eng,
        embedder=bi,
        span_binder=binder,
        device=dev,
        w_dense=s3["w_dense"],
        w_sparse=s3["w_sparse"],
    )
    ov_bp, _ = score_traces(examples, bp_traces, pooled_mode=False)

    print(f"[Base 0-CE]     All@5={ov_base['All@5 (%)']:.2f}% | R@5={ov_base['Recall@5 (%)']:.2f}% | All@20={ov_base['All@20 (%)']:.2f}% | MRR={ov_base['MRR (%)']:.2f}%")
    print(f"[EM-DAG-BP 0CE] All@5={ov_bp['All@5 (%)']:.2f}% | R@5={ov_bp['Recall@5 (%)']:.2f}% | All@20={ov_bp['All@20 (%)']:.2f}% | MRR={ov_bp['MRR (%)']:.2f}% | BP={bp_stats['total_em_dag_bp_ms_per_q']} ms/q")

    out_path = Path(args.out) if args.out else (HERE / "results" / f"em_dag_bp_0ce_{args.dataset}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": cfg["pipeline_name"],
        "dataset": args.dataset,
        "config": cfg,
        "stage1_index_s": idx_s,
        "stage2_meta": s2_meta,
        "timings_ms_per_q": {
            "query_encode_ms": q_enc_ms,
            "stage2_decompose_bs32_ms": s2_ms,
            "stage3_retrieve_ms": s3_ms,
            **bp_stats,
        },
        "baseline_0ce_overall": ov_base,
        "em_dag_bp_0ce_overall": ov_bp,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
