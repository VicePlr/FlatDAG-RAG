"""Open-corpus evaluation of Bio-RAG v3.2 (0-CE and +CE) with optional learned Stage-3 decomposer.

Writes one JSON line per (dataset, seed, config) with aggregate metrics and per-question records, plus two
rule-free controls on the same corpus: Dense (BGE cosine) and Dense+CE (same reranker over a top-28 dense pool).

Examples:
  python scripts/run_eval.py --dataset musique --data_path dataset/musique/musique_full_train_val.jsonl --tag regex
  python scripts/run_eval.py --dataset musique --data_path dataset/musique/musique_full_train_val.jsonl \
      --decomposer_path model/decomposer_flan_t5_base --tag t5base
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from BioRAG import (  # noqa: E402
    BioInspiredRAGV32,
    LearnedDecomposer,
    NeuralSpanBinderBeam2,
    StaticShapeBiEncoder,
    StaticShapeCrossEncoder,
    detect_accelerators,
    extract_passage_entities,
    load_2wiki_subset,
    load_hotpotqa_subset,
    load_musique_subset,
    score_v32_traces,
    split_passage_sentences,
)


def load(dataset, n, seed, data_path):
    reg = {}
    if dataset == "musique":
        return load_musique_subset(reg, max_samples=n, unanswerable_ratio=0.20, seed=seed, local_path=data_path)
    if dataset == "2wiki":
        return load_2wiki_subset(reg, max_samples=n, seed=seed)
    if dataset == "hotpotqa":
        return load_hotpotqa_subset(reg, max_samples=n, seed=seed)
    raise ValueError(dataset)


def all_at(ids, gold, k):
    return 1.0 if gold.issubset(set(ids[:k])) else 0.0


def run_one(args, seed, models, graph_device):
    embedder, span_binder, ce_model, decomposer = models
    exs, corpus = load(args.dataset, args.n, seed, args.data_path)

    sent_texts, spans, sent_ents, psents = [], [], [], []
    for p in corpus:
        ss = split_passage_sentences(p.text, max_sents=8)
        psents.append(ss)
        s0 = len(sent_texts)
        for s in ss:
            sent_texts.append(f"{p.title}: {s}")
            sent_ents.append(extract_passage_entities("", s)[1])
        spans.append((s0, len(sent_texts)))
    doc_embs = embedder.encode([f"{p.title}: {p.text}" for p in corpus], batch_size=256, max_length=512, normalize_embeddings=True)
    q_embs = embedder.encode([e.question for e in exs], batch_size=256, max_length=96, normalize_embeddings=True)
    sent_embs = embedder.encode(sent_texts, batch_size=512, max_length=96, normalize_embeddings=True).astype(np.float16)

    eng = BioInspiredRAGV32(
        device=graph_device,
        enable_v32_4hop_dag=True,
        num_macro_clusters=36,
        pure_subquery_only=not args.mix_original_query,
        decomposer=decomposer,
    )
    eng.index_corpus(corpus, doc_embs, sent_embs, spans, sent_ents, psents)
    trs = eng.retrieve_batch(exs, q_embs, embedder=embedder, span_binder=span_binder, top_k_eval=20, query_batch_size=128)
    agg0, recs0 = score_v32_traces(exs, trs, pooled_mode=False)
    ce_trs = eng.rerank_with_cross_encoder(ce_model, exs, trs, {}, top_k_eval=20, ce_batch_size=512)
    agg1, recs1 = score_v32_traces(exs, ce_trs, pooled_mode=False)

    sims = q_embs @ doc_embs.T
    dense_top = np.argsort(-sims, axis=1)[:, :28]
    pairs = [(ex.question, f"{corpus[d].title}: {corpus[d].text}") for ex, row in zip(exs, dense_top) for d in row]
    ce_scores = ce_model.predict(pairs, batch_size=512).reshape(len(exs), 28)

    per_q = []
    for i, ex in enumerate(exs):
        rec = {
            "qid": ex.qid, "qtype": ex.question_type, "answerable": ex.is_answerable,
            "bio0_all5": recs0[i]["all_at_5"], "bio0_all20": recs0[i]["all_at_20"],
            "bioce_all5": recs1[i]["all_at_5"], "bioce_all20": recs1[i]["all_at_20"],
            "bioce_mrr": recs1[i]["mrr"], "bioce_recall5": recs1[i]["recall_at_5"],
            "num_dag_nodes": recs0[i]["num_dag_nodes"], "cycles": recs0[i]["theta_cycles"],
            "latency_ms_0ce": trs[i].latency_ms, "latency_ms_ce": ce_trs[i].latency_ms,
            "subqueries": trs[i].instantiated_subqueries,
        }
        if ex.is_answerable and ex.gold_doc_ids:
            d_ids = [corpus[d].doc_id for d in dense_top[i]]
            dce_ids = [d_ids[j] for j in np.argsort(-ce_scores[i])]
            rec.update({
                "dense_all5": all_at(d_ids, ex.gold_doc_ids, 5), "dense_all20": all_at(d_ids, ex.gold_doc_ids, 20),
                "dce_all5": all_at(dce_ids, ex.gold_doc_ids, 5), "dce_all20": all_at(dce_ids, ex.gold_doc_ids, 20),
            })
        per_q.append(rec)
    return {
        "dataset": args.dataset, "data_path": args.data_path, "seed": seed, "tag": args.tag,
        "decomposer": args.decomposer_path or "regex", "arrow_style": args.arrow_style,
        "mix_original_query": args.mix_original_query,
        "n_questions": len(exs), "corpus_docs": len(corpus),
        "bio0_agg": agg0, "bioce_agg": agg1, "per_question": per_q,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["musique", "2wiki", "hotpotqa"], default="musique")
    ap.add_argument("--data_path", default=None, help="MuSiQue-format JSONL (required for --dataset musique)")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seeds", default="42,1,2")
    ap.add_argument("--decomposer_path", default=None)
    ap.add_argument("--arrow_style", default="whatis", choices=["whatis", "concat"])
    ap.add_argument("--mix_original_query", action="store_true", help="pure_subquery_only=False in Stage 4")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/runs.jsonl")
    args = ap.parse_args()
    if args.dataset == "musique" and not args.data_path:
        ap.error("--data_path is required for musique")

    torch.manual_seed(0)
    nn_device, nn_dtype, use_xla, graph_device, hw = detect_accelerators()
    embedder = StaticShapeBiEncoder("BAAI/bge-base-en-v1.5", nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)
    span_binder = NeuralSpanBinderBeam2("deepset/roberta-base-squad2", nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)
    ce_model = StaticShapeCrossEncoder("BAAI/bge-reranker-base", max_length=256, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)
    decomposer = LearnedDecomposer(args.decomposer_path, device=nn_device, arrow_style=args.arrow_style) if args.decomposer_path else None
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for seed in [int(s) for s in args.seeds.split(",")]:
        t = time.perf_counter()
        res = run_one(args, seed, (embedder, span_binder, ce_model, decomposer), graph_device)
        with open(args.out, "a") as f:
            f.write(json.dumps(res) + "\n")
        a0, a1 = res["bio0_agg"], res["bioce_agg"]
        print(f"[{args.dataset}|{args.tag}|seed={seed}] docs={res['corpus_docs']} 0-CE All@5/20={a0['All@5 (%)']}/{a0['All@20 (%)']} "
              f"+CE All@5/20={a1['All@5 (%)']}/{a1['All@20 (%)']} ({time.perf_counter()-t:.0f}s)", flush=True)
        if graph_device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
