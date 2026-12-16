"""Stage 4 retrieval using persisted FLAN-T5-base plans and the cached Stage 1+2 index."""
from dataclasses import asdict, fields, replace
from hashlib import sha256
import json
from pathlib import Path

from compare import log, save


def trace_record(example, trace):
    record = dict(qid=example.qid, question=example.question, is_answerable=example.is_answerable)
    for field in fields(trace):
        value = getattr(trace, field.name)
        if field.name == "final_passages":
            value = [{k: v for k, v in vars(scored).items() if k != "passage"}
                     for scored in value]
        elif field.name == "pool_cycle_pots":
            value = value.tolist()
        elif field.name == "verified_subqueries":
            value = [asdict(query) for query in value]
        elif isinstance(value, set):
            value = sorted(value)
        record[field.name] = value
    return record


def aligned_examples(items, examples, vectors):
    index = {(ex.qid, ex.question, ex.is_answerable): i for i, ex in enumerate(examples)}
    keys = [(item["qid"], item["question"], item["is_answerable"]) for item in items]
    if not keys or len(set(keys)) != len(keys) or len(index) != len(examples):
        raise ValueError("Empty Stage 3 output or ambiguous question records.")
    positions = [index[key] for key in keys]
    return [examples[i] for i in positions], vectors[positions]


def retrieve_cohort(engine, cache, dag_path, embedder, binder, out, batch_size, corpus_sha256):
    from BioRAG import DAGPlanV32, aggregate_metrics, score_v32_traces

    payload = json.loads(dag_path.read_text(encoding="utf-8"))
    items = payload["items"]
    examples, vectors = aligned_examples(items, cache["examples"], cache["q_embs"])
    plans = [DAGPlanV32.from_dict(item["plan"]) for item in items]
    if out.name == "smoke" and (len(examples) != 10 or not any(p.is_decomposed for p in plans)):
        raise ValueError("Expected 10 smoke plans, including at least one decomposed question.")
    out.mkdir()
    scores = []
    log(f"Stage 4 {out.name}: {len(examples)} questions from {dag_path}")
    with (out / "stage4_traces.jsonl").open("x", encoding="utf-8") as trace_file:
        for start in range(0, len(examples), batch_size):
            stop = min(start + batch_size, len(examples))
            batch = examples[start:stop]
            # MuSiQue answerable and unanswerable variants can share a qid.
            retrieval_batch = [replace(ex, qid=str(i)) for i, ex in enumerate(batch, start=start)]
            batch_plans = {ex.qid: plan for ex, plan in zip(retrieval_batch, plans[start:stop])}
            log(f"Stage 4 {out.name}: retrieving questions {start + 1}–{stop} of {len(examples)}")
            traces = engine.retrieve_batch(retrieval_batch, vectors[start:stop], embedder, binder,
                                           top_k_eval=20, query_batch_size=batch_size,
                                           precomputed_plans=batch_plans)
            if len(traces) != len(batch):
                raise RuntimeError("Stage 4 returned an incomplete batch.")
            _, batch_scores = score_v32_traces(batch, traces, pooled_mode=False)
            scores.extend(batch_scores)
            for ex, trace in zip(batch, traces):
                trace_file.write(json.dumps(trace_record(ex, trace), ensure_ascii=False) + "\n")
            trace_file.flush()
    report = {}
    for group in ["all", *sorted({score["question_type"] for score in scores})]:
        rows = [score for score in scores if group == "all" or score["question_type"] == group]
        answerable = [score for score in rows if score["is_answerable"]]
        report[group] = dict(n=len(rows), n_answerable=len(answerable), **aggregate_metrics(rows))
        for k in (5, 20):
            report[group][f"Avg Hops @{k}"] = (sum(r[f"recall_at_{k}"] * r["num_hops"] for r in answerable)
                                               / len(answerable) if answerable else None)
    save(out / "stage4_report.json", report)
    save(out / "stage4_scores.json", scores)
    save(out / "stage4_manifest.json", dict(trace_format=1, corpus_order_sha256=corpus_sha256,
                                             n_queries=len(scores), query_batch_size=batch_size,
                                             stage3_dags_sha256=sha256(dag_path.read_bytes()).hexdigest()))
    log(f"Stage 4 {out.name} complete. AllRecall@5 = {report['all']['All@5 (%)']:.2f}%")


def run(_workspace):
    import torch
    from BioRAG import BioInspiredRAGV32, NeuralSpanBinderBeam2, StaticShapeBiEncoder, detect_accelerators

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 4 requires a Kaggle GPU.")
    nn, dtype, xla, graph, hardware = detect_accelerators()
    log(f"Runtime: {hardware}")
    mount = Path("/kaggle/input")
    index, = mount.rglob("biorag_musique_index.pt")
    dag_paths = {}
    for cohort in ("smoke", "full"):
        dag_paths[cohort], = mount.rglob(f"{cohort}/flan_stage3_dags.json")
    log(f"Restoring cached index from {index}")
    engine = BioInspiredRAGV32(device=graph, enable_v32_4hop_dag=True, pure_subquery_only=True,
                               enable_penalty=False, enable_boost=False, enable_trap_penalty=False,
                               num_macro_clusters=36)
    cache = engine.load_index(index)
    corpus_sha256 = sha256(json.dumps([p.doc_id for p in engine.indexer.passages]).encode()).hexdigest()
    runtime = dict(nn_device=nn, nn_dtype=dtype, use_xla=xla)
    log("Loading BGE-base encoder")
    embedder = StaticShapeBiEncoder("BAAI/bge-base-en-v1.5", **runtime)
    log("Loading RoBERTa span binder")
    binder = NeuralSpanBinderBeam2("deepset/roberta-base-squad2", **runtime)
    for cohort, batch_size in (("smoke", 1), ("full", 16)):
        retrieve_cohort(engine, cache, dag_paths[cohort], embedder, binder,
                        Path("/kaggle/working") / cohort, batch_size, corpus_sha256)
    log("Stage 4 complete. Use the full retrieval traces and manifest as Stage 5 inputs.")
