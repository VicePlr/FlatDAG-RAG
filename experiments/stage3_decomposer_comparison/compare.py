"""Paired Stage 3–5 comparison on the cached MuSiQue corpus."""
import argparse
import csv
import gc
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from metrics import SLOT, align, musique_nodes, parse_raw, read_jsonl, step_scores, valid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def predict(name, args, examples):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from BioRAG import LLMQuestionDecomposer, parse_llm_dag_response

    log(f"Stage 3: loading {name} tokenizer and model")
    if name == "flan":
        tok = AutoTokenizer.from_pretrained(args.flan)
        net = AutoModelForSeq2SeqLM.from_pretrained(args.flan).to(
            "cuda" if torch.cuda.is_available() else "cpu").eval()

        def generate(q):
            inputs = tok(q, return_tensors="pt", truncation=True, max_length=128).to(net.device)
            ids = net.generate(**inputs, max_new_tokens=192, num_beams=4, do_sample=False)
            return tok.decode(ids[0], skip_special_tokens=True)
    else:
        llm = LLMQuestionDecomposer(args.qwen, load_in_4bit=not args.full_precision)

        def generate(q):
            prompt = llm.tokenizer.apply_chat_template(llm.build_messages(q), tokenize=False,
                                                       add_generation_prompt=True)
            return llm._generate_chunk([prompt], max_new_tokens=220)[0]

    log(f"Stage 3: {name} ready. Decomposing {len(examples)} questions")
    results = []
    with torch.inference_mode(), (args.out / f"{name}_predictions.jsonl").open("x", encoding="utf8") as f:
        for i, ex in enumerate(examples, start=1):
            show_progress = args.smoke or i == 1 or i % 25 == 0 or i == len(examples)
            if show_progress:
                log(f"Stage 3: {name} question {i}/{len(examples)} ({ex.qid})")
            start = time.perf_counter()
            raw = generate(ex.question)
            elapsed = (time.perf_counter() - start) * 1000
            nodes, json_ok = parse_raw(name, raw)
            ok = valid(nodes)
            obj = dict(nodes=nodes) if ok else {}
            if name == "qwen" and ok:
                from BioRAG.stage3_decompose import _extract_json_object
                obj = _extract_json_object(raw)
            plan = parse_llm_dag_response(ex.question, json.dumps(obj))
            row = dict(qid=ex.qid, question=ex.question, raw=raw, valid=ok, json_ok=json_ok,
                       ms=elapsed, plan=plan.to_dict(), nodes=nodes if ok else [])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            results.append(row)
    log(f"Stage 3: saved {len(results)} {name} predictions, "
        f"{sum(row['plan']['is_decomposed'] for row in results)} decomposed")
    return results


def select_examples(cache, args):
    def key(q):
        return " ".join(q.casefold().split())
    train_ids, train_questions = set(), set()
    for row in read_jsonl(args.train):
        train_ids.add(str(row["id"]))
        train_questions.add(key(row["question"]))
    refs = {(str(r["id"]), r.get("answerable", True), r["question"]):
            [s["question"] for s in r.get("question_decomposition", [])]
            for r in read_jsonl(args.dev)}
    selected, gold, positions = [], [], []
    for i, ex in enumerate(cache["examples"]):
        uid = ex.qid.removeprefix("musique_")
        ref = refs[uid, ex.is_answerable, ex.question]
        if uid in train_ids or key(ex.question) in train_questions:
            continue
        if ex.is_answerable and not ex.gold_doc_ids:
            raise ValueError(f"Missing supporting passages for {ex.qid}")
        selected.append(ex)
        gold.append(musique_nodes(ref))
        positions.append(i)
        if not args.smoke and len(selected) == args.limit:
            break
    if not selected:
        raise ValueError("No held-out examples in the cache.")
    if args.smoke:
        groups = {hop: [i for i, ex in enumerate(selected)
                        if ex.is_answerable and ex.num_hops == hop and len(gold[i]) == hop]
                  for hop in (2, 3, 4)}
        counts = {2: 4, 3: 3, 4: 3}
        if any(len(groups[hop]) < counts[hop] for hop in counts):
            raise ValueError("Expected at least 4 two-hop, 3 three-hop and 3 four-hop references.")
        rng = random.Random(42)
        sample = sorted(i for hop, count in counts.items() for i in rng.sample(groups[hop], count))
        return ([selected[i] for i in sample], [gold[i] for i in sample],
                cache["q_embs"][[positions[i] for i in sample]])
    return selected, gold, cache["q_embs"][positions]


def audit(args, examples, gold, outputs, matches):
    rng = random.Random(42)
    groups = defaultdict(list)
    for i, ref in enumerate(gold):
        if ref:
            groups[len(ref)].append(i)
    cards = []
    for indices in groups.values():
        for i in rng.sample(indices, min(args.audit_per_hop, len(indices))):
            for name, rows in outputs.items():
                cards.append((i, name, rows[i]["nodes"]))
    rng.shuffle(cards)
    packet, answer_key = [], []
    for number, (i, name, nodes) in enumerate(cards, 1):
        packet.append(dict(card=number, question=examples[i].question,
                           reference=gold[i], generated=nodes, manual_pairs=None))
        answer_key.append(dict(card=number, model=name, example=i, qid=examples[i].qid,
                               automatic_pairs=list(matches[name][i].items())))
    save(args.out / "audit_blinded.json", packet)
    save(args.out / "audit_private_key.json", answer_key)


def main(args):
    import numpy as np
    import torch
    from BioRAG import (BioInspiredRAGV32, DAGPlanV32, NeuralSpanBinderBeam2, StaticShapeBiEncoder,
                        StaticShapeCrossEncoder, aggregate_metrics, detect_accelerators, score_v32_traces)
    nn, dtype, xla, graph, hardware = detect_accelerators()
    log(f"Runtime: {hardware}; graph device {graph}")
    engine = BioInspiredRAGV32(device=graph, pure_subquery_only=True, enable_boost=False,
                               enable_penalty=False, enable_trap_penalty=False, num_macro_clusters=36)
    log(f"Loading cached Stage 1+2 index from {args.index}")
    cache = engine.load_index(args.index)
    log(f"Index ready: {len(engine.indexer.passages)} passages, {len(cache['examples'])} cached questions")
    log("Joining cached questions to dev references and checking training overlap")
    examples, gold, vectors = select_examples(cache, args)
    log(f"Selected {len(examples)} held-out questions")
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "settings.json", dict(arguments=vars_as_text(args), hardware=hardware,
         evaluated=len(examples), cached=len(cache["examples"]), torch_version=str(torch.__version__)))
    outputs = {}
    for name in (("flan",) if args.flan_only else ("flan", "qwen")):
        outputs[name] = predict(name, args, examples)
        gc.collect()
        torch.cuda.empty_cache()

    runtime = dict(nn_device=nn, nn_dtype=dtype, use_xla=xla)
    log("Loading BGE-base passage and question encoder")
    encoder = StaticShapeBiEncoder("BAAI/bge-base-en-v1.5", **runtime)
    log("Loading RoBERTa span binder")
    binder = NeuralSpanBinderBeam2("deepset/roberta-base-squad2", **runtime)
    log("Loading BGE reranker")
    ce = StaticShapeCrossEncoder("BAAI/bge-reranker-base", max_length=256, **runtime)
    def normalized(node):
        return SLOT.sub("the previous answer", node["template"])
    texts = sorted({normalized(n) for nodes in gold for n in nodes} |
                   {normalized(n) for rows in outputs.values() for r in rows for n in r["nodes"]})
    log(f"Embedding {len(texts)} unique steps for Stage 3 scoring")
    embeddings = dict(zip(texts, encoder.encode(texts, batch_size=32)))
    report, matches, table = {}, {}, []
    for name, rows in outputs.items():
        matches[name] = []
        records = []
        for i, (ex, row, ref) in enumerate(zip(examples, rows, gold)):
            show_progress = args.smoke or i == 0 or (i + 1) % 25 == 0 or i + 1 == len(examples)
            if show_progress:
                log(f"Stage 4: {name} retrieving {i + 1}/{len(examples)} ({ex.qid})")
            pred = row["nodes"]
            matrix = [[float(embeddings[normalized(p)] @ embeddings[normalized(g)]) for g in ref]
                      for p in pred]
            mapping = align(matrix, args.threshold)
            matches[name].append(mapping)
            plan = DAGPlanV32.from_dict(row["plan"])
            traces = engine.retrieve_batch([ex], vectors[i:i+1], encoder, binder,
                                           precomputed_plans={ex.qid:plan})
            _, s4 = score_v32_traces([ex], traces, pooled_mode=False)
            if show_progress:
                log(f"Stage 5: {name} reranking {i + 1}/{len(examples)}")
            reranked = engine.rerank_with_cross_encoder(ce, [ex], traces, {}, ce_batch_size=16)
            _, s5 = score_v32_traces([ex], reranked, pooled_mode=False)
            records.append(dict(qid=ex.qid, hop_group=ex.question_type,
                                steps=step_scores(pred, ref, mapping) if ref else None,
                                mapping=mapping, s4=s4[0], s5=s5[0]))
        save(args.out / f"{name}_scores.json", records)
        for group in ["all", *sorted({r["hop_group"] for r in records})]:
            ids = [i for i,r in enumerate(records) if group == "all" or r["hop_group"] == group]
            sub = [records[i] for i in ids]
            steps = [r["steps"] for r in sub if r["steps"] is not None]
            summary = dict(n=len(sub), n_reference=len(steps),
                           executable_pct=100*np.mean([rows[i]["valid"] for i in ids]),
                           decomposed_pct=100*np.mean([rows[i]["plan"]["is_decomposed"] for i in ids]),
                           latency_median_ms=float(np.median([rows[i]["ms"] for i in ids])),
                           latency_p95_ms=float(np.percentile([rows[i]["ms"] for i in ids],95)))
            if name == "qwen":
                summary["valid_json_pct"] = 100*np.mean([rows[i]["json_ok"] for i in ids])
            for metric in ("coverage","edge_f1"):
                summary[metric+"_pct"] = 100*np.mean([s[metric] for s in steps]) if steps else None
            for stage in ("s4","s5"):
                stage_rows = [r[stage] for r in sub]
                scores = aggregate_metrics(stage_rows)
                answerable = [r for r in stage_rows if r["is_answerable"]]
                for k in (5,20):
                    scores[f"Avg Hops @{k}"] = (np.mean([r[f"recall_at_{k}"]*r["num_hops"]
                                                         for r in answerable]) if answerable else None)
                summary[stage] = scores
            report[f"{name}/{group}"] = summary
            if any(r["s4"]["is_answerable"] for r in sub):
                table.append([name,group,summary["s4"]["All@5 (%)"],summary["s5"]["All@5 (%)"]])
    save(args.out / "report.json", report)
    with (args.out / "all_recall_at_5.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model","group","stage4_percent","stage5_percent"])
        writer.writerows(table)
    audit(args, examples, gold, outputs, matches)
    log(f"Saved metrics and audit samples in {args.out}")


def vars_as_text(args):
    return {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "train", "dev", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--flan", default=str(ROOT/"model/decomposer_flan_t5_base"))
    p.add_argument("--qwen", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--full-precision", action="store_true", help="Disable Qwen NF4 (uses FP16 on CUDA).")
    p.add_argument("--limit", type=int)
    p.add_argument("--flan-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Use 10 held-out examples across 2, 3 and 4 hops.")
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--audit-per-hop", type=int, default=10)
    args = p.parse_args()
    if not -1 <= args.threshold <= 1 or args.audit_per_hop < 1 or (args.limit is not None and args.limit < 1):
        p.error("Invalid threshold, audit sample size, or question limit.")
    if args.smoke and args.limit is not None:
        p.error("--smoke and --limit are mutually exclusive.")
    main(args)
