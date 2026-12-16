"""Standalone FLAN-T5-base decomposition on the cached MuSiQue cohort."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace

from compare import audit, log, predict, save, select_examples
from metrics import SLOT, align, step_scores


def score_plans(examples, gold, rows, args):
    import numpy as np
    from BioRAG import StaticShapeBiEncoder, detect_accelerators

    nn, dtype, xla, _, _ = detect_accelerators()
    log("Stage 3 scoring: loading BGE-base for subquestion alignment")
    encoder = StaticShapeBiEncoder("BAAI/bge-base-en-v1.5", nn_device=nn, nn_dtype=dtype, use_xla=xla)

    def normalized(node):
        return SLOT.sub("the previous answer", node["template"])

    texts = sorted({normalized(n) for nodes in gold for n in nodes} |
                   {normalized(n) for row in rows for n in row["nodes"]})
    log(f"Stage 3 scoring: embedding {len(texts)} unique subquestions")
    embeddings = dict(zip(texts, encoder.encode(texts, batch_size=32)))
    records, matches = [], []
    for ex, ref, row in zip(examples, gold, rows):
        pred = row["nodes"]
        matrix = [[float(embeddings[normalized(p)] @ embeddings[normalized(g)]) for g in ref]
                  for p in pred]
        mapping = align(matrix, args.threshold)
        matches.append(mapping)
        records.append(dict(qid=ex.qid, hop_group=ex.question_type, mapping=mapping,
                            steps=step_scores(pred, ref, mapping) if ref else None))
    report = {}
    for group in ["all", *sorted({r["hop_group"] for r in records})]:
        positions = [i for i, r in enumerate(records) if group == "all" or r["hop_group"] == group]
        scores = [records[i]["steps"] for i in positions if records[i]["steps"] is not None]
        times = [rows[i]["ms"] for i in positions]
        report[group] = dict(
            n=len(positions), n_reference=len(scores),
            executable_pct=100 * np.mean([rows[i]["valid"] for i in positions]),
            decomposed_pct=100 * np.mean([rows[i]["plan"]["is_decomposed"] for i in positions]),
            latency_median_ms=np.median(times), latency_p95_ms=np.percentile(times, 95),
            gold_step_coverage_pct=100 * np.mean([s["coverage"] for s in scores]) if scores else None,
            dependency_edge_f1_pct=100 * np.mean([s["edge_f1"] for s in scores]) if scores else None,
        )
    save(args.out / "stage3_report.json", report)
    save(args.out / "stage3_scores.json", records)
    audit(args, examples, gold, {"flan": rows}, {"flan": matches})
    log(f"Stage 3 report saved: {report['all']}")
    return report


def compare_reports(previous, current, current_label="retrained"):
    if set(previous) != set(current):
        raise ValueError("Current and previous reports have different cohort groups.")
    metrics = ("gold_step_coverage_pct", "dependency_edge_f1_pct")
    comparison = {}
    for group, result in current.items():
        old = previous[group]
        if (old["n"], old["n_reference"]) != (result["n"], result["n_reference"]):
            raise ValueError(f"Current and previous counts differ for {group}.")
        comparison[group] = {"n": result["n"]}
        for metric in metrics:
            comparison[group][metric] = {
                "previous": old[metric],
                current_label: result[metric],
                "delta_pp": result[metric] - old[metric],
            }
    return comparison


def cohort_identity(rows):
    return [(row["qid"], row["question"], row["is_answerable"]) for row in rows]


def run(_workspace, compare_with_previous=False, training_output="training"):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from BioRAG import DAGPlanV32, QAExample, save_decomposed_plans

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 3 requires a Kaggle GPU.")
    log(f"GPU ready: {torch.cuda.get_device_name(0)}")
    mount = Path("/kaggle/input")
    index, = mount.rglob("biorag_musique_index.pt")
    pattern = (f"{training_output}/best_checkpoint/model.safetensors"
               if compare_with_previous else "model.safetensors")
    weights, = (p.parent for p in mount.rglob(pattern)
                if (p.parent / "tokenizer.json").is_file())
    if compare_with_previous:
        previous_dags, = mount.rglob("full/flan_stage3_dags.json")
        previous_cohort = cohort_identity(json.loads(previous_dags.read_text(encoding="utf-8"))["items"])
        previous_report = json.loads((previous_dags.parent / "stage3_report.json").read_text(encoding="utf-8"))
        log(f"Previous run cohort loaded: {len(previous_cohort)} questions")
    log(f"Using checkpoint at {weights}")
    checkpoint_info = {}
    if compare_with_previous:
        training_report = json.loads((weights.parent / "training_metrics.json").read_text(encoding="utf-8"))
        checkpoint_info = {
            "training_output": training_output,
            "best_epoch": training_report["best_epoch"],
            "validation_loss": training_report["best_validation_loss"],
        }
        log(f"Checkpoint training metadata: {checkpoint_info}")
    log(f"Reading the question cohort from {index}")
    payload = torch.load(index, map_location="cpu", weights_only=False)
    examples = [QAExample(**row) for row in payload["examples"]]
    del payload
    # The shared selector needs an aligned array, but Stage 3 only reads question text.
    cohort = dict(examples=examples, q_embs=np.empty((len(examples), 0)))
    files = {}
    for split in ("train", "dev"):
        log(f"Fetching MuSiQue-Full {split} for overlap checking and reference steps")
        files[split] = hf_hub_download(
            "bdsaglam/musique", f"musique_full_v1.0_{split}.jsonl", repo_type="dataset",
            revision="22873a4", cache_dir="/tmp/biorag_musique",
        )
    for smoke in (True, False):
        output = Path("/kaggle/working") / ("smoke" if smoke else "full")
        output.mkdir()
        args = SimpleNamespace(out=output, flan=str(weights), smoke=smoke, limit=None,
                               threshold=0.85, audit_per_hop=10, **files)
        log(f"Selecting {'the 10-question smoke test' if smoke else 'the full cohort'}")
        selected, gold, _ = select_examples(cohort, args)
        if compare_with_previous and not smoke:
            identities = [(ex.qid, ex.question, ex.is_answerable) for ex in selected]
            if identities != previous_cohort or len(identities) != 1000:
                raise ValueError("The retrained model must use the identical 1,000-question cohort.")
        rows = predict("flan", args, selected)
        plans = [DAGPlanV32.from_dict(row["plan"]) for row in rows]
        save_decomposed_plans(selected, plans, output / "flan_stage3_dags.json",
                              metadata=dict(model="flan-t5-base", smoke=smoke, **checkpoint_info))
        if smoke and (len(plans) != 10 or not any(plan.is_decomposed for plan in plans)):
            raise RuntimeError("Stage 3 smoke test failed. Inspect the saved predictions.")
        if smoke:
            log("Stage 3 smoke test passed. Starting the full held-out cohort.")
        else:
            gc.collect()
            torch.cuda.empty_cache()
            report = score_plans(selected, gold, rows, args)
            if compare_with_previous:
                label = "continued" if training_output == "training_continued" else "retrained"
                comparison = compare_reports(previous_report, report, current_label=label)
                save(output / "stage3_checkpoint_comparison.json", comparison)
                log(f"Checkpoint comparison: {comparison['all']}")
    log("Stage 3 complete. full/flan_stage3_dags.json is ready for Stage 4.")
