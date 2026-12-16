# FLAN-T5-base versus Qwen2.5-7B-Instruct

## FLAN-T5-base on Kaggle

Build the private GPU notebook from the repository root. It contains the Python sources in readable notebook cells and mounts the checkpoint as a private Kaggle dataset.

```sh
python experiments/stage3_decomposer_comparison/prepare_kaggle.py kaggle_jobs/flan-base-progress
```

The job mounts the existing Stage 1+2 Kaggle index. It downloads MuSiQue-Full train and dev from the same repository used by Stage 1, and uses the full train file as a conservative overlap filter for the checkpoint trained on a subset. It first runs four 2-hop, three 3-hop, and three 4-hop questions. The full run starts automatically after all 10 complete and at least one decomposed plan reaches retrieval. The job saves pilot outputs under `smoke/` and full-cohort outputs under `full/`.

## Local paired run

Run from the repository root in a BioRAG environment with PyTorch, Transformers, Accelerate and NumPy. CUDA NF4 inference also requires bitsandbytes. Mount the Stage 1+2 index named in [the guide](../../guide.md), the original MuSiQue-Full development JSONL and the training JSONL associated with the local checkpoint. Pass an unused output directory for each run.

```sh
python experiments/stage3_decomposer_comparison/compare.py --index /data/biorag_musique_index.pt --dev /data/musique_full_v1.0_dev.jsonl --train /data/musique_full_train_tune.jsonl --out results/paired
```

The runner selects cached examples in order and excludes overlap by training ID or normalized question text. It keeps the complete cached passage corpus. Use `--limit 4` for a smoke run. The default uses every eligible cached example. Both models see only the question. FLAN uses four beams and 192 output tokens. Qwen uses the repository's five demonstrations, greedy decoding and 220 output tokens. Generation latency includes tokenization and decoding, measured one question at a time with model loading excluded. GPU Qwen defaults to NF4; `--full-precision` disables quantization.

## Reading the output

- **all_recall_at_5.csv** compares Stage 4 and Stage 5 on the same answerable questions, overall and by hop group. A hit requires every supporting passage in the first five.
- **report.json** includes the guide's All@20, Recall@2/5/20, MRR, nDCG, support F1, average hops and native gating, latency and abstention diagnostics. The underlying scorer reports zero for metrics with empty denominators. Interpret abstention AUROC only for groups containing both classes.
- Stage 3 reports executable plan rate before fallback, decomposition rate, Qwen JSON validity, median and p95 latency, reference-step coverage and dependency-edge F1. Rates use percentages. Coverage and edge F1 are averaged over questions with references. Invalid outputs receive zero matched steps and retrieval uses BioRAG's original-question fallback. Each model's predictions JSONL retains raw output, parsed nodes, latency and the actual retrieval plan. Scores JSON retains per-question alignments and retrieval metrics.
- The semantic matcher embeds normalized step text with BGE-base, masks slot numbers, and finds a one-to-one alignment maximizing the number of matches above a fixed cosine threshold, then total similarity. The default 0.85 is a proposed operating point. Fix it on separate calibration questions before evaluating. Gold edges come from numbered references. A predicted edge counts only when both endpoints align and the directed edge exists in the reference.
- **audit_blinded.json** contains the same sampled questions for both models shuffled into anonymous cards (seed 42, up to ten questions per reference hop count). Give only this file to the reviewer. Fill each `manual_pairs` with one-based [generated step, reference step] pairs or an empty list. Decide whether the steps ask for the same fact given their dependencies. Keep the model identity and matcher output hidden until review is complete.

```sh
python experiments/stage3_decomposer_comparison/score_audit.py completed_review.json results/paired/audit_private_key.json
```

Stage 4 uses pure subqueries with boost and penalties disabled as in the guide's cache example. Stage 5 consumes that model's own Stage 4 traces. There is no answer-generation stage in this comparison.
