# EM-DAG-BP (0-CE, λ = 0.20) — Standalone Self-Contained Pipeline

> **Weights:** `model.safetensors` (`3.13 GB`) is excluded from Git (exceeds GitHub's 100 MB limit) and hosted on Google Drive: [flan_t5_large_flatdag_multibench.zip](https://drive.google.com/file/d/14c5CQ-4DSn5RvIj0eXHxQeimNndTi89Q/view) — unzip into `checkpoints/flan_t5_large_flatdag_multibench/`.

Self-contained bundle containing the complete **EM-DAG-BP (0-CE, λ = 0.20)** retrieval pipeline, full configuration (`config.json`), and trained multi-benchmark **FLAN-T5-Large** Stage 2 checkpoint (`3.13 GB`).

## Folder Structure

```text
experiments/em_dag_bp_0ce/
├── config.json                                   # All Stage 1–3.5 hyperparameters (0-CE, λ=0.20)
├── em_dag_bp_engine.py                           # EMDAGBPEngine (Closed-Loop M-Step Repair + Two-Pass Max-Product BP)
├── run_pipeline.py                               # One-command CLI runner (musique | 2wiki | hotpotqa)
├── FlatDAG/                                      # Complete graph-free FlatDAG package (self-contained copy)
├── checkpoints/
│   └── flan_t5_large_flatdag_multibench/         # Trained 780M FLAN-T5-Large Stage 2 checkpoint (3.13 GB)
└── results/
    └── em_dag_bp_musique_results.json            # Verified MuSiQue-Full results (42.50% All@5 / 70.18% R@5 / 60.00% All@20)
```

## Verified MuSiQue-Full Result (`EM-DAG-BP (0-CE, λ = 0.20)`)
- **All@5:** **`42.50%`** (`+5.38%` over `FlatDAG 0-CE` `37.12%`, `+3.62%` over `FlatDAG +CA1-CE` `38.88%`)
- **Recall@5:** **`70.18%`** | **All@20:** **`60.00%`** | **MRR:** **`90.30%`**
- **Sub-topologies (`All@5`):** `2hop: 77.9%` · `3hop1: 42.0%` · `3hop2: 21.3%` · `4hop1: 10.8%` · `4hop3: 26.3%`
- **Extra Latency:** **`+12.1 ms/q`** (`9.51 ms` amortized M-step repair + `2.55 ms` exact two-pass BP; **zero Cross-Encoder**)

## Quickstart

```bash
cd experiments/em_dag_bp_0ce
python run_pipeline.py --dataset musique --config config.json
```
