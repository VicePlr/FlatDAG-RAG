# Google Colab GPU Runner for FlatDAG-RAG

Run **FlatDAG-RAG** (Stage 2 `FLAN-T5-Large` / `Qwen2.5-7B`, Stage 1–4 online evaluation across MuSiQue / 2Wiki / HotpotQA) and **SOTA Baselines** (`HopRAG`, `HippoRAG 2`, `GFM-RAG`, `LinearRAG`, `G³RAG`) on Google Colab GPU with automatic **Google Drive persistence**.

## 1-Click Launch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VicePlr/FlatDAG-RAG/blob/main/colab/FlatDAG_Colab_Runner.ipynb)

Direct URL:
- https://colab.research.google.com/github/VicePlr/FlatDAG-RAG/blob/main/colab/FlatDAG_Colab_Runner.ipynb

## Quick Setup (2 Minutes)

1. Open the link above in Google Colab.
2. Select GPU runtime: **`Runtime → Change runtime type → Hardware accelerator: GPU`** (Free **T4 15 GB**, or Colab Pro **L4 24 GB / A100 40 GB**).
3. *(Optional, for pulling Kaggle checkpoints like `flan_t5_large_flatdag_musique` or private HF models)* Click the **Key (Secrets)** icon in the left Colab sidebar and add:
   - `HF_TOKEN`
   - `KAGGLE_API_TOKEN`
   - `KAGGLE_USERNAME` = `hongtrnghiu`
4. Run **Cells 1 → 3** to mount Google Drive (`/content/drive/MyDrive/FlatDAG_RAG/`) and clone `FlatDAG-RAG`.
5. Run **Cell 4A** (pick `DATASET = musique | 2wiki | hotpotqa` and `DECOMPOSER_SOURCE = kaggle_flan_t5 | drive_flan_t5 | qwen_7b`). All outputs save automatically to `/content/drive/MyDrive/FlatDAG_RAG/results/` so nothing is lost on disconnect.

## GPU VRAM & Runtime Guide

| Task | Free T4 (15 GB) | L4 (24 GB) | A100 (40 GB) |
|---|---:|---:|---:|
| FlatDAG-RAG online eval (`FLAN-T5-Large` + `BGE-base` + `RoBERTa` + `CE`) | ~6–8 min / benchmark | ~3–4 min | ~2 min |
| `vLLM` `Qwen2.5-7B-Instruct-AWQ` (`--gpu-memory-utilization`) | `0.68` (auto-set) | `0.85` (auto-set) | `0.85` (auto-set) |
| Stage 2 `FLAN-T5-Large` fine-tuning (3 epochs, ~20k examples) | ~90 min (1× T4) | ~35 min | ~15 min |
