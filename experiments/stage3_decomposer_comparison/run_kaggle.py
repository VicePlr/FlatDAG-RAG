"""Run the 10-question check before the full Kaggle evaluation."""
import json
from pathlib import Path
import subprocess
import sys


def run(workspace):
    import torch
    from huggingface_hub import hf_hub_download

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a Kaggle GPU.")
    print(f"GPU ready: {torch.cuda.get_device_name(0)}", flush=True)
    mount = Path("/kaggle/input")
    indexes = sorted(mount.rglob("biorag_musique_index.pt"))
    models = sorted(p.parent for p in mount.rglob("model.safetensors")
                    if (p.parent / "tokenizer.json").is_file())
    if len(indexes) != 1 or len(models) != 1:
        raise RuntimeError("Expected one mounted BioRAG index and one FLAN-T5-base checkpoint.")
    print(f"Mounted index: {indexes[0]}", flush=True)
    print(f"Mounted weights: {models[0]}", flush=True)
    files = {}
    for split in ("train", "dev"):
        print(f"Fetching MuSiQue-Full {split}", flush=True)
        files[split] = hf_hub_download(
            "bdsaglam/musique", f"musique_full_v1.0_{split}.jsonl", repo_type="dataset",
            revision="22873a4", cache_dir="/tmp/biorag_musique",
        )
        print(f"MuSiQue-Full {split} ready", flush=True)
    command = [
        sys.executable, "-u", str(workspace / "experiments/stage3_decomposer_comparison/compare.py"),
        "--flan-only", "--index", str(indexes[0]), "--flan", str(models[0]),
        "--train", files["train"], "--dev", files["dev"],
    ]
    output = Path("/kaggle/working")
    smoke = output / "smoke"
    print("Starting the 10-question smoke test", flush=True)
    subprocess.run([*command, "--smoke", "--out", str(smoke)], check=True)
    scores = json.loads((smoke / "flan_scores.json").read_text(encoding="utf-8"))
    predictions = [json.loads(line) for line in
                   (smoke / "flan_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    if (len(scores) != 10 or {row["hop_group"] for row in scores} != {"2hop", "3hop", "4hop"}
            or [row["qid"] for row in scores] != [row["qid"] for row in predictions]
            or not any(row["s4"]["is_decomposed"] for row in scores)):
        raise RuntimeError("The 10-question smoke test failed. Inspect the saved artifacts.")
    print("Smoke test passed. Starting the full held-out cohort.", flush=True)
    subprocess.run([*command, "--out", str(output / "full")], check=True)
    print("Full held-out cohort complete. Reports saved in /kaggle/working/full.", flush=True)
