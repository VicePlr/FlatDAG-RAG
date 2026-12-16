"""Build the private Kaggle job folder without checkpoint weights or credentials."""
import argparse
import json
from pathlib import Path


def prepare(destination, checkpoint, stage3_only=False, stage4_only=False, stage3_retrained=False,
            stage3_continued=False):
    experiment = Path(__file__).resolve().parent
    root = experiment.parents[1]
    workspace = Path("/tmp/biorag_experiment")
    sources = sorted((root / "BioRAG").glob("*.py"))
    entry = "run_stage3_kaggle" if stage3_only or stage3_retrained or stage3_continued else "run_kaggle"
    if stage4_only:
        entry = "run_stage4_kaggle"
    sources += [experiment / name for name in ("compare.py", "metrics.py", f"{entry}.py")]
    destination.mkdir(parents=True, exist_ok=True)

    def cell(source):
        return dict(cell_type="code", metadata={}, source=source.splitlines(keepends=True),
                    outputs=[], execution_count=None)

    experiment_dir = experiment.relative_to(root).as_posix()
    cells = [cell(
        "from pathlib import Path\n"
        f"root = Path({workspace.as_posix()!r})\n"
        "(root / 'BioRAG').mkdir(parents=True, exist_ok=True)\n"
        f"(root / {experiment_dir!r}).mkdir(parents=True, exist_ok=True)\n"
    )]
    for path in sources:
        target = workspace / path.relative_to(root).as_posix()
        cells.append(cell(f"%%writefile {target.as_posix()}\n{path.read_text(encoding='utf-8')}"))
    run_call = "run(root, compare_with_previous=True)" if stage3_retrained else "run(root)"
    if stage3_continued:
        run_call = 'run(root, compare_with_previous=True, training_output="training_continued")'
    cells.append(cell(
        "import sys\n"
        f"sys.path.insert(0, str(root / {experiment_dir!r}))\n"
        f"from {entry} import run\n{run_call}\n"
    ))
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=4, metadata={
        "kernelspec": dict(display_name="Python 3", language="python", name="python3")
    })
    (destination / "flan_base_musique.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    metadata = {
        "id": ("hongtrnghiu/biorag-stage3-flan-t5-base-musique" if stage3_only
               else "hongtrnghiu/biorag-flan-t5-base-musique-progress"),
        "title": ("BioRAG Stage3 FLAN T5 Base MuSiQue" if stage3_only
                  else "BioRAG FLAN T5 Base MuSiQue Progress"),
        "code_file": "flan_base_musique.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [checkpoint],
        "kernel_sources": ["hongtrnghiu/biorag-stage1-indexing-musique"],
        "competition_sources": [],
    }
    if stage4_only:
        metadata.update(
            id="hongtrnghiu/biorag-stage4-flan-t5-base-musique",
            title="BioRAG Stage4 FLAN T5 Base MuSiQue",
            dataset_sources=[],
            kernel_sources=[*metadata["kernel_sources"], "hongtrnghiu/biorag-stage3-flan-t5-base-musique"],
        )
    if stage3_retrained:
        metadata.update(
            id="hongtrnghiu/biorag-stage3-flan-t5-base-retrained-musique",
            title="BioRAG Stage3 FLAN T5 Base Retrained MuSiQue",
            dataset_sources=[],
            kernel_sources=[
                *metadata["kernel_sources"],
                "hongtrnghiu/biorag-flan-t5-base-training-musique",
                "hongtrnghiu/biorag-stage3-flan-t5-base-musique",
            ],
        )
    if stage3_continued:
        metadata.update(
            id="hongtrnghiu/biorag-stage3-flan-t5-base-continued-musique",
            title="BioRAG Stage3 FLAN T5 Base Continued MuSiQue",
            dataset_sources=[],
            kernel_sources=[
                *metadata["kernel_sources"],
                "hongtrnghiu/biorag-flan-t5-base-musique-10-more-epochs",
                "hongtrnghiu/biorag-stage3-flan-t5-base-musique",
            ],
        )
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--checkpoint", default="hongtrnghiu/biorag-flan-t5-base-checkpoint")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--stage3-only", action="store_true")
    stages.add_argument("--stage4-only", action="store_true")
    stages.add_argument("--stage3-retrained", action="store_true")
    stages.add_argument("--stage3-continued", action="store_true")
    args = parser.parse_args()
    prepare(args.destination, args.checkpoint, stage3_only=args.stage3_only,
            stage4_only=args.stage4_only, stage3_retrained=args.stage3_retrained,
            stage3_continued=args.stage3_continued)
