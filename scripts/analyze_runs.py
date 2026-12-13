"""Paired comparison of run tags (same dataset/data_path), per question type, with cluster bootstrap CIs.

Each answerable question is averaged over the seeds it appears in; CIs resample unique questions (paired across tags).
  python scripts/analyze_runs.py results/runs.jsonl --data_path dataset/musique/musique_full_train_val.jsonl --base regex
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--data_path", default=None)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tags", default=None, help="comma-separated tags to include (default: all)")
    ap.add_argument("--metrics", default="bioce_all5,bioce_all20,bio0_all5,bio0_all20")
    args = ap.parse_args()

    runs = [json.loads(l) for l in open(args.runs) if l.strip()]
    runs = [r for r in runs if (args.dataset is None or r["dataset"] == args.dataset)
            and (args.data_path is None or r["data_path"] == args.data_path)]
    tags = args.tags.split(",") if args.tags else sorted({r["tag"] for r in runs})
    tags = [args.base] + [t for t in tags if t != args.base]
    data = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["tag"] in tags:
            for q in r["per_question"]:
                if q["answerable"]:
                    data[r["tag"]][q["qid"]].append(q)
    common = set.intersection(*[set(data[t]) for t in tags])
    qtypes = sorted({data[args.base][q][0]["qtype"] for q in common}) + ["ALL"]
    rng = np.random.default_rng(0)

    def vec(tag, qt, key):
        qids = sorted(q for q in common if qt == "ALL" or data[tag][q][0]["qtype"] == qt)
        return np.array([np.mean([x[key] for x in data[tag][q]]) for q in qids])

    for key in args.metrics.split(","):
        print(f"\n===== {key} =====")
        for qt in qtypes:
            b = vec(args.base, qt, key)
            line = f"{qt:22s} n={len(b):4d} {args.base}={100*b.mean():5.1f}"
            for t in tags[1:]:
                d = vec(t, qt, key) - b
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(3000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                line += f" | {t}={100*(b.mean()+d.mean()):5.1f} Δ={100*d.mean():+5.1f} [{100*lo:+.1f},{100*hi:+.1f}]"
            print(line)


if __name__ == "__main__":
    main()
