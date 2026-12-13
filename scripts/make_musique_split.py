"""Component-disjoint TUNE / VAL split of MuSiQue-Full *train* (dev is never touched).

MuSiQue builds dev from single-hop questions that never occur in train. To mimic that, a VAL question is kept
only if *all* its single-hop components are VAL components; TUNE keeps questions with no VAL component; mixed
questions are dropped. Deep (3/4-hop) questions are seeded first, preferring rarely shared components, so TUNE
still keeps enough deep questions for training. NOTE: this biases VAL toward questions built from rare components.
"""
import argparse
import json
import random
from collections import Counter


def comps(r):
    return {s["id"] for s in r["question_decomposition"]}


def hop(r):
    return r["id"].split("__")[0][:4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_file", default="dataset/musique/musique_full_v1.0_train.jsonl")
    ap.add_argument("--out_prefix", default="dataset/musique/musique_full_train")
    ap.add_argument("--val_targets", default="4hop=250,3hop=400,2hop=800")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.train_file) if l.strip()]
    rng = random.Random(args.seed)
    ans = [r for r in rows if r["answerable"]]
    rng.shuffle(ans)
    deg = Counter(c for r in ans for c in comps(r))
    ans.sort(key=lambda r: sum(deg[c] for c in comps(r)))
    target = {k: int(v) for k, v in (kv.split("=") for kv in args.val_targets.split(","))}

    val_comps, picked = set(), Counter()
    for h in ("4hop", "3hop", "2hop"):
        for r in ans:
            if picked[h] >= target[h]:
                break
            if hop(r) == h:
                val_comps |= comps(r)
                picked[h] += 1

    split = {"tune": [], "val": [], "drop": []}
    for r in rows:
        c = comps(r)
        key = "val" if c <= val_comps else ("tune" if c.isdisjoint(val_comps) else "drop")
        split[key].append(r)
    for k, v in split.items():
        a = [r for r in v if r["answerable"]]
        print(k, "rows", len(v), "answerable", len(a), dict(Counter(hop(r) for r in a)))
    tc = set().union(*[comps(r) for r in split["tune"]])
    vc = set().union(*[comps(r) for r in split["val"]])
    assert not (tc & vc), "tune/val component overlap"
    for k in ("tune", "val"):
        with open(f"{args.out_prefix}_{k}.jsonl", "w") as f:
            for r in split[k]:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
