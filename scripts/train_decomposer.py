"""Fine-tune a seq2seq model (flan-t5) to decompose MuSiQue questions. Train ONLY on the TUNE split of MuSiQue train."""
import argparse
import json
import math
import random
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

D = "dataset/musique"
SEP = " ;; "


def load_pairs(path):
    seen, pairs = set(), []
    for l in open(path):
        r = json.loads(l)
        q = r["question"].strip()
        if q in seen:
            continue
        seen.add(q)
        pairs.append((q, SEP.join(s["question"].strip() for s in r["question_decomposition"])))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/flan-t5-small")
    ap.add_argument("--train_file", default=f"{D}/musique_full_train_tune.jsonl")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bsz", type=int, default=64)
    ap.add_argument("--out", default="model/decomposer_flan_t5_small")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    pairs = load_pairs(args.train_file)
    random.shuffle(pairs)
    n_in = max(500, len(pairs) // 20)
    inner_val, train = pairs[:n_in], pairs[n_in:]
    print(f"train pairs={len(train)} inner-val pairs={len(inner_val)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_total = args.epochs * math.ceil(len(train) / args.bsz)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * max(0.0, 1 - s / steps_total))

    def batch_loss(batch):
        enc = tok([b[0] for b in batch], max_length=128, truncation=True, padding=True, return_tensors="pt").to("cuda")
        lab = tok([b[1] for b in batch], max_length=192, truncation=True, padding=True, return_tensors="pt").input_ids.to("cuda")
        lab[lab == tok.pad_token_id] = -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**enc, labels=lab).loss

    best = 1e9
    for ep in range(args.epochs):
        model.train()
        random.shuffle(train)
        t0, tot = time.perf_counter(), 0.0
        for i in range(0, len(train), args.bsz):
            loss = batch_loss(train[i : i + args.bsz])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            vl = sum(batch_loss(inner_val[i : i + 128]).item() for i in range(0, len(inner_val), 128)) / math.ceil(len(inner_val) / 128)
        print(f"epoch {ep+1}: train_loss={tot/math.ceil(len(train)/args.bsz):.4f} inner_val_loss={vl:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        if vl < best:
            best = vl
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
    print("best inner-val loss", best)


if __name__ == "__main__":
    main()
