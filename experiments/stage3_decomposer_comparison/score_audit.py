"""Compare the completed blinded review with the automatic matcher."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def score(packet, key):
    cards = {c["card"]: c for c in packet}
    if len(cards) != len(packet) or set(cards) != {k["card"] for k in key} or len(cards) != len(key):
        raise ValueError("Review cards and private key must correspond one to one.")
    totals = defaultdict(Counter)
    for k in key:
        card = cards[k["card"]]
        pairs = card["manual_pairs"]
        if not isinstance(pairs, list):
            raise ValueError(f"Complete card {card['card']}. Use [] for no matches.")
        seen_p, seen_g = set(), set()
        for p, g in pairs:
            if (type(p) is not int or type(g) is not int or not 1 <= p <= len(card["generated"])
                    or not 1 <= g <= len(card["reference"]) or p in seen_p or g in seen_g):
                raise ValueError(f"Invalid manual alignment on card {card['card']}")
            seen_p.add(p)
            seen_g.add(g)
        manual = set(map(tuple, pairs))
        auto = set(map(tuple, k["automatic_pairs"]))
        totals[k["model"]].update(correct=len(auto & manual), missed=len(manual-auto),
                                  false_matches=len(auto-manual), cards=1)
    for t in totals.values():
        for label, errors in [("precision","false_matches"), ("recall","missed")]:
            denom = t["correct"] + t[errors]
            t[label] = t["correct"]/denom if denom else None
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("completed_packet", type=Path)
    p.add_argument("private_key", type=Path)
    args = p.parse_args()
    print(json.dumps(score(json.loads(args.completed_packet.read_text(encoding="utf8")),
                           json.loads(args.private_key.read_text(encoding="utf8"))), indent=2))
