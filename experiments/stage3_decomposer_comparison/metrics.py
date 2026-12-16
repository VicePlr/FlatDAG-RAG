"""Stage 3 format checks and scoring. All step IDs are one-based."""
import json
import re
from functools import lru_cache

SLOT = re.compile(r"\[SLOT_(\d+)\]")


def musique_nodes(steps):
    nodes = []
    for i, text in enumerate(steps, 1):
        text = re.sub(r"#(\d+)", r"[SLOT_\1]", text.strip())
        if ">>" in text:
            subject, relation = text.split(">>", 1)
            text = f"What is the {relation.strip()} of {subject.strip()}?"
        refs = sorted(set(map(int, SLOT.findall(text))))
        nodes.append(dict(slot_id=i, template=text, depends_on=refs))
    return nodes


def valid(nodes):
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 5:
        return False
    for i, n in enumerate(nodes, 1):
        if not isinstance(n, dict) or type(n.get("slot_id")) is not int or n["slot_id"] != i:
            return False
        text, deps = n.get("template"), n.get("depends_on")
        if not isinstance(text, str) or not text.strip() or not isinstance(deps, list):
            return False
        if any(type(d) is not int or not 1 <= d < i for d in deps):
            return False
        if set(map(int, SLOT.findall(text))) != set(deps) or "[SLOT" in SLOT.sub("", text):
            return False
    return True


def parse_raw(model, raw):
    if model == "flan":
        return musique_nodes(raw.split(";;")), None
    from BioRAG.stage3_decompose import _extract_json_object
    obj = _extract_json_object(raw)
    return (obj or {}).get("nodes", []), obj is not None


def align(scores, threshold):
    """Maximum cardinality one-to-one matching above threshold, then highest total cosine."""
    @lru_cache(None)
    def best(i, used):
        if i == len(scores):
            return 0, 0., ()
        winner = best(i + 1, used)
        for j, value in enumerate(scores[i]):
            if used & (1 << j) or value < threshold:
                continue
            count, weight, pairs = best(i + 1, used | (1 << j))
            winner = max(winner, (count + 1, weight + value, ((i+1, j+1),) + pairs))
        return winner
    return dict(best(0, 0)[2])


def edges(nodes):
    return {(d, n["slot_id"]) for n in nodes for d in n["depends_on"]}


def step_scores(pred, gold, mapping):
    predicted, expected = edges(pred), edges(gold)
    hits = sum((mapping.get(a), mapping.get(b)) in expected for a, b in predicted)
    denominator = len(predicted) + len(expected)
    return dict(coverage=len(mapping)/len(gold),
                edge_f1=2*hits/denominator if denominator else 1.)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
