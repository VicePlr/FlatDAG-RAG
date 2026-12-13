"""Stage 3 (learned): seq2seq question decomposer trained on MuSiQue *train* decompositions.

The model emits atomic steps separated by ``;;`` using MuSiQue's ``#k`` back-references, e.g.
``"Leines >> country ;; The #1 was named for whom?"``. Steps are converted into the same
``DAGPlanV32`` structure the rule-based planner produces, so Stages 4-5 are unchanged.
"""

from __future__ import annotations

import re
from typing import List, Optional

import torch

from .stage3_decompose import DAGPlanV32, DAGSubGoal

STEP_SEP = ";;"


def normalize_step(step: str, k: int, arrow_style: str = "whatis") -> str:
    """Map ``#j`` (j < k) to ``[SLOT_j]`` and Wikidata-style ``X >> relation`` steps to a question.

    ``arrow_style="whatis"`` -> ``"What is the {relation} of {X}?"`` (schema-level template);
    ``arrow_style="concat"`` -> ``"{X} {relation}?"``.
    """
    step = re.sub(r"#(\d+)", lambda m: f"[SLOT_{m.group(1)}]" if int(m.group(1)) < k else m.group(1), step.strip())
    if ">>" in step:
        head, relation = [part.strip() for part in step.split(">>", 1)]
        step = f"What is the {relation} of {head}" if arrow_style == "whatis" else f"{head} {relation}"
    step = re.sub(r"\s+", " ", step).strip(" ?")
    return step + "?"


def steps_to_plan(question: str, steps: List[str], max_nodes: int = 5, arrow_style: str = "whatis") -> DAGPlanV32:
    """Build a topologically layered DAG plan from an ordered list of decomposition steps."""
    steps = [s.strip() for s in steps if s.strip()][:max_nodes]
    if len(steps) <= 1:
        return DAGPlanV32(
            is_decomposed=False,
            is_dual_branch_comp=False,
            nodes=[DAGSubGoal(1, question.strip(), [], layer=1)],
            num_layers=1,
        )
    nodes: List[DAGSubGoal] = []
    layer_of = {}
    for k, raw in enumerate(steps, start=1):
        template = normalize_step(raw, k, arrow_style=arrow_style)
        deps = sorted({int(x) for x in re.findall(r"\[SLOT_(\d+)\]", template) if int(x) < k})
        layer_of[k] = 1 + max((layer_of[d] for d in deps), default=0)
        nodes.append(DAGSubGoal(slot_id=k, template=template, depends_on=deps, layer=layer_of[k]))
    return DAGPlanV32(is_decomposed=True, is_dual_branch_comp=False, nodes=nodes, num_layers=max(layer_of.values()))


class LearnedDecomposer:
    """Batched seq2seq decomposer (e.g. a fine-tuned ``google/flan-t5-base``) exposing ``plan_batch``."""

    def __init__(
        self,
        model_path: str,
        device: Optional[torch.device] = None,
        arrow_style: str = "whatis",
        num_beams: int = 4,
        max_nodes: int = 5,
        batch_size: int = 128,
    ):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(self.device).eval()
        self.arrow_style = arrow_style
        self.num_beams = num_beams
        self.max_nodes = max_nodes
        self.batch_size = batch_size

    @torch.no_grad()
    def decompose(self, questions: List[str]) -> List[List[str]]:
        outputs: List[List[str]] = []
        for start in range(0, len(questions), self.batch_size):
            enc = self.tokenizer(
                questions[start : start + self.batch_size],
                max_length=128,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            generated = self.model.generate(**enc, max_new_tokens=192, num_beams=self.num_beams)
            for text in self.tokenizer.batch_decode(generated, skip_special_tokens=True):
                outputs.append(text.split(STEP_SEP))
        return outputs

    def plan_batch(self, questions: List[str]) -> List[DAGPlanV32]:
        return [
            steps_to_plan(q, steps, max_nodes=self.max_nodes, arrow_style=self.arrow_style)
            for q, steps in zip(questions, self.decompose(questions))
        ]
