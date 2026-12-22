"""Stage 2: Query-Side DAG Decomposition (zero-regex, few-shot LLM planner)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import torch

_SLOT_FIND_RE = re.compile(r"\[SLOT_(\d+)\]")
_HASH_SLOT_RE = re.compile(r"#(\d+)")
_STEP_PREFIX_RE = re.compile(r"^\s*(\d+)\s*[:\.\)]\s*(.+)$")

T5_DECOMPOSE_PREFIX = "Decompose into sub-questions: "

# Synthetic few-shot examples with zero overlap with MuSiQue, HotpotQA, or 2WikiMultiHopQA dev sets.
FEW_SHOT_DAG_EXAMPLES: List[Tuple[str, Dict[str, Any]]] = [
    (
        "Where was the director of The Glass Orchard born?",
        {
            "is_direct_comp": False,
            "nodes": [
                {"slot_id": 1, "template": "Who directed The Glass Orchard?", "depends_on": []},
                {"slot_id": 2, "template": "Where was [SLOT_1] born?", "depends_on": [1]},
            ],
        },
    ),
    (
        "What river flows through the capital of the country where the founder of Solaris Motors was born?",
        {
            "is_direct_comp": False,
            "nodes": [
                {"slot_id": 1, "template": "Who is the founder of Solaris Motors?", "depends_on": []},
                {"slot_id": 2, "template": "What country was [SLOT_1] born in?", "depends_on": [1]},
                {"slot_id": 3, "template": "What is the capital of [SLOT_2]?", "depends_on": [2]},
                {"slot_id": 4, "template": "What river flows through [SLOT_3]?", "depends_on": [3]},
            ],
        },
    ),
    (
        "Who is the mayor of the city where the university attended by the composer of Midnight Echoes is located?",
        {
            "is_direct_comp": False,
            "nodes": [
                {"slot_id": 1, "template": "Who is the composer of Midnight Echoes?", "depends_on": []},
                {"slot_id": 2, "template": "Which university did [SLOT_1] attend?", "depends_on": [1]},
                {"slot_id": 3, "template": "What city is [SLOT_2] located in?", "depends_on": [2]},
                {"slot_id": 4, "template": "Who is the mayor of [SLOT_3]?", "depends_on": [3]},
            ],
        },
    ),
    (
        "What mountain range lies between the birthplace of the inventor of ChronoLens and the capital of the country where Veridian University is located?",
        {
            "is_direct_comp": False,
            "nodes": [
                {"slot_id": 1, "template": "Who is the inventor of ChronoLens?", "depends_on": []},
                {"slot_id": 2, "template": "What is the birthplace of [SLOT_1]?", "depends_on": [1]},
                {"slot_id": 3, "template": "What country is Veridian University located in?", "depends_on": []},
                {"slot_id": 4, "template": "What mountain range lies between [SLOT_2] and the capital of [SLOT_3]?", "depends_on": [2, 3]},
            ],
        },
    ),
    (
        "Are both Clara Vance and Henrik Lindholm architects?",
        {
            "is_direct_comp": True,
            "nodes": [
                {"slot_id": 1, "template": "Are both Clara Vance and Henrik Lindholm architects?", "depends_on": []},
            ],
        },
    ),
]

DECOMPOSE_SYSTEM_PROMPT = (
    "You are an expert multi-hop question decomposer for a retrieval system. "
    "Given a complex question, decompose it into a minimal Directed Acyclic Graph (DAG) of atomic, "
    "single-hop retrieval sub-questions ordered from innermost facts to the final question.\n"
    "Rules:\n"
    "1. Output ONLY valid JSON with keys \"is_direct_comp\" (boolean) and \"nodes\" (list of 1 to 5 objects).\n"
    "2. Each node must have: \"slot_id\" (int starting at 1), \"template\" (concise standalone question string), "
    "and \"depends_on\" (list of earlier slot_ids whose answer replaces [SLOT_k] in template).\n"
    "3. Independent branches must both have \"depends_on\": [] so they can run in parallel.\n"
    "4. Every [SLOT_k] placeholder in \"template\" MUST appear in \"depends_on\" with k < slot_id.\n"
    "5. The final node MUST ask for the overall answer to the original question.\n"
    "6. If the question is a simple 1-hop or direct surface comparison of two named entities, set \"is_direct_comp\": true and return 1 node."
)


# ---------------------------------------------------------------------------
# DAG Plan Data Structures
# ---------------------------------------------------------------------------


@dataclass
class DAGSubGoal:
    """Single atomic subquery node in a multi-hop decomposition DAG."""

    slot_id: int
    template: str
    depends_on: List[int]
    layer: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_id": int(self.slot_id),
            "template": self.template,
            "depends_on": [int(d) for d in self.depends_on],
            "layer": int(self.layer),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DAGSubGoal":
        return cls(
            slot_id=int(data["slot_id"]),
            template=str(data["template"]),
            depends_on=[int(d) for d in data.get("depends_on", [])],
            layer=int(data.get("layer", 1)),
        )


@dataclass
class DAGPlan:
    """Topological execution plan of atomic subqueries and their dependency layers."""

    is_decomposed: bool
    nodes: List[DAGSubGoal]
    num_layers: int
    is_direct_comp: bool = False
    is_deep_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_decomposed": bool(self.is_decomposed),
            "nodes": [node.to_dict() for node in self.nodes],
            "num_layers": int(self.num_layers),
            "is_direct_comp": bool(self.is_direct_comp),
            "is_deep_fallback": bool(self.is_deep_fallback),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DAGPlan":
        return cls(
            is_decomposed=bool(data["is_decomposed"]),
            nodes=[DAGSubGoal.from_dict(n) for n in data.get("nodes", [])],
            num_layers=int(data["num_layers"]),
            is_direct_comp=bool(data.get("is_direct_comp", False)),
            is_deep_fallback=bool(data.get("is_deep_fallback", False)),
        )

    @property
    def is_deep(self) -> bool:
        """Return True if the question requires 3 or more reasoning hops."""
        return len(self.nodes) >= 3 or self.is_deep_fallback

    @property
    def non_final_root_nodes(self) -> List[DAGSubGoal]:
        """Return all Layer-1 root subqueries that feed into downstream dependent nodes."""
        if len(self.nodes) <= 1:
            return []
        final_slot_id = self.nodes[-1].slot_id
        return [node for node in self.nodes if node.layer == 1 and node.slot_id != final_slot_id]

    def target_cycles(self, max_cycles: int, strict_one_node_per_cycle: bool = True) -> int:
        """Determine the number of retrieval cycles directly from DAG size and structure."""
        if self.is_direct_comp and not self.is_decomposed:
            return 1
        if strict_one_node_per_cycle and self.is_decomposed:
            return min(max_cycles, len(self.nodes))
        base_min = 4 if (len(self.nodes) >= 4 or self.is_deep_fallback) else (3 if len(self.nodes) == 3 else 2)
        return min(max_cycles, max(self.num_layers, base_min))

    # Backward-compatible alias
    def recommended_cycles(self, max_cycles: int, enable_4hop: bool = True) -> int:
        return self.target_cycles(max_cycles=max_cycles, strict_one_node_per_cycle=False)


# Backward-compatible alias
DAGPlanV32 = DAGPlan


# ---------------------------------------------------------------------------
# JSON Parsing & Template Instantiation
# ---------------------------------------------------------------------------


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract the first balanced JSON object from an LLM completion string."""
    cleaned = raw_text.strip()
    if "```" in cleaned:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE).strip()

    start_idx = cleaned.find("{")
    if start_idx < 0:
        return None

    depth = 0
    end_idx = -1
    for i in range(start_idx, len(cleaned)):
        if cleaned[i] == "{":
            depth += 1
        elif cleaned[i] == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break

    candidate = cleaned[start_idx : end_idx + 1] if end_idx > start_idx else cleaned[start_idx:]
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _fallback_single_node_plan(question: str, is_direct_comp: bool = False) -> DAGPlan:
    """Return an un-decomposed single-node plan when a question is atomic or LLM JSON fails."""
    clean_q = question.strip()
    return DAGPlan(
        is_decomposed=False,
        nodes=[DAGSubGoal(slot_id=1, template=clean_q, depends_on=[], layer=1)],
        num_layers=1,
        is_direct_comp=is_direct_comp,
        is_deep_fallback=(not is_direct_comp and len(clean_q.split()) >= 18),
    )


def parse_llm_dag_response(question: str, raw_response: str, max_nodes: int = 5) -> DAGPlan:
    """Parse and topologically validate a few-shot LLM JSON response into a `DAGPlan`."""
    obj = _extract_json_object(raw_response)
    if obj is None:
        return _fallback_single_node_plan(question)

    is_direct_comp = bool(obj.get("is_direct_comp", False))
    raw_nodes = obj.get("nodes", [])
    if not isinstance(raw_nodes, list) or not raw_nodes:
        return _fallback_single_node_plan(question, is_direct_comp=is_direct_comp)

    # Remap slot IDs to contiguous 1..K in topological order
    id_remap: Dict[int, int] = {}
    cleaned_specs: List[Tuple[int, str, List[int]]] = []
    for pos, item in enumerate(raw_nodes[:max_nodes], start=1):
        if not isinstance(item, dict):
            continue
        orig_id = int(item.get("slot_id", pos))
        tmpl = str(item.get("template", "")).strip()
        if not tmpl:
            continue
        id_remap[orig_id] = len(cleaned_specs) + 1
        raw_deps = item.get("depends_on", [])
        deps_int = [int(d) for d in raw_deps if isinstance(d, (int, float, str)) and str(d).isdigit()] if isinstance(raw_deps, list) else []
        cleaned_specs.append((orig_id, tmpl, deps_int))

    if not cleaned_specs:
        return _fallback_single_node_plan(question, is_direct_comp=is_direct_comp)

    nodes: List[DAGSubGoal] = []
    slot_to_layer: Dict[int, int] = {}
    for orig_id, tmpl, raw_deps in cleaned_specs:
        new_sid = id_remap[orig_id]
        remapped_tmpl = _SLOT_FIND_RE.sub(lambda m: f"[SLOT_{id_remap.get(int(m.group(1)), int(m.group(1)))}]", tmpl)

        # Reject invalid self/forward placeholder references
        if any(int(m.group(1)) >= new_sid for m in _SLOT_FIND_RE.finditer(remapped_tmpl)):
            return _fallback_single_node_plan(question)

        placeholder_deps = {int(m.group(1)) for m in _SLOT_FIND_RE.finditer(remapped_tmpl) if int(m.group(1)) < new_sid}
        declared_deps = {id_remap[d] for d in raw_deps if d in id_remap and id_remap[d] < new_sid}
        deps = sorted(placeholder_deps | declared_deps)
        layer = 1 if not deps else (1 + max(slot_to_layer[d] for d in deps))
        slot_to_layer[new_sid] = layer
        nodes.append(DAGSubGoal(slot_id=new_sid, template=remapped_tmpl, depends_on=deps, layer=layer))

    if len(nodes) <= 1 or not any(n.layer == 1 and n.slot_id != nodes[-1].slot_id for n in nodes):
        return _fallback_single_node_plan(question, is_direct_comp=is_direct_comp)

    return DAGPlan(
        is_decomposed=True,
        nodes=nodes,
        num_layers=max(n.layer for n in nodes),
        is_direct_comp=False,
    )


def build_fallback_plan(question: str, regime: Optional[str] = None, max_nodes: int = 5) -> DAGPlan:
    """Single-node fallback when no precomputed LLM DAG plan or `LLMQuestionDecomposer` is provided."""
    return _fallback_single_node_plan(question)


# Backward-compatible alias
build_dag_plan_v32 = build_fallback_plan


def instantiate_dag_template(
    template: str,
    bindings: Dict[int, Tuple[str, Optional[str]]],
    use_secondary: bool = False,
) -> Optional[str]:
    """Substitute bound `[SLOT_k]` placeholders; return None if any required slot is still unbound."""
    resolved = template
    for match in _SLOT_FIND_RE.finditer(template):
        slot_num = int(match.group(1))
        if slot_num not in bindings:
            return None
        primary_ans, secondary_ans = bindings[slot_num]
        chosen = secondary_ans if (use_secondary and secondary_ans) else primary_ans
        resolved = resolved.replace(f"[SLOT_{slot_num}]", chosen)
    return re.sub(r"\s+", " ", resolved).strip()


# ---------------------------------------------------------------------------
# Few-Shot LLM Question Decomposer
# ---------------------------------------------------------------------------


class LLMQuestionDecomposer:
    """
    Few-shot LLM question decomposer (`Qwen/Qwen2.5-14B-Instruct` or `7B-Instruct`, 4-bit NF4 by default)
    that converts multi-hop questions into validated `DAGPlan` graphs without regex rules.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-14B-Instruct",
        load_in_4bit: bool = True,
        max_nodes: int = 5,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_name = model_name
        self.max_nodes = max_nodes
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        max_memory = {i: "12GiB" for i in range(num_gpus)} if num_gpus >= 2 else None

        if load_in_4bit and torch.cuda.is_available():
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_cfg,
                device_map="balanced" if num_gpus >= 2 else "auto",
                max_memory=max_memory,
                low_cpu_mem_usage=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="balanced" if num_gpus >= 2 else ("auto" if num_gpus == 1 else None),
                max_memory=max_memory,
                low_cpu_mem_usage=True,
            )
        self.model.eval()

    def build_messages(self, question: str) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": DECOMPOSE_SYSTEM_PROMPT}]
        for ex_q, ex_json in FEW_SHOT_DAG_EXAMPLES:
            messages.append({"role": "user", "content": f"Question: {ex_q}"})
            messages.append({"role": "assistant", "content": json.dumps(ex_json, ensure_ascii=False)})
        messages.append({"role": "user", "content": f"Question: {question.strip()}"})
        return messages

    def _generate_chunk(self, prompts: List[str], max_new_tokens: int) -> Tuple[List[str], List[int], List[int]]:
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536)
        in_counts = [int(x) for x in enc["attention_mask"].sum(dim=1).tolist()]
        first_device = next(self.model.parameters()).device
        inputs = {k: v.to(first_device) for k, v in enc.items()}
        in_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = out_ids[:, in_len:]
        pad_id, eos_id = self.tokenizer.pad_token_id, self.tokenizer.eos_token_id
        out_counts: List[int] = []
        for row in gen_ids.cpu().tolist():
            count = 0
            for tok in row:
                if pad_id is not None and tok == pad_id and tok != eos_id:
                    continue
                count += 1
                if eos_id is not None and tok == eos_id:
                    break
            out_counts.append(count)

        decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return decoded, in_counts, out_counts

    def decompose_batch(
        self,
        questions: List[str],
        batch_size: int = 8,
        max_new_tokens: int = 220,
        log_every: int = 100,
    ) -> Tuple[List[DAGPlan], Dict[str, Any]]:
        """Decompose a list of questions with deduplication, OOM retry, and token usage tracking."""
        unique_qs: List[str] = []
        q_to_uidx: Dict[str, int] = {}
        for q in questions:
            q_clean = q.strip()
            if q_clean not in q_to_uidx:
                q_to_uidx[q_clean] = len(unique_qs)
                unique_qs.append(q_clean)

        prompts = [
            self.tokenizer.apply_chat_template(self.build_messages(q), tokenize=False, add_generation_prompt=True)
            for q in unique_qs
        ]

        raw_outputs: List[str] = []
        in_toks: List[int] = []
        out_toks: List[int] = []
        cur_bs = max(1, batch_size)
        pos = 0

        while pos < len(prompts):
            end = min(len(prompts), pos + cur_bs)
            try:
                chunk_out, chunk_in, chunk_out_cnt = self._generate_chunk(prompts[pos:end], max_new_tokens=max_new_tokens)
                raw_outputs.extend(chunk_out)
                in_toks.extend(chunk_in)
                out_toks.extend(chunk_out_cnt)
                pos = end
                if log_every > 0 and (pos % log_every < cur_bs or pos == len(prompts)):
                    print(f"  [Stage 2 LLM Decompose] {pos}/{len(prompts)} unique questions done (bs={cur_bs})", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    raw_outputs.append("{}")
                    in_toks.append(0)
                    out_toks.append(0)
                    pos += 1
                else:
                    cur_bs = max(1, cur_bs // 2)
                    print(f"  [Stage 2 OOM Retry] Reducing batch_size -> {cur_bs}", flush=True)

        unique_plans: List[DAGPlan] = []
        parse_ok = 0
        for q_str, raw_out in zip(unique_qs, raw_outputs):
            if _extract_json_object(raw_out) is not None:
                parse_ok += 1
            unique_plans.append(parse_llm_dag_response(q_str, raw_out, max_nodes=self.max_nodes))

        plans = [unique_plans[q_to_uidx[q.strip()]] for q in questions]
        n_unique = max(1, len(unique_qs))
        total_in, total_out = int(sum(in_toks)), int(sum(out_toks))
        total_toks = total_in + total_out
        stats: Dict[str, Any] = {
            "total_questions": len(questions),
            "unique_questions": len(unique_qs),
            "valid_json_count": parse_ok,
            "valid_json_pct": round(parse_ok / n_unique * 100.0, 2),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_toks,
            "avg_input_tokens_per_query": round(total_in / n_unique, 2),
            "avg_output_tokens_per_query": round(total_out / n_unique, 2),
            "avg_total_tokens_per_query": round(total_toks / n_unique, 2),
        }
        return plans, stats


# ---------------------------------------------------------------------------
# Compact T5-Native DAG Serialization & Fine-Tuned FLAN-T5 Decomposer
# ---------------------------------------------------------------------------


def format_musique_decomp_as_t5_target(decomp: List[Dict[str, Any]]) -> str:
    """Convert MuSiQue gold `question_decomposition` into a compact T5-vocab-safe DAG string.

    Uses `1: <q1> ;; 2: <q2 with #1>` so every character is native to T5's SentencePiece vocab
    (avoiding `{`/`}` `<unk>` corruption) and target length is ~3x shorter than JSON.
    """
    if not decomp:
        return ""
    id_remap: Dict[int, int] = {}
    parts: List[str] = []
    for pos, step in enumerate(decomp, start=1):
        raw_id = int(step.get("id", pos))
        id_remap[raw_id] = pos
        q_txt = re.sub(r"\s+", " ", str(step.get("question", "")).strip())
        if not q_txt:
            continue
        remapped = _HASH_SLOT_RE.sub(
            lambda m: f"#{id_remap.get(int(m.group(1)), int(m.group(1)))}", q_txt
        )
        parts.append(f"{pos}: {remapped}")
    return " ;; ".join(parts)


def parse_t5_dag_response(question: str, raw_text: str, max_nodes: int = 5) -> DAGPlan:
    """Parse compact T5 output (`1: Q1 ;; 2: Q2 #1`) into a validated topological `DAGPlan`."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return _fallback_single_node_plan(question)

    raw_steps = [seg.strip() for seg in re.split(r"\s*;;\s*", cleaned) if seg.strip()]
    if not raw_steps:
        return _fallback_single_node_plan(question)

    id_remap: Dict[int, int] = {}
    parsed_specs: List[Tuple[int, str]] = []
    for pos, seg in enumerate(raw_steps[:max_nodes], start=1):
        m = _STEP_PREFIX_RE.match(seg)
        if m:
            orig_id = int(m.group(1))
            tmpl = m.group(2).strip()
        else:
            orig_id = pos
            tmpl = seg
        if not tmpl:
            continue
        id_remap[orig_id] = len(parsed_specs) + 1
        parsed_specs.append((orig_id, tmpl))

    if not parsed_specs:
        return _fallback_single_node_plan(question)

    nodes: List[DAGSubGoal] = []
    slot_to_layer: Dict[int, int] = {}
    for orig_id, tmpl in parsed_specs:
        new_sid = id_remap[orig_id]
        # Convert both `#k` and `[SLOT_k]` references to contiguous `[SLOT_new]`
        converted = _HASH_SLOT_RE.sub(
            lambda m: f"[SLOT_{id_remap.get(int(m.group(1)), int(m.group(1)))}]", tmpl
        )
        converted = _SLOT_FIND_RE.sub(
            lambda m: f"[SLOT_{id_remap.get(int(m.group(1)), int(m.group(1)))}]", converted
        )
        # Reject invalid self/forward placeholder references
        if any(int(m.group(1)) >= new_sid for m in _SLOT_FIND_RE.finditer(converted)):
            return _fallback_single_node_plan(question)
        deps = sorted({int(m.group(1)) for m in _SLOT_FIND_RE.finditer(converted) if int(m.group(1)) < new_sid})
        layer = 1 if not deps else (1 + max(slot_to_layer[d] for d in deps))
        slot_to_layer[new_sid] = layer
        nodes.append(DAGSubGoal(slot_id=new_sid, template=converted, depends_on=deps, layer=layer))

    if len(nodes) <= 1 or not any(n.layer == 1 and n.slot_id != nodes[-1].slot_id for n in nodes):
        return _fallback_single_node_plan(question, is_direct_comp=(len(nodes) == 1))

    return DAGPlan(
        is_decomposed=True,
        nodes=nodes,
        num_layers=max(n.layer for n in nodes),
        is_direct_comp=False,
    )


class FlanT5QuestionDecomposer:
    """Lightweight fine-tuned FLAN-T5-Large (~780M) Stage 2 DAG question decomposer."""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        max_nodes: int = 5,
        max_input_length: int = 192,
    ):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_path = str(model_path)
        self.max_nodes = max_nodes
        self.max_input_length = max_input_length
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        load_kwargs: Dict[str, Any] = {}
        if dtype is not None:
            load_kwargs["torch_dtype"] = dtype
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path, **load_kwargs).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def _generate_chunk(self, prompts: List[str], max_new_tokens: int = 192) -> Tuple[List[str], List[int], List[int]]:
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_input_length,
        ).to(self.device)
        in_counts = [int(x) for x in enc["attention_mask"].sum(dim=1).tolist()]
        gen = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        out_counts = [int((row != pad_id).sum().item()) for row in gen]
        texts = [t.strip() for t in self.tokenizer.batch_decode(gen, skip_special_tokens=True)]
        return texts, in_counts, out_counts

    @torch.inference_mode()
    def decompose_batch(
        self,
        questions: List[str],
        batch_size: int = 32,
        max_new_tokens: int = 192,
        log_every: int = 200,
    ) -> Tuple[List[DAGPlan], Dict[str, Any]]:
        """Decompose questions into validated `DAGPlan` objects and collect token & parse stats."""
        unique_qs: List[str] = []
        q_to_uidx: Dict[str, int] = {}
        for q in questions:
            q_clean = q.strip()
            if q_clean not in q_to_uidx:
                q_to_uidx[q_clean] = len(unique_qs)
                unique_qs.append(q_clean)

        prompts = [f"{T5_DECOMPOSE_PREFIX}{q}" for q in unique_qs]
        raw_outputs: List[str] = []
        in_toks: List[int] = []
        out_toks: List[int] = []
        cur_bs = max(1, batch_size)
        pos = 0
        while pos < len(prompts):
            end = min(len(prompts), pos + cur_bs)
            try:
                chunk_out, chunk_in, chunk_out_cnt = self._generate_chunk(prompts[pos:end], max_new_tokens=max_new_tokens)
                raw_outputs.extend(chunk_out)
                in_toks.extend(chunk_in)
                out_toks.extend(chunk_out_cnt)
                pos = end
                if log_every > 0 and (pos % log_every < cur_bs or pos == len(prompts)):
                    print(f"  [Stage 2 FLAN-T5 Decompose] {pos}/{len(prompts)} unique questions done (bs={cur_bs})", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    raw_outputs.append("")
                    in_toks.append(0)
                    out_toks.append(0)
                    pos += 1
                else:
                    cur_bs = max(1, cur_bs // 2)

        unique_plans: List[DAGPlan] = []
        decomposed_ok = 0
        for q_str, raw_out in zip(unique_qs, raw_outputs):
            plan = parse_t5_dag_response(q_str, raw_out, max_nodes=self.max_nodes)
            if plan.is_decomposed:
                decomposed_ok += 1
            unique_plans.append(plan)

        plans = [unique_plans[q_to_uidx[q.strip()]] for q in questions]
        n_unique = max(1, len(unique_qs))
        total_in, total_out = int(sum(in_toks)), int(sum(out_toks))
        stats: Dict[str, Any] = {
            "model": self.model_path,
            "total_questions": len(questions),
            "unique_questions": len(unique_qs),
            "decomposed_count": decomposed_ok,
            "decomposed_pct": round(decomposed_ok / n_unique * 100.0, 2),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "avg_input_tokens_per_query": round(total_in / n_unique, 2),
            "avg_output_tokens_per_query": round(total_out / n_unique, 2),
        }
        return plans, stats


# ---------------------------------------------------------------------------
# Serialization Helpers
# ---------------------------------------------------------------------------


def save_decomposed_plans(
    examples: List[Any],
    plans: List[DAGPlan],
    output_path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Serialize Stage 2 DAG plans to a reusable JSON file keyed by query ID."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "qid": ex.qid,
            "dataset": getattr(ex, "dataset", ""),
            "question": ex.question,
            "question_type": getattr(ex, "question_type", ""),
            "num_hops": int(getattr(ex, "num_hops", 0)),
            "is_answerable": bool(getattr(ex, "is_answerable", True)),
            "recommended_cycles": int(plan.target_cycles(5, strict_one_node_per_cycle=True)),
            "layer1_root_subqueries": [node.template for node in plan.non_final_root_nodes],
            "plan": plan.to_dict(),
        }
        for ex, plan in zip(examples, plans)
    ]
    payload = {
        "format_version": "flatdag_stage2_llm_v1",
        "num_queries": len(records),
        "metadata": metadata or {},
        "items": records,
    }
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_file


def load_decomposed_plans(input_path: str | Path) -> Dict[str, DAGPlan]:
    """Load precomputed Stage 2 DAG plans from JSON and return a `{qid: DAGPlan}` mapping."""
    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    return {item["qid"]: DAGPlan.from_dict(item["plan"]) for item in payload.get("items", [])}
