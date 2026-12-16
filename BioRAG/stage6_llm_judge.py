"""Stage 6: LLM Reader & LLM-as-a-Judge (batched answer generation, EM/F1, and semantic accuracy)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .types import QAExample, RetrievalTraceV32, ScoredPassage, normalize_answer

READER_SYSTEM_PROMPT = (
    "You are a precise multi-hop question answering assistant. "
    "Use ONLY the provided context passages to answer the question."
)

READER_USER_TEMPLATE = (
    "Read the passages carefully. Think step-by-step in 1 to 3 short sentences to connect facts across passages, "
    "then on the last line write:\n"
    "Final Answer: <short entity, phrase, or yes/no>\n"
    "Only write \"Final Answer: UNANSWERABLE\" if the passages genuinely do not contain the required facts.\n\n"
    "Passages:\n{context}\n\n"
    "Question: {question}"
)

JUDGE_SYSTEM_PROMPT = "You are an impartial QA evaluation judge. Output ONLY '1' or '0'."

JUDGE_USER_TEMPLATE = (
    "Question: {question}\n"
    "Gold Answer(s): {gold}\n"
    "Predicted Answer: {pred}\n\n"
    "Does the Predicted Answer convey the exact same core answer as any Gold Answer "
    "(ignoring minor phrasing, punctuation, or article differences)?\n"
    "Reply with ONLY 1 (equivalent) or 0 (incorrect)."
)


def compute_exact_match(prediction: str, gold_answers: List[str]) -> float:
    """Compute normalized exact match against a list of acceptable gold answers."""
    norm_pred = normalize_answer(prediction)
    return max((1.0 if norm_pred == normalize_answer(g) else 0.0 for g in gold_answers), default=0.0)


def compute_contain_acc(prediction: str, gold_answers: List[str]) -> float:
    """Compute normalized substring containment accuracy (used by LinearRAG & HyperSU)."""
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0
    return max((1.0 if normalize_answer(g) and normalize_answer(g) in norm_pred else 0.0 for g in gold_answers), default=0.0)


def compute_token_f1(prediction: str, gold_answers: List[str]) -> float:
    """Compute maximum normalized token-level F1 against a list of gold answers."""
    def _single_f1(pred: str, gold: str) -> float:
        pred_tokens = normalize_answer(pred).split()
        gold_tokens = normalize_answer(gold).split()
        if not pred_tokens and not gold_tokens:
            return 1.0
        if not pred_tokens or not gold_tokens:
            return 0.0
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        prec = num_same / len(pred_tokens)
        rec = num_same / len(gold_tokens)
        return (2.0 * prec * rec) / (prec + rec)

    return max((_single_f1(prediction, g) for g in gold_answers), default=0.0)


def extract_final_answer(raw_completion: str) -> str:
    """Extract the concise answer after 'Final Answer:' (or the last non-empty line)."""
    text = raw_completion.strip()
    match = re.search(r"final\s+answer\s*:\s*(.+)", text, flags=re.IGNORECASE)
    if match:
        ans = match.group(1).strip().splitlines()[0].strip()
        return ans.strip("\"' .")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1].strip("\"' .") if lines else "UNANSWERABLE"


class LLMReaderJudge:
    """
    Batched HuggingFace CausalLM Reader & Semantic Equivalence Judge
    (`Qwen/Qwen2.5-14B-Instruct` 4-bit NF4 balanced across GPUs by default).
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-14B-Instruct",
        load_in_4bit: bool = True,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        max_memory = {i: "12GiB" for i in range(num_gpus)} if num_gpus >= 2 else None

        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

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

    def _generate_batched(
        self,
        prompts: List[str],
        batch_size: int = 8,
        max_length: int = 1536,
        max_new_tokens: int = 64,
        label: str = "Stage 6",
        log_every: int = 200,
    ) -> List[str]:
        outputs: List[str] = []
        cur_bs = max(1, batch_size)
        first_device = next(self.model.parameters()).device
        pos = 0
        while pos < len(prompts):
            end = min(len(prompts), pos + cur_bs)
            try:
                enc = self.tokenizer(
                    prompts[pos:end],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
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
                decoded = self.tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
                outputs.extend(decoded)
                pos = end
                if log_every > 0 and (pos % log_every < cur_bs or pos == len(prompts)):
                    print(f"  [{label}] {pos}/{len(prompts)} done (bs={cur_bs})", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    outputs.append("Final Answer: UNANSWERABLE")
                    pos += 1
                else:
                    cur_bs = max(1, cur_bs // 2)
                    print(f"  [{label} OOM Retry] Reducing batch_size -> {cur_bs}", flush=True)
        return outputs

    def generate_answers_batch(
        self,
        questions: List[str],
        passage_lists: List[List[Any]],
        top_k: int = 5,
        batch_size: int = 8,
        max_new_tokens: int = 160,
    ) -> List[str]:
        """Generate concise answers (after brief CoT) for a batch of `(question, top_k_passages)` pairs."""
        prompts: List[str] = []
        for q_str, sp_list in zip(questions, passage_lists):
            ctx_parts: List[str] = []
            for idx, sp in enumerate(sp_list[:top_k], start=1):
                if isinstance(sp, dict):
                    title = str(sp.get("title", ""))
                    text = str(sp.get("text", ""))[:900]
                else:
                    title = sp.passage.title
                    text = sp.passage.text[:900]
                ctx_parts.append(f"[{idx}] {title}: {text}")
            ctx_str = "\n\n".join(ctx_parts)
            messages = [
                {"role": "system", "content": READER_SYSTEM_PROMPT},
                {"role": "user", "content": READER_USER_TEMPLATE.format(context=ctx_str, question=q_str)},
            ]
            prompts.append(self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        raw_outs = self._generate_batched(
            prompts, batch_size=batch_size, max_length=2048, max_new_tokens=max_new_tokens, label="Stage 6 Reader"
        )
        return [extract_final_answer(raw) for raw in raw_outs]

    def judge_answers_batch(
        self,
        questions: List[str],
        gold_answer_lists: List[List[str]],
        predictions: List[str],
        is_answerable_list: List[bool],
        batch_size: int = 16,
    ) -> List[float]:
        """Judge semantic equivalence (`1.0` or `0.0`) for answerable queries and abstention for unanswerable."""
        scores = [0.0] * len(questions)
        judge_indices: List[int] = []
        judge_prompts: List[str] = []

        for i, (q_str, golds, pred, is_ans) in enumerate(zip(questions, gold_answer_lists, predictions, is_answerable_list)):
            if not is_ans:
                scores[i] = 1.0 if "unanswerable" in pred.lower() else 0.0
                continue
            if "unanswerable" in pred.lower():
                scores[i] = 0.0
                continue
            if compute_exact_match(pred, golds) == 1.0:
                scores[i] = 1.0
                continue
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_USER_TEMPLATE.format(
                        question=q_str, gold=" | ".join(golds), pred=pred
                    ),
                },
            ]
            judge_indices.append(i)
            judge_prompts.append(self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        if judge_prompts:
            raw_verdicts = self._generate_batched(
                judge_prompts, batch_size=batch_size, max_length=512, max_new_tokens=4, label="Stage 6 Judge"
            )
            for idx, verdict in zip(judge_indices, raw_verdicts):
                scores[idx] = 1.0 if verdict.strip().startswith("1") else 0.0
        return scores


def aggregate_qa_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate End-to-End QA & LLM-Judge accuracy metrics over a list of scored query records."""
    ans_recs = [r for r in records if r["is_answerable"]]
    unans_recs = [r for r in records if not r["is_answerable"]]

    def _pct(rows: List[Dict[str, Any]], key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])) * 100.0, 2) if rows else 0.0

    tp = sum(r["qa_abstain_tp"] for r in records)
    fp = sum(r["qa_abstain_fp"] for r in records)
    fn = sum(r["qa_abstain_fn"] for r in records)
    qa_abstain_f1 = round((2.0 * tp / max(1, 2 * tp + fp + fn)) * 100.0, 2) if (tp + fp + fn) > 0 else 0.0

    return {
        "Answer EM (%)": _pct(ans_recs, "answer_em"),
        "Token F1 (%)": _pct(ans_recs, "token_f1"),
        "Contain-Acc (%)": _pct(ans_recs, "contain_acc"),
        "LLM-Acc Answerable (%)": _pct(ans_recs, "llm_acc"),
        "LLM-Acc All (%)": _pct(records, "llm_acc"),
        "Unanswerable Abstain Acc (%)": _pct(unans_recs, "llm_acc"),
        "QA Abstention F1 (%)": qa_abstain_f1,
    }


def save_retrieval_cache(
    path: Union[str, Path],
    system_name: str,
    examples: List[QAExample],
    traces: List[RetrievalTraceV32],
    retrieval_metrics: Dict[str, Any],
    top_k_save: int = 20,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save per-query top-K retrieved passages to JSON so Stage 6 LLM readers can reuse retrieval without recomputing."""
    items: List[Dict[str, Any]] = []
    for ex, tr in zip(examples, traces):
        subtopo = ex.qid.replace("musique_", "").split("__")[0] if ex.is_answerable else "unanswerable"
        items.append({
            "qid": ex.qid,
            "question": ex.question,
            "answers": ex.answers,
            "is_answerable": ex.is_answerable,
            "question_type": ex.question_type,
            "subtopology": subtopo,
            "top_passages": [
                {
                    "doc_id": sp.passage.doc_id,
                    "title": sp.passage.title,
                    "text": sp.passage.text,
                }
                for sp in tr.final_passages[:top_k_save]
            ],
        })
    payload: Dict[str, Any] = {
        "system": system_name,
        "dataset": "MuSiQue-Full",
        "num_queries": len(items),
        "top_k_saved": top_k_save,
        "retrieval_metrics": retrieval_metrics,
        "items": items,
    }
    if extra_meta:
        payload.update(extra_meta)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


def evaluate_cached_retrieval_with_llm_judge(
    cache_path: Union[str, Path],
    judge: LLMReaderJudge,
    top_k: int = 5,
    reader_batch_size: int = 8,
    judge_batch_size: int = 16,
    max_new_tokens: int = 160,
) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Load a saved retrieval cache JSON and run Stage 6 Reader + Judge over top_k passages."""
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    items = cache["items"]
    questions = [it["question"] for it in items]
    passage_lists = [it["top_passages"][:top_k] for it in items]
    gold_lists = [it["answers"] for it in items]
    is_ans_list = [bool(it["is_answerable"]) for it in items]

    preds = judge.generate_answers_batch(
        questions,
        passage_lists,
        top_k=top_k,
        batch_size=reader_batch_size,
        max_new_tokens=max_new_tokens,
    )
    llm_accs = judge.judge_answers_batch(
        questions,
        gold_lists,
        preds,
        is_ans_list,
        batch_size=judge_batch_size,
    )

    records: List[Dict[str, Any]] = []
    for it, pred, llm_acc in zip(items, preds, llm_accs):
        pred_unans = "unanswerable" in pred.lower()
        if it["is_answerable"]:
            em = compute_exact_match(pred, it["answers"])
            f1 = compute_token_f1(pred, it["answers"])
            c_acc = compute_contain_acc(pred, it["answers"])
            tp, fp, fn = 0, (1 if pred_unans else 0), 0
        else:
            em = 1.0 if pred_unans else 0.0
            f1 = em
            c_acc = em
            tp, fp, fn = (1 if pred_unans else 0), 0, (0 if pred_unans else 1)

        records.append({
            "qid": it["qid"],
            "question_type": it["question_type"],
            "subtopology": it["subtopology"],
            "is_answerable": bool(it["is_answerable"]),
            "predicted_answer": pred,
            "gold_answers": it["answers"],
            "answer_em": em,
            "token_f1": f1,
            "contain_acc": c_acc,
            "llm_acc": llm_acc,
            "qa_abstain_tp": tp,
            "qa_abstain_fp": fp,
            "qa_abstain_fn": fn,
        })

    overall = aggregate_qa_metrics(records)
    hop_bd: Dict[str, Dict[str, Any]] = {}
    for qt in ["2hop", "3hop", "4hop", "unanswerable"]:
        sub = [r for r in records if r["question_type"] == qt]
        if sub:
            hop_bd[qt] = {"count": len(sub), **aggregate_qa_metrics(sub)}

    sub_bd: Dict[str, Dict[str, Any]] = {}
    for st in ["2hop", "3hop1", "3hop2", "4hop1", "4hop2", "4hop3"]:
        sub = [r for r in records if r["subtopology"] == st]
        if sub:
            sub_bd[st] = {"count": len(sub), **aggregate_qa_metrics(sub)}

    return cache, overall, hop_bd, sub_bd, records


def evaluate_qa_with_llm_judge(
    examples: List[QAExample],
    traces: List[RetrievalTraceV32],
    judge: LLMReaderJudge,
    top_k: int = 5,
    reader_batch_size: int = 8,
    judge_batch_size: int = 16,
    max_new_tokens: int = 160,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Run Stage 6 Reader + Judge over retrieved traces and return overall + hop/subtopology breakdowns."""
    questions = [ex.question for ex in examples]
    passage_lists = [tr.final_passages[:top_k] for tr in traces]
    preds = judge.generate_answers_batch(
        questions, passage_lists, top_k=top_k, batch_size=reader_batch_size, max_new_tokens=max_new_tokens
    )
    llm_accs = judge.judge_answers_batch(
        questions,
        [ex.answers for ex in examples],
        preds,
        [ex.is_answerable for ex in examples],
        batch_size=judge_batch_size,
    )

    records: List[Dict[str, Any]] = []
    for ex, pred, llm_acc in zip(examples, preds, llm_accs):
        pred_unans = "unanswerable" in pred.lower()
        if ex.is_answerable:
            em = compute_exact_match(pred, ex.answers)
            f1 = compute_token_f1(pred, ex.answers)
            c_acc = compute_contain_acc(pred, ex.answers)
            tp, fp, fn = 0, (1 if pred_unans else 0), 0
        else:
            em = 1.0 if pred_unans else 0.0
            f1 = em
            c_acc = em
            tp, fp, fn = (1 if pred_unans else 0), 0, (0 if pred_unans else 1)

        subtopo = ex.qid.replace("musique_", "").split("__")[0] if ex.is_answerable else "unanswerable"
        records.append({
            "qid": ex.qid,
            "question_type": ex.question_type,
            "subtopology": subtopo,
            "is_answerable": ex.is_answerable,
            "predicted_answer": pred,
            "gold_answers": ex.answers,
            "answer_em": em,
            "token_f1": f1,
            "contain_acc": c_acc,
            "llm_acc": llm_acc,
            "qa_abstain_tp": tp,
            "qa_abstain_fp": fp,
            "qa_abstain_fn": fn,
        })

    overall = aggregate_qa_metrics(records)
    hop_bd: Dict[str, Dict[str, Any]] = {}
    for qt in ["2hop", "3hop", "4hop", "unanswerable"]:
        sub = [r for r in records if r["question_type"] == qt]
        if sub:
            hop_bd[qt] = {"count": len(sub), **aggregate_qa_metrics(sub)}

    sub_bd: Dict[str, Dict[str, Any]] = {}
    for st in ["2hop", "3hop1", "3hop2", "4hop1", "4hop2", "4hop3"]:
        sub = [r for r in records if r["subtopology"] == st]
        if sub:
            sub_bd[st] = {"count": len(sub), **aggregate_qa_metrics(sub)}

    return overall, hop_bd, sub_bd, records
