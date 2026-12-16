"""
Zero-LLM Self-Attention Coreference & Hash-Unification Indexer for LinearRAG.

Implements the K-sentence sliding-window Self-Attention coreference architecture:
  1. Track candidate entities across up to K preceding sentences (plus pre-pronoun
     entities in the current sentence to prevent cross-topic false binding).
  2. Feed the local sentence window [S_{t-K}, ..., S_t] into the existing Bi-Encoder's
     Transformer Self-Attention layers (`all-mpnet-base-v2`, 0 extra model weights,
     0 LLM tokens) with `output_attentions=True` and `output_hidden_states=True`.
  3. Score pronoun / definite-NP spans -> candidate entity spans using upper-layer
     coreference-head Self-Attention + final-layer hidden cosine similarity, with
     chained pronoun propagation (S_1 -> S_2 -> ... -> S_m) and entity-type compatibility.
  4. Unify resolved anaphors to the antecedent's exact surface entity string so
     `compute_mdhash_id(entity, prefix="entity-")` maps both to the exact same Hash ID
     and connects the antecedent entity vertex directly to sentence S_t.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import gc
import logging
import re
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MASC_PRONOUNS = {"he", "him", "his", "himself"}
FEM_PRONOUNS = {"she", "her", "hers", "herself"}
PERSON_PRONOUNS = MASC_PRONOUNS | FEM_PRONOUNS
NEUTER_PRONOUNS = {"it", "its", "itself"}
PLURAL_PRONOUNS = {"they", "them", "their", "theirs", "themselves"}
ALL_PRONOUNS = PERSON_PRONOUNS | NEUTER_PRONOUNS | PLURAL_PRONOUNS
POSSESSIVE_PRONOUNS = {"his", "hers", "its", "their", "theirs"}

DEFINITE_CLASS_MAP: Dict[str, Set[str]] = {
    "the film": {"WORK_OF_ART", "ORG", "PRODUCT"},
    "the movie": {"WORK_OF_ART", "ORG", "PRODUCT"},
    "the song": {"WORK_OF_ART", "PRODUCT"},
    "the album": {"WORK_OF_ART", "PRODUCT"},
    "the book": {"WORK_OF_ART", "PRODUCT"},
    "the novel": {"WORK_OF_ART", "PRODUCT"},
    "the series": {"WORK_OF_ART", "ORG"},
    "the show": {"WORK_OF_ART", "ORG"},
    "the band": {"ORG", "WORK_OF_ART", "PERSON"},
    "the company": {"ORG", "PRODUCT"},
    "the city": {"GPE", "LOC", "FAC"},
    "the town": {"GPE", "LOC", "FAC"},
    "the village": {"GPE", "LOC", "FAC"},
    "the county": {"GPE", "LOC"},
}

NON_ANTECEDENT_LABELS = {
    "ORDINAL", "CARDINAL", "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY"
}
NON_PERSON_ENTITY_LABELS = {
    "ORG", "GPE", "LOC", "FAC", "WORK_OF_ART", "PRODUCT", "EVENT", "LAW", "NORP", "LANGUAGE"
}

MASC_TITLES = ("king ", "emperor ", "prince ", "duke ", "count ", "lord ", "sir ", "mr. ", "mr ")
FEM_TITLES = ("queen ", "empress ", "princess ", "duchess ", "countess ", "lady ", "mrs. ", "mrs ", "ms. ", "ms ")

PLEONASTIC_IT_RE = re.compile(
    r"^(?:is|was|seems|seemed|appears|appeared|becomes|became|remains|remained|takes|took)\s+"
    r"(?:clear|known|believed|reported|announced|estimated|possible|likely|unlikely|true|important|said|thought)\b",
    re.IGNORECASE,
)


SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj", "csubjpass", "expl"}
DIRECT_OBJ_DEPS = {"dobj", "iobj", "attr", "oprd", "dative"}
SUBJECT_TIER_ROLES = {"main_subj", "appos_subj", "sub_subj"}
ROLE_BASE_WEIGHTS: Dict[str, float] = {
    "main_subj": 1.40,
    "appos_subj": 1.25,
    "sub_subj": 1.20,
    "agent": 1.10,
    "dobj_attr": 0.95,
    "other": 0.85,
    "pobj": 0.68,
    "pobj_deep": 0.52,
}


GEN_OR_ROMAN_TOKENS = {
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
    "xi", "xii", "xiii", "xiv", "xv", "jr", "sr", "1st", "2nd", "3rd"
}


@dataclass
class MentionSpan:
    text: str
    label: str
    sent_idx: int
    char_start: int  # relative to sentence text
    char_end: int    # relative to sentence text
    is_possessive: bool = False
    kind: str = "entity"  # "entity" | "pronoun" | "definite_np"
    syn_role: str = "other"
    is_subj_like: bool = False
    relcl_target_ent_idx: int = -1
    governing_verb_i: int = -1
    is_nonreflexive_obj: bool = False


def _find_governing_clause_verb_i(tok, sent) -> int:
    """
    Walk up through prepositions and subjectless controlled complements (`pcomp`, `xcomp`)
    to find the nearest verb in `sent` that has an explicit subject child, for Principle-B checking.
    """
    curr = tok
    if curr.dep_ in SUBJECT_DEPS and curr.head.pos_ in {"VERB", "AUX"}:
        return curr.head.i

    anc = curr.head
    steps = 0
    while sent.start <= anc.i < sent.end and steps < 5:
        if anc.pos_ in {"VERB", "AUX"}:
            has_explicit_subj = any(ch.dep_ in SUBJECT_DEPS for ch in anc.children)
            if has_explicit_subj or anc == sent.root or anc.dep_ not in {"pcomp", "xcomp"}:
                return anc.i
        elif anc.dep_ not in {"prep", "agent", "dative"}:
            break
        if anc.head == anc:
            break
        anc = anc.head
        steps += 1
    return -1


def _build_unambiguous_passage_alias_map(sent_entities: List[List[MentionSpan]]) -> Dict[str, str]:
    """
    Zero-LLM intra-passage surname / short-alias unification:
    Maps a short entity surface (e.g., "Curtiz", "Boritzer", "Messi") to its unique full
    canonical surface in the same passage (e.g., "Michael Curtiz", "Etan Boritzer", "Lionel Messi"),
    strictly guarded against Roman numerals / generational suffixes and multi-person family ambiguity.
    """
    unique_ents: Dict[str, Tuple[str, str, List[str]]] = {}
    for ents in sent_entities:
        for e in ents:
            raw = e.text.strip()
            low = raw.lower()
            toks = [t for t in re.findall(r"[a-z0-9]+", low) if t != "the"]
            if not toks:
                continue
            if low not in unique_ents:
                unique_ents[low] = (raw, e.label, toks)

    alias_to_canonical: Dict[str, str] = {}
    all_entries = list(unique_ents.values())

    for raw_short, lbl_short, toks_short in all_entries:
        if not (1 <= len(toks_short) <= 2) or len(raw_short) < 3:
            continue
        if any(t in GEN_OR_ROMAN_TOKENS for t in toks_short):
            continue

        candidates_by_low: Dict[str, str] = {}
        for raw_full, lbl_full, toks_full in all_entries:
            if len(toks_full) <= len(toks_short):
                continue
            if any(t in GEN_OR_ROMAN_TOKENS for t in toks_full):
                continue

            same_group = (
                lbl_short == lbl_full
                or (lbl_short in {"ORG", "WORK_OF_ART", "PRODUCT"} and lbl_full in {"ORG", "WORK_OF_ART", "PRODUCT"})
                or (lbl_short in {"GPE", "LOC"} and lbl_full in {"GPE", "LOC"})
            )
            if not same_group:
                continue

            if lbl_short == "PERSON":
                if toks_short[-1] == toks_full[-1] and all(t in toks_full for t in toks_short):
                    candidates_by_low[raw_full.lower()] = raw_full
            else:
                if len(raw_short) >= 4 and (
                    toks_full[: len(toks_short)] == toks_short
                    or toks_full[-len(toks_short) :] == toks_short
                ):
                    candidates_by_low[raw_full.lower()] = raw_full

        # Strict uniqueness guard: only unify when there is EXACTLY 1 matching full entity in the passage
        if len(candidates_by_low) == 1:
            canon_surface = next(iter(candidates_by_low.values()))
            alias_to_canonical[raw_short] = canon_surface

    return alias_to_canonical


def _classify_token_syntactic_role(root_tok, sent, is_span_at_sent_start: bool = False) -> Tuple[str, bool]:
    """
    Classify a mention's head token according to Centering Theory grammatical salience:
      main_subj > appos_subj > sub_subj > agent > dobj_attr > other > pobj > pobj_deep
    """
    curr = root_tok
    crossed_appos = False
    hops = 0
    while (
        curr.dep_ in {"conj", "appos", "compound", "amod"}
        and curr.head != curr
        and sent.start <= curr.head.i < sent.end
        and hops < 6
    ):
        if curr.dep_ == "appos":
            crossed_appos = True
        curr = curr.head
        hops += 1

    dep = curr.dep_
    head = curr.head

    if dep in SUBJECT_DEPS:
        if head == sent.root or head.dep_ == "ROOT":
            return ("appos_subj" if crossed_appos else "main_subj"), True
        return "sub_subj", True

    if dep == "poss" and (head.dep_ in SUBJECT_DEPS or head == sent.root or head.dep_ == "ROOT"):
        return "sub_subj", True

    if (dep == "ROOT" or curr == sent.root) and is_span_at_sent_start:
        return "main_subj", True

    if dep == "pobj":
        if head.dep_ == "agent" or (head.lower_ == "by" and head.head.tag_ in {"VBN", "VBD"}):
            return "agent", False
        depth = 0
        anc = curr
        while anc != sent.root and anc.head != anc and depth < 8:
            anc = anc.head
            depth += 1
        return ("pobj_deep" if depth >= 3 else "pobj"), False

    if dep in DIRECT_OBJ_DEPS:
        return "dobj_attr", False

    if is_span_at_sent_start:
        return "sub_subj", True

    return "other", False


def _find_enclosing_relcl_entity_idx(
    tok,
    sent,
    ent_token_ranges: List[Tuple[int, int]],
) -> int:
    """
    If `tok` lies inside a relative/participial clause (`relcl` / `acl`), return the index
    of the entity in `sent` modified by that clause (handling direct and appositive heads),
    or -1 if none.
    """
    anc = tok
    steps = 0
    while anc != sent.root and anc.head != anc and steps < 12:
        if anc.dep_ in {"relcl", "acl"}:
            noun_head = anc.head
            if not (sent.start <= noun_head.i < sent.end):
                return -1
            for e_idx, (ts, te) in enumerate(ent_token_ranges):
                if ts <= noun_head.i < te:
                    return e_idx
            if noun_head.dep_ in {"appos", "conj"} and sent.start <= noun_head.head.i < sent.end:
                nh2 = noun_head.head
                for e_idx, (ts, te) in enumerate(ent_token_ranges):
                    if ts <= nh2.i < te:
                        return e_idx
            return -1
        anc = anc.head
        steps += 1
    return -1


def _syntactic_salience_weight(
    ana: MentionSpan,
    cand_role: str,
    cand_sent_idx: int,
    cand_ent_idx: int,
    cand_governing_verb_i: int,
    has_compatible_subj_in_win: bool,
    extra_subj_mentions: int,
) -> float:
    # Local relative clause head binding (e.g., "...directed by Kathir, who is known for his films")
    if cand_sent_idx == ana.sent_idx and cand_ent_idx >= 0 and ana.relcl_target_ent_idx == cand_ent_idx:
        return 1.70

    # Binding Principle B: a non-reflexive, non-possessive object pronoun ("him", "her", "them", "it")
    # cannot co-refer with the grammatical subject of its own governing verb in the same sentence
    # (e.g., "Barcelona lost 2-1 to them" -> "them" != "Barcelona").
    if (
        cand_sent_idx == ana.sent_idx
        and ana.is_nonreflexive_obj
        and ana.governing_verb_i >= 0
        and ana.governing_verb_i == cand_governing_verb_i
        and cand_role in {"main_subj", "appos_subj", "sub_subj"}
    ):
        return 0.08

    if cand_role in {"pobj", "pobj_deep"} and not has_compatible_subj_in_win:
        w = 0.95
    else:
        w = ROLE_BASE_WEIGHTS.get(cand_role, 0.85)

    # Centering Theory Subject-to-Subject Parallelism
    if ana.is_subj_like and cand_role in SUBJECT_TIER_ROLES:
        w *= 1.12

    # Discourse topic persistence across multiple subject mentions in the K-window
    if extra_subj_mentions > 0 and cand_role in SUBJECT_TIER_ROLES:
        w *= (1.0 + 0.08 * min(3, extra_subj_mentions))

    return w


def _is_numeric_or_date_surface(text: str) -> bool:
    s = text.strip().lower()
    if not s or len(s) < 2:
        return True
    if re.fullmatch(r"[\d\W]+", s):
        return True
    months = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    if re.fullmatch(rf"(?:\d{{1,2}}\s+)?{months}(?:\s+\d{{1,2}},?)?(?:\s+\d{{2,4}})?", s):
        return True
    return False


def _type_compatibility_weight(anaphor: MentionSpan, ent_label: str, ent_text: str, has_person_in_win: bool) -> float:
    low_ana = anaphor.text.lower()
    low_ent = ent_text.lower().strip()

    if anaphor.kind == "definite_np":
        allowed = DEFINITE_CLASS_MAP.get(low_ana, NON_PERSON_ENTITY_LABELS)
        return 1.0 if ent_label in allowed else 0.1

    if low_ana in MASC_PRONOUNS:
        if any(low_ent.startswith(t) for t in FEM_TITLES):
            return 0.05
        if ent_label == "PERSON":
            return 1.0
        return 0.05 if has_person_in_win else 0.35

    if low_ana in FEM_PRONOUNS:
        if any(low_ent.startswith(t) for t in MASC_TITLES):
            return 0.05
        if ent_label == "PERSON":
            return 1.0
        return 0.05 if has_person_in_win else 0.35

    if low_ana in NEUTER_PRONOUNS:
        if ent_label == "PERSON":
            return 0.02
        return 1.0 if ent_label in NON_PERSON_ENTITY_LABELS else 0.25

    if low_ana in PLURAL_PRONOUNS:
        if ent_label in {"ORG", "NORP", "WORK_OF_ART", "PERSON", "GPE"}:
            return 1.0
        return 0.3

    return 0.5


class SelfAttentionCorefNER:
    """
    Combines spaCy NER with K-sentence sliding-window Transformer Self-Attention
    coreference resolution from the existing SentenceTransformer Bi-Encoder.
    """

    def __init__(
        self,
        spacy_ner,
        embedding_model,
        window_k: int = 4,
        enable_subject_priority: bool = True,
        enable_alias_unification: bool = False,
        enable_unclipped_salience: bool = True,
        attn_batch_size: int = 32,
        max_window_tokens: int = 384,
        min_attn_score: float = 0.025,
        min_combined_score: float = 0.08,
    ):
        self.spacy_ner = spacy_ner
        self.spacy_model = spacy_ner.spacy_model
        self.embedding_model = embedding_model
        self.window_k = window_k
        self.enable_subject_priority = enable_subject_priority
        self.enable_alias_unification = enable_alias_unification
        self.enable_unclipped_salience = enable_unclipped_salience
        self.attn_batch_size = attn_batch_size
        self.max_window_tokens = max_window_tokens
        self.min_attn_score = min_attn_score
        self.min_combined_score = min_combined_score

        hf_first = embedding_model._first_module()
        self.tokenizer = hf_first.tokenizer
        self.auto_model = hf_first.auto_model
        try:
            if hasattr(self.auto_model, "set_attn_implementation"):
                self.auto_model.set_attn_implementation("eager")
            elif hasattr(self.auto_model, "config"):
                self.auto_model.config._attn_implementation = "eager"
        except Exception:
            pass
        self.auto_model.eval()
        self.device = next(self.auto_model.parameters()).device

    def _extract_doc_structure(self, doc):
        sentences: List[str] = []
        sent_entities: List[List[MentionSpan]] = []
        sent_anaphors: List[List[MentionSpan]] = []
        all_baseline_entities: List[Tuple[str, str]] = []

        sents_list = list(doc.sents)
        for s_idx, sent in enumerate(sents_list):
            s_text = sent.text
            sentences.append(s_text)
            s_start_char = sent.start_char

            ents_here: List[MentionSpan] = []
            ent_char_ranges: List[Tuple[int, int]] = []
            ent_tok_ranges: List[Tuple[int, int]] = []
            for ent in sent.ents:
                if ent.label_ == "ORDINAL" or ent.label_ == "CARDINAL":
                    continue
                all_baseline_entities.append((s_text, ent.text))
                if ent.label_ in NON_ANTECEDENT_LABELS or _is_numeric_or_date_surface(ent.text):
                    continue
                rel_s = ent.start_char - s_start_char
                rel_e = ent.end_char - s_start_char
                syn_role, is_subj_like = _classify_token_syntactic_role(
                    ent.root, sent, is_span_at_sent_start=(rel_s <= 2)
                )
                gov_v_i = _find_governing_clause_verb_i(ent.root, sent)
                ents_here.append(
                    MentionSpan(
                        text=ent.text,
                        label=ent.label_,
                        sent_idx=s_idx,
                        char_start=rel_s,
                        char_end=rel_e,
                        kind="entity",
                        syn_role=syn_role,
                        is_subj_like=is_subj_like,
                        governing_verb_i=gov_v_i,
                    )
                )
                ent_char_ranges.append((rel_s, rel_e))
                ent_tok_ranges.append((ent.start, ent.end))

            anas_here: List[MentionSpan] = []
            for tok in sent:
                low = tok.text.lower()
                if low not in ALL_PRONOUNS:
                    continue
                rel_s = tok.idx - s_start_char
                rel_e = rel_s + len(tok.text)
                if any(not (rel_e <= es or rel_s >= ee) for es, ee in ent_char_ranges):
                    continue
                if low == "it":
                    after_text = s_text[rel_e:].lstrip()
                    if PLEONASTIC_IT_RE.match(after_text):
                        continue
                is_poss = (low in POSSESSIVE_PRONOUNS) or (tok.tag_ == "PRP$") or (tok.dep_ == "poss")
                is_refl = low.endswith("self") or low.endswith("selves")
                ana_role, ana_subj_like = _classify_token_syntactic_role(
                    tok, sent, is_span_at_sent_start=(rel_s <= 2)
                )
                is_nonrefl_obj = (not is_poss) and (not is_refl) and (not ana_subj_like) and (
                    tok.dep_ in {"dobj", "iobj", "dative", "pobj"}
                )
                gov_v_i = _find_governing_clause_verb_i(tok, sent) if is_nonrefl_obj else -1
                relcl_ent_idx = _find_enclosing_relcl_entity_idx(tok, sent, ent_tok_ranges)
                anas_here.append(
                    MentionSpan(
                        text=tok.text,
                        label="PRON",
                        sent_idx=s_idx,
                        char_start=rel_s,
                        char_end=rel_e,
                        is_possessive=is_poss,
                        kind="pronoun",
                        syn_role=ana_role,
                        is_subj_like=ana_subj_like,
                        relcl_target_ent_idx=relcl_ent_idx,
                        governing_verb_i=gov_v_i,
                        is_nonreflexive_obj=is_nonrefl_obj,
                    )
                )

            low_s = s_text.lower()
            for phrase in DEFINITE_CLASS_MAP:
                for m in re.finditer(rf"\b{re.escape(phrase)}\b", low_s):
                    rs, re_pos = m.start(), m.end()
                    if any(not (re_pos <= es or rs >= ee) for es, ee in ent_char_ranges):
                        continue
                    np_span = doc.char_span(s_start_char + rs, s_start_char + re_pos, alignment_mode="expand")
                    if np_span is not None:
                        np_role, np_subj_like = _classify_token_syntactic_role(
                            np_span.root, sent, is_span_at_sent_start=(rs <= 2)
                        )
                        np_relcl_idx = _find_enclosing_relcl_entity_idx(np_span.root, sent, ent_tok_ranges)
                    else:
                        np_role, np_subj_like, np_relcl_idx = "other", (rs <= 2), -1
                    anas_here.append(
                        MentionSpan(
                            text=s_text[rs:re_pos],
                            label="DEF_NP",
                            sent_idx=s_idx,
                            char_start=rs,
                            char_end=re_pos,
                            is_possessive=False,
                            kind="definite_np",
                            syn_role=np_role,
                            is_subj_like=np_subj_like,
                            relcl_target_ent_idx=np_relcl_idx,
                        )
                    )

            anas_here.sort(key=lambda x: x.char_start)
            sent_entities.append(ents_here)
            sent_anaphors.append(anas_here)

        return sentences, sent_entities, sent_anaphors, all_baseline_entities

    @staticmethod
    def _char_span_to_tokens(offsets: List[Tuple[int, int]], c_start: int, c_end: int) -> List[int]:
        toks = []
        for t_idx, (os_char, oe_char) in enumerate(offsets):
            if oe_char <= os_char:
                continue
            if os_char < c_end and oe_char > c_start:
                toks.append(t_idx)
        return toks

    def _resolve_topological(
        self,
        base_p2e: Dict[str, List[str]],
        base_s2e: Dict[str, List[str]],
        parsed_passages,
        job_pair_scores,
        use_subject_priority: bool,
        use_alias_unification: bool = False,
        use_unclipped_salience: bool = True,
    ):
        passage_hash_id_to_entities: Dict[str, List[str]] = {k: list(v) for k, v in base_p2e.items()}
        sentence_to_entities: Dict[str, List[str]] = defaultdict(list, {k: list(v) for k, v in base_s2e.items()})
        coref_passage_entity_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        sentence_to_contextual_text: Dict[str, str] = {}
        sentence_to_passage_ids: Dict[str, List[str]] = defaultdict(list)
        decision_map: Dict[Tuple[int, int, int], str] = {}

        total_resolved_links = 0
        total_new_sentence_edges = 0
        total_alias_edges = 0

        for p_idx, (p_hash, sentences, sent_entities, sent_anaphors) in enumerate(parsed_passages):
            alias_map = _build_unambiguous_passage_alias_map(sent_entities) if use_alias_unification else {}

            for s_i, s_txt in enumerate(sentences):
                if p_hash not in sentence_to_passage_ids[s_txt]:
                    sentence_to_passage_ids[s_txt].append(p_hash)
                if alias_map:
                    for e_sp in sent_entities[s_i]:
                        canon = alias_map.get(e_sp.text.strip())
                        if canon and canon not in sentence_to_entities[s_txt]:
                            sentence_to_entities[s_txt].append(canon)
                            total_alias_edges += 1
                            if canon not in passage_hash_id_to_entities[p_hash]:
                                passage_hash_id_to_entities[p_hash].append(canon)
                            coref_passage_entity_counts[p_hash][canon] += 1

            resolved_anaphors: Dict[Tuple[int, int], Tuple[str, str, str]] = {}

            for t_idx, anas in enumerate(sent_anaphors):
                if not anas or (p_idx, t_idx) not in job_pair_scores:
                    continue
                s_text = sentences[t_idx]
                per_anaphor_scores = job_pair_scores[(p_idx, t_idx)]
                replacements: List[Tuple[int, int, str]] = []

                for a_idx, (ana, links) in enumerate(zip(anas, per_anaphor_scores)):
                    if not links:
                        continue

                    cand_records: List[Tuple[str, str, int, int, str, int, float, float]] = []
                    subj_mention_counts: Dict[str, int] = defaultdict(int)
                    for c_kind, c_s_i, c_idx, attn_sc, hid_cos in links:
                        if c_kind == "entity":
                            e_sp = sent_entities[c_s_i][c_idx]
                            c_ent_text = alias_map.get(e_sp.text.strip(), e_sp.text) if alias_map else e_sp.text
                            cand_records.append(
                                (c_ent_text, e_sp.label, c_s_i, c_idx, e_sp.syn_role, e_sp.governing_verb_i, attn_sc, hid_cos)
                            )
                            if e_sp.syn_role in SUBJECT_TIER_ROLES:
                                subj_mention_counts[c_ent_text] += 1
                        elif (c_s_i, c_idx) in resolved_anaphors:
                            r_text, r_label, r_role = resolved_anaphors[(c_s_i, c_idx)]
                            cand_records.append((r_text, r_label, c_s_i, -1, r_role, -1, attn_sc, hid_cos))
                            if r_role in SUBJECT_TIER_ROLES:
                                subj_mention_counts[r_text] += 1

                    if not cand_records:
                        continue

                    has_person = any(lbl == "PERSON" for _, lbl, _, _, _, _, _, _ in cand_records)
                    has_compatible_subj = False
                    if use_subject_priority:
                        for e_text, e_label, _cs, _ci, c_role, _gv, _as, _hc in cand_records:
                            if c_role in SUBJECT_TIER_ROLES and _type_compatibility_weight(ana, e_label, e_text, has_person) >= 0.8:
                                has_compatible_subj = True
                                break

                    # Store (rank_sc, thresh_sc, attn_sc, e_label)
                    best_by_ent: Dict[str, Tuple[float, float, float, str]] = {}

                    for e_text, e_label, c_s_i, c_ent_idx, c_role, c_gov_v, attn_sc, hid_cos in cand_records:
                        type_w = _type_compatibility_weight(ana, e_label, e_text, has_person)
                        if type_w < 0.1:
                            continue
                        dist = max(0, t_idx - c_s_i)
                        recency_w = 0.90 ** max(0, dist - 1)
                        raw_comb = 0.75 * attn_sc + 0.25 * max(0.0, hid_cos)
                        if use_subject_priority:
                            syn_w = _syntactic_salience_weight(
                                ana=ana,
                                cand_role=c_role,
                                cand_sent_idx=c_s_i,
                                cand_ent_idx=c_ent_idx,
                                cand_governing_verb_i=c_gov_v,
                                has_compatible_subj_in_win=has_compatible_subj,
                                extra_subj_mentions=max(0, subj_mention_counts.get(e_text, 0) - 1),
                            )
                        else:
                            syn_w = 1.0
                        rank_sc = type_w * syn_w * recency_w * raw_comb
                        # Principle-B violation (syn_w <= 0.1) still blocks, while mild pobj penalty (<1.0) only ranks!
                        if use_unclipped_salience and syn_w > 0.15:
                            thresh_sc = type_w * max(1.0, syn_w) * recency_w * raw_comb
                        else:
                            thresh_sc = rank_sc

                        prev = best_by_ent.get(e_text)
                        if prev is None or rank_sc > prev[0]:
                            best_by_ent[e_text] = (rank_sc, thresh_sc, attn_sc, e_label)

                    if not best_by_ent:
                        continue

                    winner_ent, (_win_rank, win_thresh, win_attn, win_lbl) = max(
                        best_by_ent.items(), key=lambda kv: kv[1][0]
                    )
                    if win_attn < self.min_attn_score or win_thresh < self.min_combined_score:
                        continue

                    resolved_anaphors[(t_idx, a_idx)] = (winner_ent, win_lbl, ana.syn_role)
                    decision_map[(p_idx, t_idx, a_idx)] = winner_ent
                    total_resolved_links += 1

                    if winner_ent not in sentence_to_entities[s_text]:
                        sentence_to_entities[s_text].append(winner_ent)
                        total_new_sentence_edges += 1
                    if winner_ent not in passage_hash_id_to_entities[p_hash]:
                        passage_hash_id_to_entities[p_hash].append(winner_ent)
                    coref_passage_entity_counts[p_hash][winner_ent] += 1

                    explicit_low_in_s = {e.text.lower() for e in sent_entities[t_idx]}
                    if winner_ent.lower() not in explicit_low_in_s:
                        rep_str = f"{winner_ent}'s" if ana.is_possessive else winner_ent
                        replacements.append((ana.char_start, ana.char_end, rep_str))

                if replacements and s_text not in sentence_to_contextual_text:
                    replacements.sort(key=lambda x: x[0], reverse=True)
                    ctx_s = s_text
                    last_start = len(ctx_s) + 1
                    for rs, re_pos, rep_str in replacements:
                        if re_pos <= last_start:
                            ctx_s = ctx_s[:rs] + rep_str + ctx_s[re_pos:]
                            last_start = rs
                    sentence_to_contextual_text[s_text] = ctx_s

        self.last_sentence_to_passage_ids = dict(sentence_to_passage_ids)
        self.last_alias_edges_added = total_alias_edges
        return (
            passage_hash_id_to_entities,
            dict(sentence_to_entities),
            {k: dict(v) for k, v in coref_passage_entity_counts.items()},
            sentence_to_contextual_text,
            total_resolved_links,
            total_new_sentence_edges,
            decision_map,
        )

    def resolve_cached_ablation(
        self,
        use_subject_priority: bool,
        use_alias_unification: bool = False,
        use_unclipped_salience: bool = True,
    ):
        if not hasattr(self, "_ablation_cache") or self._ablation_cache is None:
            raise RuntimeError("No ablation cache stored; call batch_ner_with_attention_coref(..., cache_for_ablation=True).")
        base_p2e, base_s2e, parsed_passages, job_pair_scores = self._ablation_cache
        return self._resolve_topological(
            base_p2e=base_p2e,
            base_s2e=base_s2e,
            parsed_passages=parsed_passages,
            job_pair_scores=job_pair_scores,
            use_subject_priority=use_subject_priority,
            use_alias_unification=use_alias_unification,
            use_unclipped_salience=use_unclipped_salience,
        )

    def batch_ner_with_attention_coref(
        self,
        hash_id_to_passage: Dict[str, str],
        max_workers: int = 16,
        precomputed_docs=None,
        cache_for_ablation: bool = False,
    ):
        def _sync():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        _sync()
        t_loop0 = time.perf_counter()
        passage_ids = list(hash_id_to_passage.keys())
        passage_list = [hash_id_to_passage[pid] for pid in passage_ids]
        if (
            precomputed_docs is not None
            and len(precomputed_docs) == len(passage_list)
            and (len(passage_list) == 0 or precomputed_docs[0].text == passage_list[0])
        ):
            docs_iter = precomputed_docs
        else:
            # Stream via generator (do NOT wrap in list()) so spacy-transformers Doc._.trf_data
            # GPU tensors are freed after each passage instead of accumulating ~9 GB VRAM!
            pipe_bs = max(1, min(64, len(passage_list) // max(1, max_workers) or 16))
            docs_iter = self.spacy_model.pipe(passage_list, batch_size=pipe_bs)

        passage_hash_id_to_entities: Dict[str, List[str]] = {}
        sentence_to_entities: Dict[str, List[str]] = defaultdict(list)
        coref_passage_entity_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        sentence_to_contextual_text: Dict[str, str] = {}

        # Canonicalize minor case duplicates within corpus while keeping an authentic surface form
        lower_to_canonical_surface: Dict[str, str] = {}

        parsed_passages = []
        window_jobs = []
        prep_cpu_sec = 0.0

        for p_idx, doc in enumerate(docs_iter):
            t_prep0 = time.perf_counter()
            p_hash = passage_ids[p_idx]
            sentences, sent_entities, sent_anaphors, all_base = self._extract_doc_structure(doc)

            unique_p_ents: List[str] = []
            seen_p_ents: Set[str] = set()
            for s_text, e_text in all_base:
                low_e = e_text.lower().strip()
                if low_e not in lower_to_canonical_surface:
                    lower_to_canonical_surface[low_e] = e_text
                if e_text not in sentence_to_entities[s_text]:
                    sentence_to_entities[s_text].append(e_text)
                if e_text not in seen_p_ents:
                    seen_p_ents.add(e_text)
                    unique_p_ents.append(e_text)

            passage_hash_id_to_entities[p_hash] = unique_p_ents
            parsed_passages.append((p_hash, sentences, sent_entities, sent_anaphors))

            # Build K-sentence sliding windows for sentences containing anaphors
            for t_idx, anas in enumerate(sent_anaphors):
                if not anas:
                    continue
                w_start = max(0, t_idx - self.window_k)
                has_any_ent = any(len(sent_entities[i]) > 0 for i in range(w_start, t_idx + 1))
                # Also allow window if earlier sentences had anaphors (chained coref) and some entity existed earlier
                has_prior_chain = t_idx > 0 and any(len(sent_entities[i]) > 0 for i in range(0, w_start))
                if not has_any_ent and not has_prior_chain:
                    continue

                # Construct window string & sentence char offsets inside window
                sent_offsets_in_win: Dict[int, int] = {}
                parts = []
                cursor = 0
                for s_i in range(w_start, t_idx + 1):
                    sent_offsets_in_win[s_i] = cursor
                    parts.append(sentences[s_i])
                    cursor += len(sentences[s_i]) + 1
                win_text = " ".join(parts)
                window_jobs.append((p_idx, t_idx, w_start, win_text, sent_offsets_in_win))
            prep_cpu_sec += time.perf_counter() - t_prep0

        del docs_iter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _sync()
        t_win_prep_done = time.perf_counter()
        total_spacy_and_prep = t_win_prep_done - t_loop0
        spacy_only_sec = max(0.0, total_spacy_and_prep - prep_cpu_sec)
        logger.info(
            f"[AttentionCoref] Running Self-Attention over {len(window_jobs)} K-sentence windows "
            f"(K={self.window_k}, device={self.device})..."
        )

        # Sort windows by character length so batches have minimal padding overhead,
        # while keyed by (p_idx, t_idx) so output order is 100% deterministic.
        window_jobs.sort(key=lambda x: len(x[3]))

        # Store pairwise link scores computed from Transformer Self-Attention:
        # job_pair_scores[(p_idx, t_idx)] = list over anaphor_idx of list of candidate link tuples
        job_pair_scores: Dict[Tuple[int, int], List[List[Tuple[str, int, int, float, float]]]] = {}
        # Tuple: (cand_kind, cand_sent_idx, cand_item_idx, attn_score, hidden_cos)

        for b_start in range(0, len(window_jobs), self.attn_batch_size):
            batch = window_jobs[b_start : b_start + self.attn_batch_size]
            win_texts = [job[3] for job in batch]

            enc = self.tokenizer(
                win_texts,
                padding=True,
                truncation=True,
                max_length=self.max_window_tokens,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets_batch = enc.pop("offset_mapping").tolist()
            seq_lens = enc["attention_mask"].sum(dim=1).tolist()
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.auto_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_attentions=True,
                    output_hidden_states=True,
                )

                num_layers = len(outputs.attentions)
                upper_layer_indices = list(range(num_layers // 2, num_layers))
                last_hidden_np = (
                    torch.nn.functional.normalize(outputs.last_hidden_state, p=2, dim=-1)
                    .cpu()
                    .numpy()
                )  # (B, T_b, D)

                # Precompute token spans on CPU and collect all anaphor queries in this batch
                # so we do ONE compact GPU->CPU transfer (~4 MB) per batch without torch.stack OOM!
                batch_meta = []
                ana_gpu_queries: List[Tuple[int, List[int]]] = []
                for b_i, (p_idx, t_idx, w_start, _w_text, sent_off) in enumerate(batch):
                    _p_hash, _sents, sent_entities, sent_anaphors = parsed_passages[p_idx]
                    s_len = int(seq_lens[b_i])
                    offsets = offsets_batch[b_i][:s_len]
                    hid_b = last_hidden_np[b_i, :s_len]

                    cand_items = []
                    for s_i in range(w_start, t_idx + 1):
                        base_c = sent_off[s_i]
                        for e_idx, e_span in enumerate(sent_entities[s_i]):
                            toks = self._char_span_to_tokens(
                                offsets, base_c + e_span.char_start, base_c + e_span.char_end
                            )
                            if toks:
                                vec = hid_b[toks].mean(axis=0)
                                nrm = np.linalg.norm(vec)
                                if nrm > 0:
                                    vec = vec / nrm
                                cand_items.append(("entity", s_i, e_idx, e_span.char_end, toks, vec))
                        if s_i < t_idx:
                            for a_idx, a_span in enumerate(sent_anaphors[s_i]):
                                toks = self._char_span_to_tokens(
                                    offsets, base_c + a_span.char_start, base_c + a_span.char_end
                                )
                                if toks:
                                    vec = hid_b[toks].mean(axis=0)
                                    nrm = np.linalg.norm(vec)
                                    if nrm > 0:
                                        vec = vec / nrm
                                    cand_items.append(("anaphor", s_i, a_idx, a_span.char_end, toks, vec))

                    base_t = sent_off[t_idx]
                    ana_entries = []
                    for ana in sent_anaphors[t_idx]:
                        ana_toks = self._char_span_to_tokens(
                            offsets, base_t + ana.char_start, base_t + ana.char_end
                        )
                        if not ana_toks or not cand_items:
                            ana_entries.append((ana, None, -1))
                            continue
                        ana_vec = hid_b[ana_toks].mean(axis=0)
                        a_nrm = np.linalg.norm(ana_vec)
                        if a_nrm > 0:
                            ana_vec = ana_vec / a_nrm
                        q_idx = len(ana_gpu_queries)
                        ana_gpu_queries.append((b_i, ana_toks))
                        ana_entries.append((ana, ana_vec, q_idx))

                    batch_meta.append((p_idx, t_idx, s_len, cand_items, ana_entries))

                if ana_gpu_queries:
                    # Gather only anaphor rows across upper layers: shape (L_up, N_ana, H, T_b) (~4 MB)
                    per_layer_ana = []
                    for l_idx in upper_layer_indices:
                        l_attn = outputs.attentions[l_idx]  # (B, H, T_b, T_b)
                        rows = [
                            l_attn[b_i, :, a_toks[0], :]
                            if len(a_toks) == 1
                            else l_attn[b_i, :, a_toks, :].mean(dim=1)
                            for b_i, a_toks in ana_gpu_queries
                        ]
                        per_layer_ana.append(torch.stack(rows, dim=0))  # (N_ana, H, T_b)
                    batch_ana_attns_np = torch.stack(per_layer_ana, dim=0).cpu().numpy()
                    del per_layer_ana
                else:
                    batch_ana_attns_np = None

                del outputs, input_ids, attention_mask

            for p_idx, t_idx, s_len, cand_items, ana_entries in batch_meta:
                per_anaphor_scores = []
                for ana, ana_vec, q_idx in ana_entries:
                    if q_idx < 0:
                        per_anaphor_scores.append([])
                        continue
                    attn_from_ana = batch_ana_attns_np[:, q_idx, :, :s_len]  # (L_up, H, s_len)
                    links_for_ana = []
                    for c_kind, c_s_i, c_idx, c_char_end, c_toks, c_vec in cand_items:
                        if c_s_i == t_idx and c_char_end > ana.char_start:
                            continue
                        span_head_attn = attn_from_ana[:, :, c_toks].max(axis=2)
                        top3_heads = np.sort(span_head_attn, axis=1)[:, -3:]
                        attn_score = float(top3_heads.mean())
                        hid_cos = float(np.dot(ana_vec, c_vec))
                        links_for_ana.append((c_kind, c_s_i, c_idx, attn_score, hid_cos))
                    per_anaphor_scores.append(links_for_ana)
                job_pair_scores[(p_idx, t_idx)] = per_anaphor_scores

        _sync()
        t_attn_done = time.perf_counter()

        base_p2e_snapshot = {k: list(v) for k, v in passage_hash_id_to_entities.items()}
        base_s2e_snapshot = {k: list(v) for k, v in sentence_to_entities.items()}
        if cache_for_ablation:
            self._ablation_cache = (base_p2e_snapshot, base_s2e_snapshot, parsed_passages, job_pair_scores)

        (
            passage_hash_id_to_entities,
            resolved_s2e,
            resolved_counts,
            sentence_to_contextual_text,
            total_resolved_links,
            total_new_sentence_edges,
            decision_map,
        ) = self._resolve_topological(
            base_p2e=base_p2e_snapshot,
            base_s2e=base_s2e_snapshot,
            parsed_passages=parsed_passages,
            job_pair_scores=job_pair_scores,
            use_subject_priority=self.enable_subject_priority,
            use_alias_unification=self.enable_alias_unification,
            use_unclipped_salience=self.enable_unclipped_salience,
        )
        self.last_decision_map = decision_map

        _sync()
        t_resolve_done = time.perf_counter()
        self.last_timings = {
            "num_windows": len(window_jobs),
            "resolved_anaphors": total_resolved_links,
            "added_sentence_edges": total_new_sentence_edges,
            "added_alias_edges": getattr(self, "last_alias_edges_added", 0),
            "contextualized_sentences": len(sentence_to_contextual_text),
            "spacy_ner_sec": round(spacy_only_sec, 3),
            "anaphor_and_window_prep_sec": round(prep_cpu_sec, 3),
            "self_attention_forward_and_span_sec": round(t_attn_done - t_win_prep_done, 3),
            "chained_resolution_and_hash_unify_sec": round(t_resolve_done - t_attn_done, 3),
        }
        logger.info(
            f"[AttentionCoref] Resolved {total_resolved_links} anaphors -> "
            f"added {total_new_sentence_edges} coref + {getattr(self, 'last_alias_edges_added', 0)} alias Entity-Sentence edges "
            f"({len(sentence_to_contextual_text)} sentences contextualized) | "
            f"SubjPriority={self.enable_subject_priority} | Alias={self.enable_alias_unification} | "
            f"Self-Attn={self.last_timings['self_attention_forward_and_span_sec']:.2f}s."
        )
        return (
            passage_hash_id_to_entities,
            resolved_s2e,
            resolved_counts,
            sentence_to_contextual_text,
        )
