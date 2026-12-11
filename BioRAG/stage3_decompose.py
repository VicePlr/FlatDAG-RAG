"""Stage 3: Decompose (rule-based innermost-first multi-root DAG question planner)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple

from .stage2_clustering import MacroContextClusterer
from .types import _PAREN_DISAMBIG_RE

_WH_SINGLE = {
    "Who", "What", "Which", "Where", "When", "Why", "How", "Whose", "Whom",
    "Are", "Were", "Is", "Was", "Do", "Does", "Did", "Can", "Between", "During", "In", "On", "At", "From",
}
_PERSON_HEADS = {
    "person", "individual", "man", "woman", "actor", "actress", "singer", "performer",
    "composer", "author", "writer", "director", "founder", "creator", "producer",
    "leader", "ruler", "president", "mayor", "governor", "king", "queen", "emperor",
    "mother", "father", "spouse", "husband", "wife", "child", "son", "daughter", "player",
    "character", "officer", "colonel", "general", "architect", "coach", "ceo", "designer",
    "screenwriter", "navigator", "explorer", "priest", "monarch", "publisher",
}
_COMPOUND_ROLE_HEADS = (
    "performer", "designer", "screenwriter", "director", "author", "writer",
    "founder", "creator", "composer", "producer", "architect", "publisher",
    "developer", "manufacturer", "maker", "owner", "leader", "president", "coach",
)
_SCALAR_ATTR_NOUNS = {
    "name", "title", "same", "start", "end", "date", "year", "population", "size",
    "length", "height", "area", "age", "number", "amount", "cost", "part", "member",
    "kind", "type", "sort", "color", "nationality", "gender", "profession", "occupation",
    "resignation", "death", "birth", "marriage", "election", "defeat", "victory",
    "release", "premiere", "debut", "opening", "closing", "duration", "history",
    "terms", "average", "championships", "titles", "coast", "shore", "side", "edge", "half", "border",
}
_TAUTOLOGY_RE = re.compile(
    r"^(?:(?:who|what|which)\s+(?:is|are|was|were)\s+(?:(?:the|a|an)\s+(?:name|title|person|thing|one|place|city|country)\s+(?:of\s+)?)?|(?P<wh2>when|where|how|why)\s+(?:is|are|was|were|did|does|do)\s+)\[SLOT_\d+\]$",
    re.IGNORECASE,
)
_SCALAR_WHEN_OUTER_RE = re.compile(
    r"^(?:when|what\s+year|what\s+date)\s+(?:was|is|were)\s+(?:the\s+)?(?:start|end|beginning|date|year)\s+of\s+\[SLOT_\d+\]$",
    re.IGNORECASE,
)
_CONTENT_IGNORE = {
    "who", "what", "which", "whose", "whom", "is", "are", "was", "were",
    "do", "does", "did", "has", "have", "had", "be", "been", "can", "could", "will", "would",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "as",
    "and", "or", "name", "title", "called", "found", "located",
}
_STOP_ROLE_TOKENS = {
    "is", "was", "are", "were", "has", "had", "have", "did", "does", "preached",
    "played", "plays", "lived", "died", "born", "located", "founded", "started", "became",
    "bought", "shared", "shares", "who", "which", "that", "where", "whose", "whom",
    "before", "after", "during", "empty", "empties", "meet", "meets", "attend", "first",
}

_ANCHOR_NO_AND_PAT = r"(?:\[SLOT_\d+\]|\"[^\"]+\"|(?:the\s+)?[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*(?:\s+(?:(?:of|the|in|on|at|to|for|with|a|an|de|von|d'|al|el|la|le|del|da)\s+)*[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*)*)"
_POSS_ANCHOR_PAT = rf"(?:{_ANCHOR_NO_AND_PAT}(?:\s+[a-z\u00C0-\u017F]{{3,14}})?)"
_ANCHOR_PAT = r"(?:\[SLOT_\d+\]|\"[^\"]+\"|(?:the\s+)?[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*(?:\s+(?:(?:of|the|and|&|in|on|at|to|for|with|a|an|de|von|d'|al|el|la|le|del|da|,)\s+)*[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*)*)"

_NO_LOWER_NOUN_AHEAD = r"(?![A-Za-z0-9\u00C0-\u017F'])(?![ \t]+(?!(?:is|was|are|were|has|had|have|did|does|can|could|will|would|who|which|that|where|whose|whom|in|on|at|by|for|from|to|with|about|near|between|and|or|after|before|during|empty|empties|become|became|first|meet|meets|reach|open|won|played|plays|died|born|located|created|established|expelled|abolished)\b)[a-z])"
_ROLE_WORD_PAT = r"(?!(?:the|a|an|in|on|from|of|by|at|for|with|as|to|near|between|who|which|that|where|whose|whom|is|was|are|were|has|had|have|did|does)\b)[a-z][a-z0-9\-]*"

_POSSESSIVE_RE = re.compile(
    rf"(?P<full>(?P<anc>{_POSS_ANCHOR_PAT})(?:'s|’s)\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+{_ROLE_WORD_PAT}){{0,2}})(?P<qual>\s+(?:in|on|from)\s+{_ANCHOR_NO_AND_PAT})?)"
)
_PLAYED_VERB_PREFIX_RE = re.compile(r"\b(?:played|portrayed|voiced|starred\s+as)\s+$", re.IGNORECASE)
_PASSIVE_PRED_PREFIX_RE = re.compile(r"\b(?:as|into)\s+$", re.IGNORECASE)

_NOUN_COMPOUND_RE = re.compile(
    rf"(?P<full>\bthe\s+(?P<anc>{_ANCHOR_PAT})\s+(?P<role>{'|'.join(_COMPOUND_ROLE_HEADS)})\b)"
)
_BETWEEN_PAIR_RE = re.compile(
    rf"(?P<full>\bthe\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+{_ROLE_WORD_PAT}){{0,2}})\s+between\s+(?P<a1>{_ANCHOR_NO_AND_PAT})\s+and\s+(?P<a2>{_ANCHOR_NO_AND_PAT}){_NO_LOWER_NOUN_AHEAD})"
)
_NESTED_OF_ORIGIN_RE = re.compile(
    rf"(?P<full>\bthe\s+(?P<role>(?:country|state|city|place|town|region|land)\s+of\s+(?:origin|birth|citizenship|residence|death))\s+of\s+(?P<anc>{_ANCHOR_PAT}){_NO_LOWER_NOUN_AHEAD})"
)
_CORE_OF_GENITIVE_RE = re.compile(
    rf"(?P<full>(?:the|a|an)\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+(?:and\s+(?:the\s+)?)?{_ROLE_WORD_PAT}){{0,3}})\s+(?P<prep>of|from|about|near|containing|immediately\s+north\s+of|immediately\s+south\s+of|north\s+of|south\s+of|east\s+of|west\s+of|larger\s+than|smaller\s+than|titled\s+after|named\s+after)\s+(?P<anc>{_ANCHOR_PAT}){_NO_LOWER_NOUN_AHEAD})"
)
_IN_BY_SLOT_GENITIVE_RE = re.compile(
    rf"(?P<full>(?:the|a|an)\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+{_ROLE_WORD_PAT}){{0,3}})\s+(?P<prep>in|by|for|at|with)\s+(?P<anc>{_ANCHOR_PAT}){_NO_LOWER_NOUN_AHEAD})"
)
_CONTACT_REL_RE = re.compile(
    rf"(?P<full>\bthe\s+(?P<head>continent|country|state|city|town|county|region|place|university|college|school|film|movie|book|album|song|band|team|league|company|network)\s+(?P<anc>{_ANCHOR_NO_AND_PAT})\s+(?P<vp>(?:was|is|were)\s+(?:born|raised|educated|located|filmed|set|founded|formed|buried)\s+(?:in|at|on)|played\s+(?:for|in)|attended|graduated\s+from|wrote|directed))"
)
_PREP_WH_RE = re.compile(
    r"(?:,\s*and|\b(?:of|in|at|from|to|by|with|about|played|and))\s+(?P<full>(?P<wh>where|who)\s+(?P<body>[^?.]+))"
)
_REL_PRON_PAT = r"(?:(?:in|on|at|from|after|before|by|for|with|under|through|during)\s+(?:which|whom)|who|which|that|where|whose|whom)"
_REL_CLAUSE_RE = re.compile(
    rf"(?P<full>(?:the|a|an)?\s*(?P<head>(?:[A-Z][a-z]+\s+)?[a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){{0,3}})\s+(?P<rel>{_REL_PRON_PAT})\b\s*(?P<body>[^?.]+))"
)

_OUTER_VERB_AFTER_SLOT_RE = re.compile(
    r"^(?P<inner>\S+.*?\[SLOT_\d+\](?:\s+(?:is|was|were|are)\s+(?:from|located|born|in|at))?)\s+(?P<tail>(?:preached|was|is|were|are|located|born|died|lived|studied|played|plays|bought|became|become|founded|started|empty|empties|first\s+attend|attend|meet|meets|created|established|expelled)\b.*)$",
    re.IGNORECASE,
)
_INTRANS_REL_TAIL_RE = re.compile(
    r"^(?P<inner>.+?\b(?:died|born|formed|founded|awarded|located|can\s+be\s+found|is\s+from|was\s+from))\s+(?P<tail>(?:empty|empties|become|became|first\s+attend|attend|meet|meets|created|established|expelled|and\s+the\s+[A-Z]).*)$",
    re.IGNORECASE,
)
_PASSIVE_PARTICIPLE_TAIL_RE = re.compile(
    r"^(?P<inner>.+?\b[A-Z][A-Za-z0-9.\-\u00C0-\u017F']*)\s+(?P<tail>(?:expelled|abolished|established|created)\s+(?:from|in|by|at)\s+.*)$"
)
_TRAILING_OUTER_AUX_RE = re.compile(
    r"^(?P<inner>.+?)\s+(?P<aux>be\s+(?:found|located|seen|heard|used|held)|located)$",
    re.IGNORECASE,
)
_COMMA_PRED_RE = re.compile(
    r"^(?P<inner>[^,]+),\s*(?P<tail>(?:is|was|are|were|has|had|became|bought|preached|located)\b.*)$"
)

_BC_OR_PAIR_RE = re.compile(r",\s*(?P<e1>[^,?]+?)\s+or\s+(?P<e2>[^?]+?)\s*\??$")
_BC_BOTH_AND_RE = re.compile(
    r"\b(?:both\s+(?:films|movies|books|songs|albums|people|men|women)?\s*,?\s*|between\s+)(?P<e1>[A-Z][^,?]+?)\s+and\s+(?P<e2>[A-Z][^,?]+?)(?:\s*,|\s+(?:have|has|are|were|is|was)\b|\s*\??$)"
)
_BC_ROLES = (
    "director", "mother", "father", "composer", "author", "founder",
    "producer", "creator", "spouse", "husband", "wife", "performer",
)
_ZERO_HOP_DIRECT_COMP_RE = re.compile(
    r"^(?:are|were|do|does|did|is|was)\s+(?:both\s+)?[A-Z][^?]+\s+and\s+[A-Z][^?]+\??$|^(?:which|who)\s+(?:is|was|has|had)\s+(?:older|younger|taller|larger|smaller|more|born\s+first|born\s+earlier|died\s+first)[^?]*,\s*[A-Z][^,?]+\s+or\s+[A-Z][^?]+\??$",
    re.IGNORECASE,
)
_SLOT_FIND_RE = re.compile(r"\[SLOT_(\d+)\]")


@dataclass
class DAGSubGoal:
    """Single atomic subquery node in a multi-hop decomposition DAG."""
    slot_id: int
    template: str
    depends_on: List[int]
    layer: int = 1


@dataclass
class DAGPlanV32:
    """Topological execution plan of atomic subqueries and their dependency layers."""
    is_decomposed: bool
    is_dual_branch_comp: bool
    nodes: List[DAGSubGoal]
    num_layers: int
    is_direct_comp: bool = False
    is_deep_fallback: bool = False
    dual_c1_queries: List[str] = field(default_factory=list)
    dual_entities: Tuple[str, str] = ("", "")
    dual_role: str = ""
    dual_attr_hint: str = ""

    @property
    def is_deep(self) -> bool:
        """Return True if the question requires 3 or more reasoning hops."""
        return len(self.nodes) >= 3 or self.is_deep_fallback

    def recommended_cycles(self, max_cycles: int, enable_4hop: bool = True) -> int:
        """Determine the number of retrieval cycles directly from DAG depth and structure."""
        if self.is_direct_comp and not self.is_decomposed:
            return 1
        if self.is_dual_branch_comp:
            return 2
        if enable_4hop:
            base_min = 4 if (len(self.nodes) >= 4 or self.is_deep_fallback) else (3 if len(self.nodes) == 3 else 2)
            return min(max_cycles, max(self.num_layers, base_min))
        if self.is_decomposed:
            return min(max_cycles, max(2, self.num_layers))
        return min(max_cycles, 3 if self.is_deep_fallback else 2)

    @property
    def non_final_root_nodes(self) -> List[DAGSubGoal]:
        """Return all Layer-1 root subqueries that feed into downstream dependent nodes."""
        if len(self.nodes) <= 1:
            return []
        final_slot_id = self.nodes[-1].slot_id
        return [node for node in self.nodes if node.layer == 1 and node.slot_id != final_slot_id]


def _is_bare_wh(anc: str) -> bool:
    parts = anc.strip().split()
    return len(parts) == 1 and parts[0] in _WH_SINGLE and not anc.startswith("[SLOT_")


def _has_anchor(s: str, allow_descriptive: bool = False) -> bool:
    if "[SLOT_" in s or '"' in s:
        return True
    toks = re.findall(r"\b[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*\b", s)
    if len(toks) >= 2 or any(m not in _WH_SINGLE and len(m) >= 2 for m in toks):
        return True
    if allow_descriptive:
        c_toks = [
            t.lower()
            for t in re.findall(r"[a-z]{4,}", s.lower())
            if t.lower() not in _CONTENT_IGNORE and t.lower() not in _STOP_ROLE_TOKENS
        ]
        return len(c_toks) >= 3
    return False


def _valid_outer(outer: str, slot_tok: str) -> bool:
    clean = re.sub(r"\s+", " ", outer.strip(" ?.,"))
    if _TAUTOLOGY_RE.match(clean) or _SCALAR_WHEN_OUTER_RE.match(clean):
        return False
    without = clean.replace(slot_tok, " ")
    toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", without)]
    meaningful = [t for t in toks if t not in _CONTENT_IGNORE]
    return len(meaningful) >= 1


def _wh_prefix_for_head(head: str) -> str:
    last_w = head.strip().split()[-1].lower()
    return "Who is" if last_w in _PERSON_HEADS else "What is"


def _normalize_multisents(q: str) -> str:
    if ". " not in q:
        return q
    parts = [p.strip() for p in q.split(". ") if p.strip()]
    if len(parts) == 2 and any(parts[1].lower().startswith(w) for w in ("who ", "what ", "when ", "where ", "which ", "how ")):
        p0, p1 = parts[0].rstrip("."), parts[1]
        m_subj = re.match(
            r"^(?:An?|The)\s+([^,]+?)\s+(?:was|were|is)\s+(?:held|located|established|occurred)\s+(in|at|on)\s+(.+)$",
            p0,
            re.IGNORECASE,
        )
        if m_subj:
            ev_np, prep, loc_np = m_subj.group(1), m_subj.group(2), m_subj.group(3)
            p1_clean = re.sub(
                r"\bthe\s+" + re.escape(ev_np.split()[-1]) + r"\b",
                f"the {ev_np} {prep} {loc_np}",
                p1,
                flags=re.IGNORECASE,
            )
            if p1_clean != p1:
                return p1_clean
        return f"{p1.rstrip('?')} ({p0})?"
    return q


def _contains_unpeeled_inner_hop(body: str) -> bool:
    for m in _POSSESSIVE_RE.finditer(body):
        anc = m.group("anc").strip()
        role_w = m.group("role").split()
        if not _is_bare_wh(anc) and role_w and role_w[-1].lower() not in _SCALAR_ATTR_NOUNS:
            if not _PLAYED_VERB_PREFIX_RE.search(body[: m.start("full")]):
                return True
    if _NOUN_COMPOUND_RE.search(body) or _CONTACT_REL_RE.search(body) or _NESTED_OF_ORIGIN_RE.search(body):
        return True
    for m in _CORE_OF_GENITIVE_RE.finditer(body):
        role = m.group("role").strip()
        anc = m.group("anc").strip()
        r_words = [w.lower() for w in role.split() if w.lower() not in ("and", "the")]
        if r_words and not any(w in _STOP_ROLE_TOKENS or w in _SCALAR_ATTR_NOUNS for w in r_words):
            if not _is_bare_wh(anc) and _has_anchor(anc):
                return True
    return False


def peel_one_atomic_v32(curr_q: str, slot_idx: int) -> Optional[Tuple[str, str]]:
    slot_tok = f"[SLOT_{slot_idx}]"

    # 1. Possessive Genitive: "<Anchor>'s <role> [in <Work>]"
    for m in reversed(list(_POSSESSIVE_RE.finditer(curr_q))):
        anc = m.group("anc").strip()
        if _is_bare_wh(anc) or _PLAYED_VERB_PREFIX_RE.search(curr_q[: m.start("full")]):
            continue
        kept_role = []
        for rw in m.group("role").split():
            if rw.lower() in _STOP_ROLE_TOKENS:
                break
            kept_role.append(rw)
        if not kept_role or kept_role[-1].lower() in _SCALAR_ATTR_NOUNS:
            continue
        role_str = " ".join(kept_role)
        span_start = m.start("full")
        role_end = m.start("role") + len(role_str)
        qual_str = ""
        span_end = role_end
        if m.group("qual") and role_end == m.end("role"):
            qual_clean = m.group("qual").rstrip(" ?.,")
            qual_str = qual_clean
            span_end = m.start("qual") + len(qual_clean)
        outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
        if _valid_outer(outer, slot_tok):
            return f"{_wh_prefix_for_head(role_str)} {anc}'s {role_str}{qual_str}?", outer

    # 2. Noun-Noun Role Compound: "the Southeast Library designer"
    for m in reversed(list(_NOUN_COMPOUND_RE.finditer(curr_q))):
        anc = m.group("anc").strip()
        role = m.group("role").strip()
        if _is_bare_wh(anc) or not _has_anchor(anc):
            continue
        outer = (curr_q[: m.start("full")] + slot_tok + curr_q[m.end("full") :]).strip()
        if _valid_outer(outer, slot_tok):
            return f"{_wh_prefix_for_head(role)} the {role} of {anc}?", outer

    # 3. Contact / Zero-Pronoun Relative Clause: "the continent César Gaytan was born in"
    for m in reversed(list(_CONTACT_REL_RE.finditer(curr_q))):
        head = m.group("head").strip()
        anc = m.group("anc").strip()
        vp = m.group("vp").strip()
        if _is_bare_wh(anc) or not _has_anchor(anc):
            continue
        outer = (curr_q[: m.start("full")] + slot_tok + curr_q[m.end("full") :]).strip()
        if _valid_outer(outer, slot_tok):
            q_out = f"What {head} {anc} {vp}?" if not vp.startswith(("was", "is", "were")) else f"What is the {head} that {anc} {vp}?"
            return q_out, outer

    # 4. Atomic Innermost Genitives (BEFORE relative clauses to prevent Double-Hop Collapse!)
    for m in reversed(list(_NESTED_OF_ORIGIN_RE.finditer(curr_q))):
        role = m.group("role").strip()
        anc = m.group("anc").strip()
        if _is_bare_wh(anc) or not _has_anchor(anc):
            continue
        outer = (curr_q[: m.start("full")] + slot_tok + curr_q[m.end("full") :]).strip()
        if _valid_outer(outer, slot_tok):
            return f"What is the {role} of {anc}?", outer

    for m in reversed(list(_BETWEEN_PAIR_RE.finditer(curr_q))):
        role = m.group("role").strip()
        a1, a2 = m.group("a1").strip(), m.group("a2").strip()
        if _is_bare_wh(a1) or _is_bare_wh(a2):
            continue
        outer = (curr_q[: m.start("full")] + slot_tok + curr_q[m.end("full") :]).strip()
        if _valid_outer(outer, slot_tok):
            return f"What is the {role} between {a1} and {a2}?", outer

    for gen_re, require_slot_or_by in ((_CORE_OF_GENITIVE_RE, False), (_IN_BY_SLOT_GENITIVE_RE, True)):
        for m in reversed(list(gen_re.finditer(curr_q))):
            prep = m.group("prep").strip()
            anc = m.group("anc").strip()
            if require_slot_or_by:
                if prep.lower() in ("in", "at", "with") and "[SLOT_" not in anc:
                    continue
                if _PASSIVE_PRED_PREFIX_RE.search(curr_q[: m.start("full")]):
                    continue
            role = m.group("role").strip()
            role_words = [w.lower() for w in role.split() if w.lower() not in ("and", "the")]
            if not role_words or any(w in _STOP_ROLE_TOKENS or w in _SCALAR_ATTR_NOUNS for w in role_words):
                continue
            if " in [SLOT_" in anc:
                anc = anc[: anc.find(" in [SLOT_")].strip()
            if _is_bare_wh(anc) or not _has_anchor(anc):
                continue
            span_start = m.start("full")
            span_end = m.start("anc") + len(anc)
            outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
            if _valid_outer(outer, slot_tok):
                return f"{_wh_prefix_for_head(role_words[-1])} the {role} {prep} {anc}?", outer

    # 5. Embedded Prep + Wh clause (including coordinated `, and where X is located`)
    for m in reversed(list(_PREP_WH_RE.finditer(curr_q))):
        body = re.sub(r",\s*(?:in|at|on|from|to|with|by)$", "", m.group("body").strip()).strip()
        wh = m.group("wh")
        if wh.lower() == "who" and " in the " in body:
            idx_in = body.find(" in the ")
            if _has_anchor(body[:idx_in]):
                body = body[:idx_in]
        if not _has_anchor(body) or re.search(r"\b(who|which|that|where|whose)\b", body) or _contains_unpeeled_inner_hop(body):
            continue
        span_start = m.start("full")
        span_end = m.start("body") + len(body)
        outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
        if _valid_outer(outer, slot_tok):
            return f"{wh.capitalize()} {body}?", outer

    # 6. Atomic Relative Clause (including `in which`, `from whom`, `after which`)
    rel_matches = []
    for pos in range(len(curr_q)):
        m = _REL_CLAUSE_RE.match(curr_q, pos)
        if m and (pos == 0 or not curr_q[pos - 1].isalnum()):
            rel_matches.append(m)

    for m in reversed(rel_matches):
        full_txt = m.group("full").strip()
        if not full_txt.lower().startswith(("the ", "a ", "an ", "people ", "men ", "women ", "countries ", "cities ", "states ")):
            continue
        head = m.group("head").strip()
        if head.lower() in ("the", "a", "an") or any(w.lower() in _STOP_ROLE_TOKENS for w in head.split()):
            continue
        if head.lower().startswith(("the ", "a ", "an ")):
            head = head.split(" ", 1)[1].strip()
        rel = m.group("rel").strip()
        body = m.group("body").strip()

        if not body.startswith(","):
            cm = _COMMA_PRED_RE.match(body)
            if cm and _has_anchor(cm.group("inner")) and len(cm.group("inner").split()) >= 2:
                body = cm.group("inner").strip()
        pm = _PASSIVE_PARTICIPLE_TAIL_RE.match(body)
        if pm and _has_anchor(pm.group("inner")):
            body = pm.group("inner").strip()
        om = _OUTER_VERB_AFTER_SLOT_RE.match(body)
        if om and _has_anchor(om.group("inner"), allow_descriptive=True):
            body = om.group("inner").strip()
        im = _INTRANS_REL_TAIL_RE.match(body)
        if im and _has_anchor(im.group("inner"), allow_descriptive=True):
            body = im.group("inner").strip()
        aux_m = _TRAILING_OUTER_AUX_RE.match(body)
        if (
            aux_m
            and not body.lower().endswith(("is located", "was located", "are located", "were located"))
            and _has_anchor(aux_m.group("inner"), allow_descriptive=True)
        ):
            body = aux_m.group("inner").strip()

        if re.search(rf"\b(?:the|a|an)\s+[a-z]+(?:\s+[a-z]+){{0,2}}\s+{_REL_PRON_PAT}\b", body):
            continue
        if _contains_unpeeled_inner_hop(body):
            continue
        if not _has_anchor(body, allow_descriptive=True):
            continue

        span_start = m.start("full")
        span_end = m.start("body") + len(body)
        outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
        if _valid_outer(outer, slot_tok):
            prefix_det = "" if head.split()[0].lower() in ("people", "men", "women", "countries", "cities", "states") else "the "
            return f"{_wh_prefix_for_head(head)} {prefix_det}{head} {rel} {body}?", outer

    return None


def build_dag_plan_v32(question: str, regime: Optional[str] = None, max_nodes: int = 5) -> DAGPlanV32:
    """Decompose a multi-hop question into an ordered multi-root DAG of atomic subqueries."""
    clean_question = question.strip()
    question_lower = clean_question.lower()
    has_comparison_cue = any(cue in question_lower for cue in MacroContextClusterer.COMP_CUES)

    # 1. Explicit dual-branch bridge comparisons ("Which film has the director born earlier, X or Y?")
    if has_comparison_cue:
        found_role = next((role for role in _BC_ROLES if role in question_lower), None)
        pair_match = _BC_OR_PAIR_RE.search(clean_question) or _BC_BOTH_AND_RE.search(clean_question)
        if found_role and pair_match:
            entity_a = pair_match.group("e1").strip(" ,?\"'")
            entity_b = pair_match.group("e2").strip(" ,?\"'")
            if "born" in question_lower or "older" in question_lower or "younger" in question_lower:
                attribute_hint = "when was born date of birth"
            elif "died" in question_lower:
                attribute_hint = "when died date of death"
            elif "country" in question_lower or "nationality" in question_lower:
                attribute_hint = "what nationality country from"
            else:
                attribute_hint = "biography"
            branch_a_query = f"Who is the {found_role} of {entity_a}?"
            branch_b_query = f"Who is the {found_role} of {entity_b}?"
            dual_nodes = [
                DAGSubGoal(1, branch_a_query, [], layer=1),
                DAGSubGoal(2, branch_b_query, [], layer=1),
                DAGSubGoal(3, clean_question, [1, 2], layer=2),
            ]
            return DAGPlanV32(
                is_decomposed=True,
                is_dual_branch_comp=True,
                nodes=dual_nodes,
                num_layers=2,
                dual_c1_queries=[branch_a_query, branch_b_query],
                dual_entities=(entity_a, entity_b),
                dual_role=found_role,
                dual_attr_hint=attribute_hint,
            )

    # 2. Direct single-step surface entity comparisons ("Are X and Y both...")
    if _ZERO_HOP_DIRECT_COMP_RE.match(clean_question):
        return DAGPlanV32(
            is_decomposed=False,
            is_dual_branch_comp=False,
            nodes=[DAGSubGoal(1, clean_question, [], layer=1)],
            num_layers=1,
            is_direct_comp=True,
        )

    # 3. Innermost-first peeling into sequential or multi-root DAG subqueries
    normalized_question = _normalize_multisents(clean_question)
    remaining_outer = normalized_question.rstrip("?").strip()
    peeled_steps: List[Tuple[int, str]] = []
    for slot_idx in range(1, max_nodes):
        peeled = peel_one_atomic_v32(remaining_outer, slot_idx)
        if peeled is None:
            break
        sub_query, outer_template = peeled
        peeled_steps.append((slot_idx, sub_query))
        remaining_outer = outer_template
    final_slot_id = len(peeled_steps) + 1
    peeled_steps.append((final_slot_id, remaining_outer + "?"))

    # If no nested hops peeled, infer cycle budget directly from unpeeled question complexity
    if len(peeled_steps) == 1:
        num_rel_clauses = sum(
            question_lower.count(marker) for marker in (" who ", " where ", " which ", " whose ", " that ", " whom ")
        )
        is_deep_fallback = num_rel_clauses >= 2 or len(question_lower.split()) >= 17
        return DAGPlanV32(
            is_decomposed=False,
            is_dual_branch_comp=False,
            nodes=[DAGSubGoal(1, clean_question, [], layer=1)],
            num_layers=1,
            is_direct_comp=(has_comparison_cue and not is_deep_fallback),
            is_deep_fallback=is_deep_fallback,
        )

    nodes: List[DAGSubGoal] = []
    slot_to_layer: Dict[int, int] = {}
    for slot_id, template in peeled_steps:
        dependencies = sorted({int(match.group(1)) for match in _SLOT_FIND_RE.finditer(template) if int(match.group(1)) < slot_id})
        layer = 1 if not dependencies else (1 + max(slot_to_layer[dep] for dep in dependencies))
        slot_to_layer[slot_id] = layer
        nodes.append(DAGSubGoal(slot_id=slot_id, template=template, depends_on=dependencies, layer=layer))

    num_layers = max((node.layer for node in nodes), default=1)
    return DAGPlanV32(is_decomposed=True, is_dual_branch_comp=False, nodes=nodes, num_layers=num_layers)


def instantiate_dag_template(template: str, bindings: Dict[int, Tuple[str, Optional[str]]], use_secondary: bool = False) -> Optional[str]:
    """Substitute bound `[SLOT_k]` placeholders; return None if any required slot is unbound."""
    resolved = template
    for match in _SLOT_FIND_RE.finditer(template):
        slot_num = int(match.group(1))
        if slot_num not in bindings:
            return None
        primary_answer, secondary_answer = bindings[slot_num]
        chosen_answer = secondary_answer if (use_secondary and secondary_answer) else primary_answer
        resolved = resolved.replace(f"[SLOT_{slot_num}]", chosen_answer)
    return re.sub(r"\s+", " ", resolved).strip()
