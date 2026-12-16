"""
Zero-LLM Syntactic Query-to-DAG Decomposer for Multi-Hop RAG.

Compiles a natural-language question Q into a Directed Acyclic Graph (SubqueryDAG)
of atomic subquery templates with explicit symbolic variable placeholders ([#1], [#2], ...)
using ONLY the spaCy Dependency Parser (en_core_web_trf / en_core_sci_scibert) already
loaded in LinearRAG—requiring 0 LLM tokens and <1 ms overhead per query.

Supported Compositional Linguistic Operators:
  1. Distributive Bridge-Comparison (Diamond DAG): Coordinated entities sharing a bridge role.
  2. Parallel Entity Comparison (V-DAG): Coordinated entities under a shared attribute predicate.
  3. Compositional Lexical Unfolding: Compound kinship/relational nouns (e.g., paternal grandfather -> father o father).
  4. Recursive Bottom-Up Subtree Reduction:
     - Possessive chains (poss: "Lothair II's mother")
     - Nested relational prepositional phrases (prep+pobj: "the birthplace of the performer of X")
     - Relative & participial clauses (relcl/acl: "the person who ...", "the city where ... died")
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import re
from typing import Dict, List, Optional, Tuple


# Closed-class English compositional kinship morphology (standard lexical semantics)
COMPOSITIONAL_KINSHIP_UNFOLD: Dict[str, Tuple[str, str]] = {
    "paternal grandfather": ("father", "father"),
    "paternal grandmother": ("father", "mother"),
    "maternal grandfather": ("mother", "father"),
    "maternal grandmother": ("mother", "mother"),
    "father-in-law": ("spouse", "father"),
    "father - in - law": ("spouse", "father"),
    "mother-in-law": ("spouse", "mother"),
    "mother - in - law": ("spouse", "mother"),
    "son-in-law": ("child", "spouse"),
    "daughter-in-law": ("child", "spouse"),
    "brother-in-law": ("spouse", "sibling"),
    "sister-in-law": ("spouse", "sibling"),
    "stepmother": ("father", "spouse"),
    "stepfather": ("mother", "spouse"),
    "grandson": ("child", "son"),
    "granddaughter": ("child", "daughter"),
    "grandchild": ("child", "child"),
}

# Common relational role head nouns that project an entity to another entity across hops
RELATIONAL_ROLE_HEADS = {
    "mother", "father", "parent", "parents", "spouse", "wife", "husband", "child", "son", "daughter",
    "brother", "sister", "sibling", "uncle", "aunt", "cousin", "grandfather", "grandmother",
    "director", "performer", "singer", "composer", "producer", "writer", "author", "creator",
    "founder", "owner", "publisher", "developer", "designer", "inventor", "discoverer", "architect",
    "manufacturer", "distributor", "operator", "leader", "president", "ruler", "king", "queen",
    "emperor", "governor", "mayor", "ceo", "chairman", "coach", "manager", "captain", "star", "stars",
    "cast", "actor", "actress", "character", "protagonist", "detective",
    "birthplace", "hometown", "capital", "headquarters", "location", "country", "city", "state",
    "province", "county", "region", "continent", "river", "mountain", "island", "sea", "ocean",
    "employer", "alma", "university", "college", "school", "institution", "team", "club", "band",
    "label", "studio", "network", "channel", "company", "organization", "party", "dynasty", "house",
    "predecessor", "successor", "winner", "champion", "recipient", "award", "film", "movie", "song",
    "album", "book", "novel", "series", "show", "play", "opera", "painting", "battle", "war", "treaty",
    "person", "man", "woman", "people", "place", "area", "body", "group",
}

ENTITY_CLASS_PREFIXES = {
    "film", "films", "movie", "movies", "song", "songs", "album", "albums",
    "book", "books", "novel", "novels", "series", "band", "singer", "actor",
    "director", "city", "country", "village", "town", "king", "queen", "prince",
    "emperor", "duke", "count", "opera", "play", "game", "magazine", "newspaper",
}

WH_WORDS = {"what", "who", "whom", "whose", "which", "where", "when", "why", "how"}
COPULA_AUX = {"is", "are", "was", "were", "be", "been", "did", "do", "does", "has", "have", "had", "can", "could", "would", "will"}
SKIP_NER_LABELS = {"ORDINAL", "CARDINAL", "QUANTITY", "PERCENT", "MONEY", "TIME"}

# Multi-word functional attribute heads ("place of birth of X" is 1 attribute hop, not 2!)
NON_ENTITY_ATTRIBUTE_NOUNS = {
    "birth", "death", "origin", "citizenship", "release", "publication", "creation",
    "construction", "completion", "abolition", "extinction", "independence", "start", "end",
}

SURROGATE_MAP = {1: "EntityAlpha", 2: "EntityBeta", 3: "EntityGamma", 4: "EntityDelta"}
REVERSE_SURROGATE = {v: f"[#{k}]" for k, v in SURROGATE_MAP.items()}


@dataclass
class SubqueryNode:
    id: str
    template: str
    operator: str
    depends_on: List[str] = field(default_factory=list)
    branch_id: int = 0
    seed_entities: List[str] = field(default_factory=list)
    target_relation: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SubqueryDAG:
    original_question: str
    dag_type: str  # single_hop | chain | parallel_comparison | diamond_bridge_comparison
    nodes: List[SubqueryNode]
    num_branches: int = 1

    def validate_acyclic(self) -> bool:
        seen = set()
        for node in self.nodes:
            for dep in node.depends_on:
                if dep not in seen:
                    return False
            seen.add(node.id)
        return True

    def topological_layers(self) -> List[List[SubqueryNode]]:
        """Group subquery nodes into parallel execution waves (level-by-level DAG)."""
        node_depth: Dict[str, int] = {}
        layers: Dict[int, List[SubqueryNode]] = {}
        for node in self.nodes:
            depth = 0 if not node.depends_on else 1 + max(node_depth[d] for d in node.depends_on)
            node_depth[node.id] = depth
            layers.setdefault(depth, []).append(node)
        return [layers[d] for d in sorted(layers.keys())]

    def instantiate(self, node_id: str, bindings: Dict[str, str]) -> str:
        """Substitute grounded entity names (e.g. {'#1': 'Ermengarde of Tours'}) into a subquery template."""
        target = next(n for n in self.nodes if n.id == node_id)
        rendered = target.template
        for var_id, entity_name in bindings.items():
            rendered = rendered.replace(f"[{var_id}]", entity_name).replace(var_id, entity_name)
        return re.sub(r"\s+", " ", rendered).strip()

    def to_dict(self) -> dict:
        return {
            "original_question": self.original_question,
            "dag_type": self.dag_type,
            "num_nodes": len(self.nodes),
            "num_layers": len(self.topological_layers()),
            "num_branches": self.num_branches,
            "is_valid_dag": self.validate_acyclic(),
            "nodes": [n.to_dict() for n in self.nodes],
        }


class SyntacticDAGDecomposer:
    """
    Zero-LLM Syntactic Dependency-to-DAG Compiler.
    Reuses an existing spaCy Language pipeline (en_core_web_trf / en_core_sci_scibert).
    """

    VAR_PATTERN = re.compile(r"\[#\d+\]")

    def __init__(self, spacy_nlp, max_hops: int = 4):
        self.nlp = spacy_nlp
        self.max_hops = max_hops

    def decompose(self, question: str) -> SubqueryDAG:
        q_clean = re.sub(r"\s+", " ", question.strip())
        if not q_clean:
            return SubqueryDAG(question, "single_hop", [SubqueryNode("#1", question, "atomic")], 1)

        doc = self.nlp(q_clean)
        all_seeds = self._extract_anchor_entities(doc, q_clean)

        # 1. Check Parallel Comparison & Bridge-Comparison structures first
        comp_dag = self._try_comparison_decomposition(doc, q_clean, all_seeds)
        if comp_dag is not None and comp_dag.validate_acyclic():
            return comp_dag

        # 2. Check Compositional Lexical Unfolding (e.g., paternal grandfather -> father -> father)
        lex_dag = self._try_lexical_kinship_unfold(doc, q_clean, all_seeds)
        if lex_dag is not None and lex_dag.validate_acyclic():
            return lex_dag

        # 3. Recursive Bottom-Up Dependency Subtree Reduction (poss / relcl / nested prep)
        chain_dag = self._recursive_chain_decomposition(q_clean, all_seeds)
        if chain_dag is not None and len(chain_dag.nodes) > 1 and chain_dag.validate_acyclic():
            return chain_dag

        # 4. Graceful Fallback: Atomic Single-Hop Node
        return SubqueryDAG(
            original_question=q_clean,
            dag_type="single_hop",
            nodes=[
                SubqueryNode(
                    id="#1",
                    template=q_clean,
                    operator="atomic",
                    depends_on=[],
                    branch_id=0,
                    seed_entities=all_seeds,
                    target_relation=self._extract_root_predicate(doc),
                )
            ],
            num_branches=1,
        )

    def batch_decompose(self, questions: List[str], batch_size: int = 64) -> List[SubqueryDAG]:
        cleaned = [re.sub(r"\s+", " ", q.strip()) for q in questions]
        docs = list(self.nlp.pipe(cleaned, batch_size=batch_size))
        results = []
        for q_clean, doc in zip(cleaned, docs):
            all_seeds = self._extract_anchor_entities(doc, q_clean)
            comp_dag = self._try_comparison_decomposition(doc, q_clean, all_seeds)
            if comp_dag is not None and comp_dag.validate_acyclic():
                results.append(comp_dag)
                continue
            lex_dag = self._try_lexical_kinship_unfold(doc, q_clean, all_seeds)
            if lex_dag is not None and lex_dag.validate_acyclic():
                results.append(lex_dag)
                continue
            chain_dag = self._recursive_chain_decomposition(q_clean, all_seeds, initial_doc=doc)
            if chain_dag is not None and len(chain_dag.nodes) > 1 and chain_dag.validate_acyclic():
                results.append(chain_dag)
                continue
            results.append(
                SubqueryDAG(
                    original_question=q_clean,
                    dag_type="single_hop",
                    nodes=[
                        SubqueryNode(
                            id="#1",
                            template=q_clean,
                            operator="atomic",
                            depends_on=[],
                            branch_id=0,
                            seed_entities=all_seeds,
                            target_relation=self._extract_root_predicate(doc),
                        )
                    ],
                    num_branches=1,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Entity Anchor Extraction (SpaCy NER + Quoted Titles + Title-Case Works)
    # ------------------------------------------------------------------
    def _extract_anchor_entities(self, doc, text: str) -> List[str]:
        anchors: List[str] = []
        seen = set()

        def add_ent(s: str):
            s_clean = re.sub(r"(?:'s|’s)$", "", s.strip(" \"'?,.;:()[]")).strip()
            if not s_clean or len(s_clean) < 1:
                return
            low = s_clean.lower()
            if low in WH_WORDS or low in COPULA_AUX or self.VAR_PATTERN.fullmatch(s_clean):
                return
            if low not in seen:
                seen.add(low)
                anchors.append(s_clean)

        # 1. Standard SpaCy NER (excluding pure numbers/ordinals; keeping DATE only if non-year or needed)
        for ent in doc.ents:
            if ent.label_ in SKIP_NER_LABELS:
                continue
            if ent.label_ == "DATE" and re.fullmatch(r"\d{3,4}s?", ent.text.strip()):
                continue
            add_ent(ent.text)

        # 2. Quoted titles: e.g. "The Adventure of the Seven Clocks"
        for m in re.finditer(r'"([^"]{2,80})"', text):
            add_ent(m.group(1))

        # 3. Appositive titles after class nouns: e.g. "song Changed It", "film Blood Street", "performer of III"
        pattern = re.compile(
            r"\b(?:film|movie|song|album|book|novel|series|show|opera|play|band|of)\s+([A-Z0-9][\w'’\-]*(?:\s+(?:[A-Z0-9][\w'’\-]*|of|the|and|in|on|to|a|an|for))*)"
        )
        for m in pattern.finditer(text):
            cand = m.group(1).strip(" ?,.;:")
            if cand and cand.lower() not in RELATIONAL_ROLE_HEADS:
                add_ent(cand)

        # 4. Contiguous PROPN spans missed by NER (e.g. "Lothair Ii", "Marufabad")
        i = 0
        while i < len(doc):
            if doc[i].pos_ == "PROPN" and doc[i].text.lower() not in WH_WORDS:
                j = i + 1
                while j < len(doc) and (doc[j].pos_ in {"PROPN", "NUM"} or doc[j].text in {"-", "'", "’"}):
                    j += 1
                span_txt = doc[i:j].text
                add_ent(span_txt)
                i = j
            else:
                i += 1

        return anchors

    # ------------------------------------------------------------------
    # Operator 1 & 2: Comparison (V-DAG) and Bridge-Comparison (Diamond DAG)
    # ------------------------------------------------------------------
    def _try_comparison_decomposition(self, doc, q_clean: str, all_seeds: List[str]) -> Optional[SubqueryDAG]:
        pair = self._detect_coordinated_entity_pair(q_clean, all_seeds)
        if pair is None:
            return None
        ent_a, ent_b, shared_shell = pair

        # Detect if there is an intermediate bridge role noun (e.g., "director", "creator", "mother", "founder")
        bridge_role = self._detect_shared_bridge_role(doc, shared_shell, ent_a, ent_b)
        attr_pred = self._extract_comparison_attribute(doc, shared_shell, bridge_role)

        if bridge_role:
            # 4-hop Diamond DAG: (#1: role of A, #2: role of B) -> (#3: attr of #1, #4: attr of #2) -> #5: compare
            n1 = SubqueryNode(
                id="#1",
                template=f"{bridge_role} of {ent_a}",
                operator="bridge_branch",
                depends_on=[],
                branch_id=1,
                seed_entities=[ent_a],
                target_relation=bridge_role,
            )
            n2 = SubqueryNode(
                id="#2",
                template=f"{bridge_role} of {ent_b}",
                operator="bridge_branch",
                depends_on=[],
                branch_id=2,
                seed_entities=[ent_b],
                target_relation=bridge_role,
            )
            n3 = SubqueryNode(
                id="#3",
                template=f"{attr_pred} of [#1]",
                operator="attribute_hop",
                depends_on=["#1"],
                branch_id=1,
                seed_entities=[],
                target_relation=attr_pred,
            )
            n4 = SubqueryNode(
                id="#4",
                template=f"{attr_pred} of [#2]",
                operator="attribute_hop",
                depends_on=["#2"],
                branch_id=2,
                seed_entities=[],
                target_relation=attr_pred,
            )
            n5 = SubqueryNode(
                id="#5",
                template=f"Compare [#3] and [#4]: {q_clean}",
                operator="comparison_merge",
                depends_on=["#3", "#4"],
                branch_id=0,
                seed_entities=[],
                target_relation="compare",
            )
            return SubqueryDAG(
                original_question=q_clean,
                dag_type="diamond_bridge_comparison",
                nodes=[n1, n2, n3, n4, n5],
                num_branches=2,
            )

        # Direct 2-branch V-DAG Comparison: (#1: attr of A, #2: attr of B) -> #3: compare
        n1 = SubqueryNode(
            id="#1",
            template=f"{attr_pred} of {ent_a}",
            operator="parallel_branch",
            depends_on=[],
            branch_id=1,
            seed_entities=[ent_a],
            target_relation=attr_pred,
        )
        n2 = SubqueryNode(
            id="#2",
            template=f"{attr_pred} of {ent_b}",
            operator="parallel_branch",
            depends_on=[],
            branch_id=2,
            seed_entities=[ent_b],
            target_relation=attr_pred,
        )
        n3 = SubqueryNode(
            id="#3",
            template=f"Compare [#1] and [#2]: {q_clean}",
            operator="comparison_merge",
            depends_on=["#1", "#2"],
            branch_id=0,
            seed_entities=[],
            target_relation="compare",
        )
        return SubqueryDAG(
            original_question=q_clean,
            dag_type="parallel_comparison",
            nodes=[n1, n2, n3],
            num_branches=2,
        )

    def _detect_coordinated_entity_pair(self, q_clean: str, all_seeds: List[str]) -> Optional[Tuple[str, str, str]]:
        def valid_pair(a: str, b: str) -> bool:
            if not a or not b or len(a.split()) > 10 or len(b.split()) > 10:
                return False
            # Reject if an entity span accidentally swallowed a wh-word (e.g. "Kirkby Stephen via what")
            a_toks = set(re.findall(r"[a-z]+", a.lower()))
            b_toks = set(re.findall(r"[a-z]+", b.lower()))
            return not (a_toks & WH_WORDS) and not (b_toks & WH_WORDS)

        # Pattern A: Trailing ", X or Y?" (e.g. "Which film has the director who is older, A or B?")
        m_trail = re.search(r",\s*([^,?]+?)\s+or\s+([^?]+?)\??$", q_clean, flags=re.IGNORECASE)
        if m_trail:
            ea, eb = m_trail.group(1).strip(" \"',"), m_trail.group(2).strip(" \"',")
            shell = q_clean[: m_trail.start()].strip()
            if valid_pair(ea, eb):
                return ea, eb, shell

        # Pattern B: Comparative "out of X and Y" or leading "(In) between X and Y[,] which/who..."
        m_out = re.search(r"\bout of\s+([^,?]+?)\s+and\s+([^?]+?)\??$", q_clean, flags=re.IGNORECASE)
        if m_out:
            ea, eb = m_out.group(1).strip(" \"',"), m_out.group(2).strip(" \"',")
            shell = (q_clean[: m_out.start()] + " " + q_clean[m_out.end() :]).strip()
            if valid_pair(ea, eb):
                return ea, eb, shell

        m_bet = re.search(
            r"^(?:In\s+)?between\s+([^,?]+?)\s+and\s+([^,?]+?)[,\s]+((?:which|who|what).+?)\??$",
            q_clean,
            flags=re.IGNORECASE,
        )
        if m_bet:
            ea, eb, shell = m_bet.group(1).strip(" \"',"), m_bet.group(2).strip(" \"',"), m_bet.group(3).strip()
            if valid_pair(ea, eb):
                return ea, eb, shell

        # Pattern C: Yes/No or comparative with "both [role of]? [class]?[,] X and Y[,]"
        m_both = re.search(
            r"^(?:Are|Were|Do|Did|Have|Has|Is|Was)\s+(?:both\s+(?:(?:directors|performers|authors|creators|founders|mothers|fathers)\s+of\s+)?)?(?:(?:films|movies|songs|books|albums|cities|countries|people|men|women),?\s*)?([A-Z0-9\"'][^?]+?)\s+and\s+([A-Z0-9\"'][^?,]+?),?\s+(?:both\s+|have\s+|from\s+|in\s+|located\s+|born\s+|directed\s+|written\s+|performed\s+|created\s+)(.+?)\??$",
            q_clean,
        )
        if m_both:
            ea, eb = m_both.group(1).strip(" \"',"), m_both.group(2).strip(" \"',")
            # Preserve prefix before entities too so shared bridge roles ("both directors of films") are kept!
            prefix = q_clean[: m_both.start(1)]
            shell = f"{prefix} {m_both.group(3)}".strip()
            if valid_pair(ea, eb):
                return ea, eb, shell

        return None

    def _detect_shared_bridge_role(self, doc, shell: str, ent_a: str, ent_b: str) -> str:
        shell_low = shell.lower()
        # Explicit bridge role patterns in comparison questions: "director who is", "whose director", "have the directors"
        bridge_candidates = [
            "director", "directors", "performer", "composer", "producer", "writer", "author",
            "creator", "founder", "mother", "father", "spouse", "wife", "husband", "leader", "president", "ceo"
        ]
        for role in bridge_candidates:
            if re.search(rf"\b{role}\b", shell_low):
                return role.rstrip("s") if role == "directors" else role
        return ""

    def _extract_comparison_attribute(self, doc, shell: str, bridge_role: str) -> str:
        s_low = shell.lower()
        if any(w in s_low for w in ("older", "younger", "born first", "born earlier", "born later", "age")):
            return "date of birth"
        if any(w in s_low for w in ("died first", "died earlier", "lived longer")):
            return "date of death"
        if any(w in s_low for w in ("released first", "published first", "came out first", "created first")):
            return "publication or release date"
        if "nationality" in s_low or "same country" in s_low or "country" in s_low:
            return "country or nationality"
        if "same city" in s_low or "city" in s_low:
            return "city or location"
        if "genre" in s_low:
            return "genre"
        return self._extract_root_predicate(doc) or "key attribute"

    # ------------------------------------------------------------------
    # Operator 3: Compositional Lexical Kinship Unfolding (Inference 2-hop)
    # ------------------------------------------------------------------
    def _try_lexical_kinship_unfold(self, doc, q_clean: str, all_seeds: List[str]) -> Optional[SubqueryDAG]:
        q_low = q_clean.lower()
        for compound_term, (hop1_rel, hop2_rel) in COMPOSITIONAL_KINSHIP_UNFOLD.items():
            if compound_term in q_low and all_seeds:
                anchor = all_seeds[0]
                n1 = SubqueryNode(
                    id="#1",
                    template=f"{anchor}'s {hop1_rel}",
                    operator="lexical_unfold",
                    depends_on=[],
                    branch_id=0,
                    seed_entities=[anchor],
                    target_relation=hop1_rel,
                )
                # Replace the compound kinship NP with [#1]'s hop2_rel in the outer question
                n2 = SubqueryNode(
                    id="#2",
                    template=f"Who is [#1]'s {hop2_rel}?",
                    operator="lexical_unfold",
                    depends_on=["#1"],
                    branch_id=0,
                    seed_entities=[],
                    target_relation=hop2_rel,
                )
                return SubqueryDAG(
                    original_question=q_clean,
                    dag_type="chain",
                    nodes=[n1, n2],
                    num_branches=1,
                )
        return None

    # ------------------------------------------------------------------
    # Operator 4: Recursive Bottom-Up Dependency Subtree Reduction
    # ------------------------------------------------------------------
    def _to_parseable(self, text: str) -> str:
        out = text
        for k, sur in SURROGATE_MAP.items():
            out = out.replace(f"[#{k}]", sur)
        return out

    def _from_parseable(self, text: str) -> str:
        out = text
        for sur, var in REVERSE_SURROGATE.items():
            out = out.replace(sur, var)
        return out

    def _recursive_chain_decomposition(
        self, q_clean: str, initial_seeds: List[str], initial_doc=None
    ) -> Optional[SubqueryDAG]:
        nodes: List[SubqueryNode] = []
        current_q = q_clean

        for step in range(1, self.max_hops):
            parse_str = self._to_parseable(current_q)
            doc = initial_doc if (step == 1 and initial_doc is not None) else self.nlp(parse_str)
            candidate = self._find_deepest_bridge_constituent(doc, parse_str)
            if candidate is None:
                break

            start_char, end_char, sub_parse_text, op_name, rel_head = candidate
            sub_text = self._from_parseable(sub_parse_text)
            var_id = f"#{step}"
            sur_tok = SURROGATE_MAP.get(step, f"EntityVar{step}")
            next_parse = (parse_str[:start_char] + sur_tok + parse_str[end_char:]).strip()
            next_q = self._from_parseable(re.sub(r"\s+", " ", next_parse))

            # Stopping Guardrail: Never emit a split if the remaining outer shell is a vacuous copula ("What is [#1]?")
            if self._is_vacuous_shell(next_q, var_id):
                break

            deps = [f"#{m}" for m in re.findall(r"\[#(\d+)\]", sub_text)]
            step_seeds = [s for s in initial_seeds if s.lower() in sub_text.lower()] if not deps else []

            nodes.append(
                SubqueryNode(
                    id=var_id,
                    template=sub_text,
                    operator=op_name,
                    depends_on=deps,
                    branch_id=0,
                    seed_entities=step_seeds,
                    target_relation=rel_head,
                )
            )
            current_q = next_q

        if not nodes:
            return None

        root_id = f"#{len(nodes) + 1}"
        root_deps = [f"#{m}" for m in re.findall(r"\[#(\d+)\]", current_q)]
        if not root_deps:
            root_deps = [nodes[-1].id]
        root_seeds = [s for s in initial_seeds if s.lower() in current_q.lower()]
        root_doc = self.nlp(self._to_parseable(current_q))

        nodes.append(
            SubqueryNode(
                id=root_id,
                template=current_q,
                operator="root_projection",
                depends_on=root_deps,
                branch_id=0,
                seed_entities=root_seeds,
                target_relation=self._extract_root_predicate(root_doc),
            )
        )

        return SubqueryDAG(
            original_question=q_clean,
            dag_type="chain",
            nodes=nodes,
            num_branches=1,
        )

    def _find_deepest_bridge_constituent(self, doc, text: str) -> Optional[Tuple[int, int, str, str, str]]:
        """
        Locate the most deeply nested syntactic NP constituent that resolves an intermediate entity:
          (a) Possessive NP: e.g. "Lothair II's mother", "Crucifixion's creator"
          (b) Relational Prepositional NP: e.g. "the performer of song Changed It", "the birthplace of [#1]"
          (c) Relative / Participial Clause NP: e.g. "the person who ...", "the city where [#1] died"
        """
        candidates: List[Tuple[int, int, int, str, str, str]] = []  # (depth, -span_len, start, end_str, op, head)

        def token_depth(tok) -> int:
            d = 0
            cur = tok
            visited = set()
            while cur.head != cur and cur.i not in visited:
                visited.add(cur.i)
                cur = cur.head
                d += 1
            return d

        def has_anchor_or_var(span_str: str, span_tokens) -> bool:
            if self.VAR_PATTERN.search(span_str) or any(sur in span_str for sur in REVERSE_SURROGATE):
                return True
            if '"' in span_str:
                return True
            for t in span_tokens:
                if t.ent_type_ and t.ent_type_ not in SKIP_NER_LABELS:
                    return True
                if t.pos_ == "PROPN" and t.text.lower() not in WH_WORDS:
                    return True
            return False

        for tok in doc:
            if tok.pos_ not in {"NOUN", "PROPN"} or tok.text.lower() in WH_WORDS:
                continue
            # Skip if this token itself is part of a Proper Noun entity modifier rather than a relational head
            if tok.pos_ == "PROPN" and tok.text.lower() not in RELATIONAL_ROLE_HEADS:
                continue

            # Case A: Possessive modifier (`poss`) attached to relational head `tok` (e.g., "Lothair II's mother")
            poss_children = [c for c in tok.children if c.dep_ == "poss" and c.pos_ != "PRON" and c.text.lower() != "whose"]
            if poss_children:
                left_idx = min(t.i for t in tok.subtree)
                # Right boundary stops at `tok` (plus compounds/adjectives, excluding outer clauses if any)
                right_idx = tok.i
                span = doc[left_idx : right_idx + 1]
                span_str = text[span.start_char : span.end_char].strip()
                if has_anchor_or_var(span_str, span) and len(span_str.split()) >= 2:
                    candidates.append(
                        (token_depth(tok) + 2, -len(span), span.start_char, span.end_char, "bridge_poss", tok.lemma_)
                    )

            # Case B: Relative or Participial Clause (`relcl` / `acl`) headed by `tok` (e.g., "the person who ...", "the city where [#1] died")
            rel_children = [c for c in tok.children if c.dep_ in {"relcl", "acl"}]
            if rel_children and tok.text.lower() not in WH_WORDS:
                sub_tokens = list(tok.subtree)
                left_idx, right_idx = min(t.i for t in sub_tokens), max(t.i for t in sub_tokens)
                span = doc[left_idx : right_idx + 1]
                span_str = text[span.start_char : span.end_char].strip(" ,?")
                end_char = span.start_char + len(span_str)
                if has_anchor_or_var(span_str, span) and 3 <= len(span_str.split()) <= 22:
                    # Prefer resolving inner poss/prep inside the relcl BEFORE collapsing the whole relcl!
                    candidates.append(
                        (token_depth(tok), -len(span), span.start_char, end_char, "bridge_relcl", tok.lemma_)
                    )

            # Case C: Relational Prepositional Phrase (`tok` + `of/by/in/from/for/with/after` + `pobj` anchor)
            if tok.lemma_.lower() in NON_ENTITY_ATTRIBUTE_NOUNS:
                continue
            if tok.lemma_.lower() in RELATIONAL_ROLE_HEADS or tok.pos_ == "NOUN":
                prep_children = [
                    c for c in tok.children
                    if c.dep_ == "prep" and c.text.lower() in {"of", "by", "from", "in", "with", "after", "for"}
                ]
                for prep in prep_children:
                    pobjs = [gc for gc in prep.children if gc.dep_ == "pobj"]
                    if not pobjs:
                        continue
                    pobj = pobjs[0]
                    pobj_sub = list(pobj.subtree)
                    # Do NOT collapse `tok` yet if `pobj` itself heads another nested relational `of/by` or `relcl`!
                    has_nested_bridge = any(
                        (gc.dep_ in {"relcl", "poss"} or (gc.dep_ == "prep" and gc.text.lower() in {"of", "by", "from"}))
                        for gc in pobj.children
                    ) and (pobj.pos_ == "NOUN" and pobj.lemma_.lower() in RELATIONAL_ROLE_HEADS)
                    if has_nested_bridge:
                        continue

                    left_toks = [t for t in tok.lefts if t.dep_ in {"det", "amod", "compound", "nummod"}]
                    left_idx = min([tok.i] + [t.i for lt in left_toks for t in lt.subtree])
                    right_idx = max(t.i for t in pobj_sub)
                    span = doc[left_idx : right_idx + 1]
                    span_str = text[span.start_char : span.end_char].strip(" ,?")
                    end_char = span.start_char + len(span_str)
                    if has_anchor_or_var(span_str, span) and 3 <= len(span_str.split()) <= 16:
                        candidates.append(
                            (token_depth(tok) + 1, -len(span), span.start_char, end_char, "bridge_prep", tok.lemma_)
                        )

        # Explicit Surface Fallback for "the <role> of (film|song|book|album|movie) <Title>" when Title starts with a wh-word (e.g. "song When The Stars Go Blue")
        m_work = re.search(
            r"\b(the\s+[a-z]+\s+of\s+(?:film|movie|song|album|book|novel|series|show)\s+[A-Z][^?,]+?)(?=\?|$)",
            text,
        )
        if m_work and not candidates:
            s_c, e_c = m_work.start(1), m_work.end(1)
            role_m = re.match(r"the\s+([a-z]+)\s+of", m_work.group(1).lower())
            r_head = role_m.group(1) if role_m else "role"
            return s_c, e_c, text[s_c:e_c], "bridge_prep", r_head

        if not candidates:
            return None

        # Sort by highest syntactic depth first, then shortest span (innermost constituent first!)
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best = candidates[0]
        start_c, end_c, op_name, rel_head = best[2], best[3], best[4], best[5]
        return start_c, end_c, text[start_c:end_c], op_name, rel_head

    def _is_vacuous_shell(self, shell_text: str, var_id: str) -> bool:
        """
        Return True if replacing a constituent leaves only a trivial wh-copula wrapper
        like 'What is [#1]?', 'Who was [#1]?', or '[#1]?', preventing over-splitting 1-hop queries.
        """
        stripped = self._from_parseable(shell_text).replace(f"[{var_id}]", " ").lower()
        tokens = [t for t in re.findall(r"[a-z0-9#]+", stripped) if t not in {"the", "a", "an", "name", "title", "of", "in", "at", "by", "for", "to", "from"}]
        meaningful = [t for t in tokens if t not in WH_WORDS and t not in COPULA_AUX]
        return len(meaningful) == 0

    def _extract_root_predicate(self, doc) -> str:
        sur_lows = {s.lower() for s in REVERSE_SURROGATE}
        for tok in doc:
            if tok.dep_ == "ROOT":
                if tok.pos_ == "VERB" and tok.lemma_.lower() not in COPULA_AUX and tok.lemma_.lower() not in sur_lows:
                    return tok.lemma_.lower()
                attrs = [
                    c.text for c in tok.children
                    if c.dep_ in {"attr", "acomp", "nsubj"} and c.text.lower() not in WH_WORDS and c.text.lower() not in sur_lows
                ]
                if attrs:
                    return attrs[0].lower()
                return tok.lemma_.lower()
        return ""
