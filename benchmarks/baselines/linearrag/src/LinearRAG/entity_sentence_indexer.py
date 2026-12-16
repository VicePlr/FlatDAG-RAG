"""
Centering-Aware Zero-LLM Entity–Sentence Indexer for Relation-Free GraphRAG.

Addresses three structural indexing defects in baseline LinearRAG while preserving
strict O(N) linear time/space complexity and 0 LLM token consumption:

  1. Centering-Theory Anaphoric Linking (Grosz et al., 1995):
     Tracks local forward/backward-looking discourse centers (active PERSON vs.
     NON-PERSON grammatical subjects) across consecutive sentences within each
     passage, linking subject/possessive pronouns ("he", "she", "his", "her", "it",
     "its") and definite class anaphors ("the film", "the song", "the city") back
     to their antecedent topic entity. For example, in:
       s1: "Lothair II (835–) was the king of Lotharingia..."
       s2: "He was the second son of Emperor Lothair I and Ermengarde of Tours."
     `Lothair II` is explicitly linked to `s2`, recovering the severed mother bridge!

  2. Canonical Entity Normalization & Parenthetical Acronym Binding:
     Unifies case/determiner/possessive surface variants ("the Lothair II",
     "Lothair II's" -> "lothair ii"), recovers contiguous PROPN / quoted work titles
     missed by flat NER, and binds parenthetical aliases ("Basal cell carcinoma (BCC)").

  3. Specificity & Literal-Hub Separation:
     Separates genuine bridgeable entities (`is_bridgeable=True`) from bare temporal
     or numeric literals (`DATE`/`YEAR` like "835", `is_bridgeable=False`) and computes
     corpus-level Inverse Sentence Frequency (IDF) specificity weights `I(e)`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, asdict
import json
import math
import os
import re
from typing import Dict, List, Set, Tuple

from LinearRAG.embedding_store import EmbeddingStore


PERSON_PRONOUNS = {"he", "him", "his", "himself", "she", "her", "hers", "herself"}
NEUTER_PRONOUNS = {"it", "its", "itself"}
PLURAL_PRONOUNS = {"they", "them", "their", "theirs", "themselves"}
ALL_ANAPHORIC_PRONOUNS = PERSON_PRONOUNS | NEUTER_PRONOUNS | PLURAL_PRONOUNS

DEFINITE_WORK_ANAPHORS = (
    "the film", "the movie", "the song", "the album", "the book", "the novel",
    "the series", "the show", "the band", "the company", "the city", "the village",
    "the town", "the county", "the region", "the treaty", "the battle", "the act",
)

SKIP_LABELS = {"ORDINAL", "CARDINAL", "QUANTITY", "PERCENT", "MONEY", "TIME"}
LITERAL_ONLY_LABELS = {"DATE"}
PERSON_LABELS = {"PERSON"}
NONPERSON_ENTITY_LABELS = {
    "ORG", "GPE", "LOC", "FAC", "WORK_OF_ART", "PRODUCT", "EVENT", "LAW", "NORP", "LANGUAGE"
}

GENERIC_SINGLETON_STOP = {
    "he", "she", "it", "they", "we", "you", "i", "who", "whom", "whose", "which", "what",
    "where", "when", "why", "how", "this", "that", "these", "those", "one", "two", "three",
    "first", "second", "third", "man", "woman", "person", "people", "year", "years", "day",
    "days", "time", "part", "way", "king", "queen", "film", "movie", "song", "album", "book",
}


def canonicalize_entity_text(raw: str) -> str:
    """Normalize surface entity mention into a clean canonical lookup key."""
    s = raw.strip(" \t\n\r\"'“”‘’`.,;:!?()[]{}")
    # Strip trailing possessive
    s = re.sub(r"(?:'s|’s)$", "", s).strip()
    # Strip leading determiners for non-work entities while keeping clean lowercase form
    s_low = re.sub(r"\s+", " ", s.lower()).strip()
    # Unify spaced hyphens from tokenized corpora (e.g. "holstein - gottorp" -> "holstein-gottorp" normalized spacing)
    s_low = re.sub(r"\s*-\s*", "-", s_low)
    s_low = re.sub(r"^(?:the|a|an)\s+", "", s_low)
    return s_low.strip(" -_,.;:")


def is_bare_temporal_or_numeric(canon: str, ent_label: str = "") -> bool:
    """Identify bare years/dates/numbers (e.g. '835', '1998', '20 march 851') that should NOT act as bridge hubs."""
    if not canon:
        return True
    if ent_label in LITERAL_ONLY_LABELS:
        return True
    if re.fullmatch(r"c?\.\s*\d{2,4}s?|\d{1,4}(?:-\d{1,4})?s?", canon):
        return True
    # Full dates like "20 march 851" or "december 24, 1886"
    months = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    if re.fullmatch(rf"(?:\d{{1,2}}\s+)?{months}(?:\s+\d{{1,2}},?)?(?:\s+\d{{2,4}})?", canon):
        return True
    return False


@dataclass
class EntitySentenceLink:
    entity: str
    sentence: str
    passage_hash_id: str
    link_type: str  # explicit | anaphoric | acronym_alias
    dep_role: str   # subj | obj | poss | attr | anaphora | mention


class DiscourseEntitySentenceIndexer:
    """
    O(N) Zero-LLM Entity Extraction & Centering-Based Entity–Sentence Linker.
    """

    def __init__(
        self,
        spacy_nlp,
        embedding_model=None,
        working_dir: str = "./import",
        dataset_name: str = "default",
        batch_size: int = 128,
        max_anaphora_window: int = 6,
    ):
        self.nlp = spacy_nlp
        self.embedding_model = embedding_model
        self.working_dir = working_dir
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.max_anaphora_window = max_anaphora_window

        self.index_dir = os.path.join(self.working_dir, f"{self.dataset_name}_dag_index")
        os.makedirs(self.index_dir, exist_ok=True)
        self.cache_path = os.path.join(self.index_dir, "discourse_ner_links.json")

        # Core bipartite & metadata structures populated by build_index()
        self.entity_to_sentences: Dict[str, Set[str]] = defaultdict(set)
        self.sentence_to_entities: Dict[str, Set[str]] = defaultdict(set)
        self.sentence_to_bridge_entities: Dict[str, Set[str]] = defaultdict(set)
        self.sentence_to_passages: Dict[str, Set[str]] = defaultdict(set)
        self.passage_to_entities: Dict[str, Set[str]] = defaultdict(set)
        self.passage_entity_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.entity_is_bridgeable: Dict[str, bool] = {}
        self.entity_idf: Dict[str, float] = {}
        self.entity_alias_map: Dict[str, Set[str]] = defaultdict(set)
        self.link_stats: Dict[str, int] = defaultdict(int)

        if self.embedding_model is not None:
            self.passage_store = EmbeddingStore(
                self.embedding_model,
                db_filename=os.path.join(self.index_dir, "passage_embedding.parquet"),
                batch_size=self.batch_size,
                namespace="passage",
            )
            self.sentence_store = EmbeddingStore(
                self.embedding_model,
                db_filename=os.path.join(self.index_dir, "sentence_embedding.parquet"),
                batch_size=self.batch_size,
                namespace="sentence",
            )
            self.entity_store = EmbeddingStore(
                self.embedding_model,
                db_filename=os.path.join(self.index_dir, "entity_embedding.parquet"),
                batch_size=self.batch_size,
                namespace="entity",
            )
        else:
            self.passage_store = None
            self.sentence_store = None
            self.entity_store = None

    def build_index(self, passages: List[str], pipe_batch_size: int = 24, embed: bool = True) -> dict:
        """
        Extract canonical entities, resolve local discourse anaphora, construct
        Entity <-> Sentence links, and optionally compute dense embeddings.
        """
        from LinearRAG.utils import compute_mdhash_id

        if embed and self.passage_store is not None:
            self.passage_store.insert_text(passages)
            hash_id_to_passage = self.passage_store.get_hash_id_to_text()
        else:
            hash_id_to_passage = {compute_mdhash_id(p, prefix="passage-"): p for p in passages}

        cached = self._load_cache()
        existing_pids = set(cached.get("processed_passage_ids", []))
        missing_pids = [pid for pid in hash_id_to_passage if pid not in existing_pids]

        if missing_pids:
            missing_texts = [hash_id_to_passage[pid] for pid in missing_pids]
            docs = self.nlp.pipe(missing_texts, batch_size=max(1, pipe_batch_size))
            for pid, doc in zip(missing_pids, docs):
                p_records = self._process_single_passage_doc(doc, pid)
                cached["passage_records"][pid] = p_records
                cached["processed_passage_ids"].append(pid)
            self._save_cache(cached)

        # Materialize in-memory bipartite indices & compute corpus IDF specificity
        self._materialize_from_records(cached["passage_records"], set(hash_id_to_passage.keys()))

        if embed and self.sentence_store is not None and self.entity_store is not None:
            all_sentences = sorted(self.sentence_to_entities.keys())
            # Embed ALL bridgeable entities (skipping noisy bare-year literals saves memory & avoids temporal hubbing!)
            bridge_entities = sorted(e for e, ok in self.entity_is_bridgeable.items() if ok)
            self.sentence_store.insert_text(all_sentences)
            self.entity_store.insert_text(bridge_entities)

        return self.get_summary_stats()

    # ------------------------------------------------------------------
    # Core Centering-Theory Passage Parser (Single O(N) Pass)
    # ------------------------------------------------------------------
    def _process_single_passage_doc(self, doc, passage_hash_id: str) -> dict:
        """
        Extract explicit entities, parenthetical aliases, and Centering-Theory
        anaphoric links across sentences within one passage `doc`.
        """
        # Strip leading chunk prefix "0:" or "0:0:" only when inspecting first sentence subject
        sent_records = []
        aliases_found: List[Tuple[str, str]] = []

        # Local Discourse Center State
        active_person: str = ""
        person_age: int = 999
        active_nonperson: str = ""
        nonperson_age: int = 999
        active_plural: List[str] = []
        plural_age: int = 999

        # 0. Detect parenthetical acronym definitions in the passage: "Full Name (ACRONYM)"
        for m in re.finditer(r"([A-Za-z][A-Za-z0-9\-\s]{3,60}?)\s*\(\s*([A-Za-z][A-Za-z0-9\-]{1,12})\s*\)", doc.text):
            long_f = canonicalize_entity_text(m.group(1))
            short_f = canonicalize_entity_text(m.group(2))
            if long_f and short_f and long_f != short_f and not is_bare_temporal_or_numeric(short_f):
                # Keep tail words of long_f matching length of acronym if long_f swallowed extra words
                words = long_f.split()
                if len(words) > len(short_f) + 2:
                    long_f = " ".join(words[-(len(short_f) + 1) :])
                aliases_found.append((long_f, short_f))

        for sent in doc.sents:
            sent_text = re.sub(r"\s+", " ", sent.text.strip())
            if len(sent_text) < 3:
                continue

            explicit_mentions: Dict[str, Tuple[bool, str]] = {}  # canon -> (is_bridgeable, role)
            person_candidates_in_sent: List[Tuple[int, str]] = []     # (priority, canon)
            nonperson_candidates_in_sent: List[Tuple[int, str]] = []  # (priority, canon)

            # 1. Extract SpaCy NER spans inside `sent`
            for ent in sent.ents:
                if ent.label_ in SKIP_LABELS:
                    continue
                raw_txt = re.sub(r"^(?:\d+:)+", "", ent.text)
                canon = canonicalize_entity_text(raw_txt)
                if not canon or canon in GENERIC_SINGLETON_STOP or len(canon) < 2:
                    continue
                bridgeable = not is_bare_temporal_or_numeric(canon, ent.label_)
                role = self._syntactic_role_of_span(ent)
                explicit_mentions[canon] = (
                    explicit_mentions.get(canon, (False, role))[0] or bridgeable,
                    role,
                )

                if bridgeable:
                    prio = 0 if role == "subj" else (1 if role == "poss" else 2)
                    if ent.label_ in PERSON_LABELS:
                        person_candidates_in_sent.append((prio, canon))
                    elif ent.label_ in NONPERSON_ENTITY_LABELS:
                        nonperson_candidates_in_sent.append((prio, canon))

            # 2. Recover contiguous PROPN spans & quoted titles missed by flat NER (common in lowercased 2Wiki chunks!)
            self._recover_propn_and_quoted_spans(
                sent, sent_text, explicit_mentions, person_candidates_in_sent, nonperson_candidates_in_sent
            )

            # 3. Inspect grammatical subject of the sentence ROOT to detect Topic Shift vs. Pronoun Continuation
            subj_tokens = [
                t for t in sent
                if t.dep_ in {"nsubj", "nsubjpass"} and t.head == sent.root
            ]
            sent_starts_with_new_subject = False
            new_subj_canon = ""
            new_subj_is_person = False

            if subj_tokens:
                st = subj_tokens[0]
                if st.pos_ != "PRON" and st.text.lower() not in ALL_ANAPHORIC_PRONOUNS:
                    # Extract full nominal compound/appos subject span (excluding parenthetical dates & relcl)
                    subj_span_txt = self._clean_subject_entity_span(st, sent)
                    cand_canon = canonicalize_entity_text(subj_span_txt)
                    if (
                        cand_canon
                        and cand_canon not in GENERIC_SINGLETON_STOP
                        and not is_bare_temporal_or_numeric(cand_canon)
                        and len(cand_canon) >= 2
                    ):
                        # Heuristic: check if this subject is a person biography lead or work/place lead
                        is_def_copula = sent.root.lemma_ in {"be", "become", "serve", "star", "marry", "succeed", "die"}
                        has_propn_or_known = (
                            st.pos_ == "PROPN"
                            or cand_canon in explicit_mentions
                            or is_def_copula
                        )
                        if has_propn_or_known and not any(
                            cand_canon == d.replace("the ", "") for d in DEFINITE_WORK_ANAPHORS
                        ):
                            sent_starts_with_new_subject = True
                            new_subj_canon = cand_canon
                            explicit_mentions.setdefault(cand_canon, (True, "subj"))
                            new_subj_is_person = self._looks_like_person(st, sent_text, person_candidates_in_sent, cand_canon)

                            # Check coordinated plural subject: e.g. "lothair and ermengarde had eight children"
                            conjs = [c for c in st.children if c.dep_ == "conj" and c.pos_ != "PRON"]
                            if conjs:
                                c_canon = canonicalize_entity_text(self._clean_subject_entity_span(conjs[0], sent))
                                if c_canon and not is_bare_temporal_or_numeric(c_canon):
                                    explicit_mentions.setdefault(c_canon, (True, "subj"))
                                    active_plural = [cand_canon, c_canon]
                                    plural_age = 0

            # 4. Resolve Anaphoric Links BEFORE updating centers if pronoun precedes any new entity,
            #    OR if sentence subject itself IS an anaphoric pronoun ("he was the second son of...")!
            anaphoric_links: List[str] = []
            tok_lows = {t.text.lower() for t in sent}
            sent_low = sent_text.lower()

            if not sent_starts_with_new_subject:
                # Subject is either a pronoun ("he", "she", "it", "they") or adverbial lead ("in 821, she married...")
                if (tok_lows & PERSON_PRONOUNS) and active_person and person_age <= self.max_anaphora_window:
                    if active_person not in explicit_mentions:
                        anaphoric_links.append(active_person)
                if (
                    ((tok_lows & NEUTER_PRONOUNS) or any(p in sent_low for p in DEFINITE_WORK_ANAPHORS))
                    and active_nonperson
                    and nonperson_age <= self.max_anaphora_window
                ):
                    if active_nonperson not in explicit_mentions:
                        anaphoric_links.append(active_nonperson)
                if (tok_lows & PLURAL_PRONOUNS) and active_plural and plural_age <= self.max_anaphora_window:
                    for pe in active_plural:
                        if pe not in explicit_mentions and pe not in anaphoric_links:
                            anaphoric_links.append(pe)
            else:
                # Even when a new clause starts, possessive pronouns inside the SAME sentence ("until his death")
                # refer to `new_subj_canon`, which is already in `explicit_mentions`!
                pass

            # 5. Update Discourse Centers (Centering Theory Transition)
            person_age += 1
            nonperson_age += 1
            plural_age += 1

            if sent_starts_with_new_subject and new_subj_canon:
                if new_subj_is_person:
                    active_person = new_subj_canon
                    person_age = 0
                else:
                    active_nonperson = new_subj_canon
                    nonperson_age = 0
            else:
                # Refresh age if anaphoric continuation occurred; or initialize empty center from salient NER
                if active_person in anaphoric_links:
                    person_age = 0
                elif not active_person and person_candidates_in_sent:
                    person_candidates_in_sent.sort(key=lambda x: x[0])
                    active_person = person_candidates_in_sent[0][1]
                    person_age = 0

                if active_nonperson in anaphoric_links:
                    nonperson_age = 0
                elif not active_nonperson and nonperson_candidates_in_sent:
                    nonperson_candidates_in_sent.sort(key=lambda x: x[0])
                    active_nonperson = nonperson_candidates_in_sent[0][1]
                    nonperson_age = 0

            # 6. Emit sentence record if it has at least one explicit or anaphoric entity
            if explicit_mentions or anaphoric_links:
                sent_records.append({
                    "s": sent_text,
                    "exp": [[k, bool(v[0]), v[1]] for k, v in explicit_mentions.items()],
                    "ana": anaphoric_links,
                })

        return {"sents": sent_records, "aliases": aliases_found}

    def _recover_propn_and_quoted_spans(
        self, sent, sent_text: str, explicit_mentions: dict, person_cands: list, nonperson_cands: list
    ):
        # Quoted work titles: " what is god? ", " the crane wife "
        for m in re.finditer(r'"\s*([^"]{2,60}?)\s*"', sent_text):
            c = canonicalize_entity_text(m.group(1))
            if c and c not in GENERIC_SINGLETON_STOP and not is_bare_temporal_or_numeric(c) and len(c) >= 2:
                explicit_mentions.setdefault(c, (True, "obj"))
                nonperson_cands.append((2, c))

        # Contiguous PROPN (+ Roman numeral / preposition connector like "ermengarde of tours", "lothair ii")
        tokens = list(sent)
        n = len(tokens)
        i = 0
        while i < n:
            t = tokens[i]
            if t.pos_ == "PROPN" and not re.match(r"^\d+:$", t.text):
                j = i + 1
                while j < n:
                    tj = tokens[j]
                    if tj.pos_ == "PROPN" or (
                        tj.text.lower() in {"ii", "iii", "iv", "vi", "vii", "viii", "ix", "x", "jr.", "sr."}
                    ):
                        j += 1
                    elif (
                        tj.text.lower() in {"of", "de", "von", "van", "al", "ibn", "mac", "the"}
                        and j + 1 < n
                        and tokens[j + 1].pos_ == "PROPN"
                    ):
                        j += 2
                    else:
                        break
                span = sent[i:j]
                raw = re.sub(r"^(?:\d+:)+", "", span.text)
                c = canonicalize_entity_text(raw)
                if c and c not in GENERIC_SINGLETON_STOP and not is_bare_temporal_or_numeric(c) and len(c) >= 2:
                    role = self._syntactic_role_of_span(span)
                    explicit_mentions.setdefault(c, (True, role))
                i = j
            else:
                i += 1

    def _clean_subject_entity_span(self, subj_tok, sent) -> str:
        # 1. If a non-literal SpaCy NER entity covers `subj_tok`, use its exact boundary (avoids swallowing "(835 - )")
        for ent in sent.ents:
            if ent.start <= subj_tok.i < ent.end and ent.label_ not in (SKIP_LABELS | LITERAL_ONLY_LABELS):
                raw_ent = re.sub(r"^(?:\d+:)+", "", ent.text)
                return raw_ent.split("(")[0].strip()

        # 2. Otherwise collect contiguous name modifiers strictly before any "(" or ","
        cutoff_i = max(t.i for t in sent) + 1
        for t in sent:
            if t.i > subj_tok.i and t.text in {"(", ",", ";", ":"}:
                cutoff_i = t.i
                break

        indices = {subj_tok.i}
        for child in subj_tok.children:
            if child.i >= cutoff_i:
                continue
            if child.dep_ in {"compound", "flat", "amod"} and child.pos_ in {"PROPN", "NOUN", "ADJ"}:
                indices.update(t.i for t in child.subtree if t.pos_ != "PUNCT" and t.i < cutoff_i)
            elif child.dep_ == "nummod" and re.fullmatch(r"[ivxIVX]+|\d{1,2}", child.text):
                indices.add(child.i)
            elif child.dep_ == "prep" and child.text.lower() == "of":
                for pobj in child.children:
                    if pobj.i < cutoff_i and pobj.dep_ == "pobj" and pobj.pos_ in {"PROPN", "NOUN"} and len(list(pobj.subtree)) <= 4:
                        indices.add(child.i)
                        indices.update(t.i for t in pobj.subtree if t.pos_ != "PUNCT" and t.i < cutoff_i)
        lo, hi = min(indices) - sent.start, max(indices) - sent.start
        raw = sent[max(0, lo) : hi + 1].text
        raw = re.sub(r"^(?:\d+:)+", "", raw)
        return raw.split("(")[0].strip()

    def _looks_like_person(self, subj_tok, sent_text: str, person_cands: list, cand_canon: str) -> bool:
        if any(c == cand_canon for _, c in person_cands):
            return True
        s_low = sent_text.lower()
        person_cues = (
            "born ", "died ", " d. ", "married ", "son of", "daughter of", "king of", "queen of",
            "bishop of", "duke of", "count of", "emperor", "princess", "prince", "actor", "actress",
            "singer", "director", "writer", "author", "politician", "player", "he ", "she ", "his ", "her "
        )
        work_cues = (
            "is a 19", "is a 20", "was a 19", "was a 20", "film ", "movie ", "song ", "album ",
            "single by", "novel by", "located in", "is a village", "is a city", "is a town"
        )
        if any(w in s_low for w in work_cues):
            return False
        if any(p in s_low for p in person_cues):
            return True
        return subj_tok.ent_type_ == "PERSON"

    def _syntactic_role_of_span(self, span) -> str:
        dep = span.root.dep_
        if dep in {"nsubj", "nsubjpass", "csubj"}:
            return "subj"
        if dep == "poss":
            return "poss"
        if dep in {"dobj", "pobj", "iobj", "attr", "oprd"}:
            return "obj"
        return "mention"

    # ------------------------------------------------------------------
    # Materialization & Specificity (IDF) Calculation
    # ------------------------------------------------------------------
    def _materialize_from_records(self, passage_records: Dict[str, dict], active_pids: Set[str]):
        self.entity_to_sentences.clear()
        self.sentence_to_entities.clear()
        self.sentence_to_bridge_entities.clear()
        self.sentence_to_passages.clear()
        self.passage_to_entities.clear()
        self.passage_entity_counts.clear()
        self.entity_is_bridgeable.clear()
        self.entity_alias_map.clear()
        self.link_stats = defaultdict(int)

        for pid in active_pids:
            rec = passage_records.get(pid)
            if not rec:
                continue
            for a_long, a_short in rec.get("aliases", []):
                self.entity_alias_map[a_long].add(a_short)
                self.entity_alias_map[a_short].add(a_long)

            for s_item in rec.get("sents", []):
                sent_text = s_item["s"]
                self.sentence_to_passages[sent_text].add(pid)

                # Explicit links
                for ent_canon, is_bridge, _role in s_item.get("exp", []):
                    self.entity_to_sentences[ent_canon].add(sent_text)
                    self.sentence_to_entities[sent_text].add(ent_canon)
                    self.entity_is_bridgeable[ent_canon] = self.entity_is_bridgeable.get(ent_canon, False) or bool(is_bridge)
                    if self.entity_is_bridgeable[ent_canon]:
                        self.sentence_to_bridge_entities[sent_text].add(ent_canon)
                        self.passage_to_entities[pid].add(ent_canon)
                        self.passage_entity_counts[(pid, ent_canon)] += 1
                    self.link_stats["explicit_links"] += 1

                # Centering-Theory Anaphoric links
                for ana_ent in s_item.get("ana", []):
                    self.entity_to_sentences[ana_ent].add(sent_text)
                    self.sentence_to_entities[sent_text].add(ana_ent)
                    self.entity_is_bridgeable[ana_ent] = True
                    self.sentence_to_bridge_entities[sent_text].add(ana_ent)
                    self.passage_to_entities[pid].add(ana_ent)
                    self.passage_entity_counts[(pid, ana_ent)] += 1
                    self.link_stats["anaphoric_links"] += 1

        # Propagate acronym aliases across sentences where one form appears
        for ent_a, aliases in list(self.entity_alias_map.items()):
            if ent_a in self.entity_to_sentences:
                for alias_b in aliases:
                    self.entity_is_bridgeable[alias_b] = True
                    for s_txt in list(self.entity_to_sentences[ent_a]):
                        if alias_b not in self.sentence_to_entities[s_txt]:
                            self.entity_to_sentences[alias_b].add(s_txt)
                            self.sentence_to_entities[s_txt].add(alias_b)
                            self.sentence_to_bridge_entities[s_txt].add(alias_b)
                            self.link_stats["acronym_alias_links"] += 1

        # Compute Corpus-Level Inverse Sentence Frequency Specificity I(e)
        total_sents = max(1, len(self.sentence_to_entities))
        max_idf = math.log(total_sents + 1.0)
        self.entity_idf = {}
        for ent, sents in self.entity_to_sentences.items():
            raw_idf = math.log((total_sents + 1.0) / (len(sents) + 1.0))
            self.entity_idf[ent] = round(raw_idf / max_idf, 6) if max_idf > 0 else 1.0

    def get_summary_stats(self) -> dict:
        bridge_ents = sum(1 for v in self.entity_is_bridgeable.values() if v)
        literal_ents = sum(1 for v in self.entity_is_bridgeable.values() if not v)
        return {
            "num_passages_indexed": len({p for ps in self.sentence_to_passages.values() for p in ps}),
            "num_linked_sentences": len(self.sentence_to_entities),
            "num_total_canonical_entities": len(self.entity_is_bridgeable),
            "num_bridgeable_entities": bridge_ents,
            "num_isolated_temporal_literals": literal_ents,
            "num_acronym_pairs": len(self.entity_alias_map) // 2,
            "explicit_entity_sentence_links": self.link_stats["explicit_links"],
            "anaphoric_entity_sentence_links": self.link_stats["anaphoric_links"],
            "acronym_alias_links": self.link_stats["acronym_alias_links"],
            "total_entity_sentence_links": (
                self.link_stats["explicit_links"]
                + self.link_stats["anaphoric_links"]
                + self.link_stats["acronym_alias_links"]
            ),
        }

    def _load_cache(self) -> dict:
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"processed_passage_ids": [], "passage_records": {}}

    def _save_cache(self, data: dict):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
