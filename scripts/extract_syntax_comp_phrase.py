#!/usr/bin/env python
"""Extract syntax-side CompPhrase-7 candidates from licensed CTB files.

This script implements the syntax-level extraction/mapping pipeline described
in the paper:

1. GPT-5-drafted, linguist-reviewed CTB rules collect candidate constituents.
2. An optional LLM adjudication stage applies the rulebook and sentence context
   to accept, reject, or relabel candidates.

The script can write internal experiment data with phrase strings, and a
CTB-safe metadata file without CTB text/tree content for public release.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


LABELS = ["主谓", "介宾", "定中", "状中", "连谓", "述宾", "述补"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

PUNCT_TAGS = {"PU"}
EMPTY_TAGS = {"-NONE-"}
VERB_TAGS = {"VV", "VA", "VC", "VE", "VNV", "VSB", "VCD", "VRD", "VPT", "VCP"}
NOMINAL_PHRASES = {"NP", "DP", "QP", "LCP", "CP", "IP"}
OBJECT_TAGS = {"OBJ", "TPC"}
SUBJECT_TAGS = {"SBJ"}
PREDICATE_TAGS = {"PRD"}
COMPLEMENT_TAGS = {"EXT", "PRD", "CMP"}


RULEBOOK = {
    "主谓": [
        "IP/FRAG-level constituent with an explicit subject-marked phrase "
        "(NP/DP/QP/IP-SBJ) followed by a predicate projection such as VP, "
        "ADJP, or a predicative nominal.",
        "Predicative constructions with PRD-marked complements are treated as "
        "subject--predicate only when the subject-predicate relation is local.",
    ],
    "介宾": [
        "PP headed by a preposition tag P with a following nominal or clausal "
        "complement (NP/DP/QP/LCP/IP/CP).",
    ],
    "定中": [
        "Nominal phrase in which a modifier phrase (DNP/ADJP/CP/NP/QP/DP) "
        "precedes a nominal head, including DEG/DEC-mediated modification.",
        "Exclude coordination and flat name/list structures when the modifier--"
        "head relation is not locally recoverable.",
    ],
    "状中": [
        "Predicate phrase in which an adverbial, PP, or temporal/localizer "
        "modifier precedes a verbal/adjectival head.",
        "Typical cues include ADVP + VP/ADJP and PP/LCP-TMP + VP.",
    ],
    "连谓": [
        "VP containing consecutive verbal projections that encode an event "
        "chain, such as VP + VP or VV + VP.",
        "Exclude coordination and result/state complements.",
    ],
    "述宾": [
        "VP headed by a verb with a following object-marked nominal/clausal "
        "complement, such as NP-OBJ, DP-OBJ, QP-OBJ, IP-OBJ, or CP-OBJ.",
        "Exclude complement structures and serial-verb chains.",
    ],
    "述补": [
        "VP headed by a verb with a following complement/result/extent phrase, "
        "including QP/NP/LCP-EXT, ADJP/VP-PRD, or verbal complement tags such "
        "as VRD, VPT, and VCP.",
    ],
}

PAPER_CONTEXT = (
    "CompPhrase-7 aligns seven Chinese construction categories at word and "
    "syntax levels. On the syntax side, CTB does not directly provide these "
    "seven labels; phrase constituents are extracted from CTB parse trees and "
    "mapped from local phrase-structure configurations and functional tags. "
    "The LLM stage is a quality-control/adjudication pass over rule-derived "
    "candidates, not an independent annotation source."
)


@dataclass
class Node:
    label: str
    children: List["Node"] = field(default_factory=list)
    word: Optional[str] = None
    start: int = -1
    end: int = -1

    @property
    def base(self) -> str:
        return base_label(self.label)

    @property
    def funcs(self) -> set[str]:
        return function_tags(self.label)

    def is_leaf(self) -> bool:
        return self.word is not None


@dataclass
class Candidate:
    doc_id: str
    file_name: str
    sent_id: str
    label: str
    text: str
    span_start: int
    span_end: int
    sentence: str
    rule_id: str
    confidence: float
    reason: str
    node_label: str
    child_signature: str
    tree: str
    llm_decision: Optional[Dict[str, Any]] = None

    def to_internal_record(self) -> Dict[str, Any]:
        record = {
            "text": self.text,
            "label": self.label,
            "doc_id": self.doc_id,
            "file": self.file_name,
            "sent_id": self.sent_id,
            "span_start": self.span_start,
            "span_end": self.span_end,
            "rule_id": self.rule_id,
            "confidence": self.confidence,
            "reason": self.reason,
        }
        if self.llm_decision is not None:
            record["llm_decision"] = self.llm_decision
        return record

    def to_probe_record(self) -> Dict[str, str]:
        return {"text": self.text, "label": self.label}

    def to_safe_metadata(self) -> Dict[str, Any]:
        record = {
            "doc_id": self.doc_id,
            "file": self.file_name,
            "sent_id": self.sent_id,
            "span_start": self.span_start,
            "span_end": self.span_end,
            "label": self.label,
            "rule_id": self.rule_id,
            "confidence": self.confidence,
            "node_label": self.node_label,
            "child_signature": self.child_signature,
        }
        if self.llm_decision is not None:
            record["llm_decision"] = {
                key: self.llm_decision.get(key)
                for key in ("decision", "label", "confidence")
            }
        return record

    def to_llm_task(self, task_id: int) -> Dict[str, Any]:
        return {
            "task_id": task_id,
            "doc_id": self.doc_id,
            "file": self.file_name,
            "sent_id": self.sent_id,
            "candidate": {
                "text": self.text,
                "label": self.label,
                "rule_id": self.rule_id,
                "reason": self.reason,
                "node_label": self.node_label,
                "child_signature": self.child_signature,
                "span_start": self.span_start,
                "span_end": self.span_end,
            },
            "sentence": self.sentence,
            "tree": self.tree,
            "rulebook": RULEBOOK,
            "paper_context": PAPER_CONTEXT,
            "instruction": LLM_INSTRUCTION,
        }


LLM_INSTRUCTION = (
    "You are checking Chinese CTB phrase candidates for CompPhrase-7. "
    "Apply only the supplied CTB mapping rules and the local sentence/tree "
    "context. Return JSON with keys: decision (accept/reject/relabel), label "
    "(one of 主谓, 介宾, 定中, 状中, 连谓, 述宾, 述补, or null), confidence "
    "(0-1), and rationale (short). Reject candidates whose label is ambiguous, "
    "coordination/list-like, contains traces only, or does not instantiate the "
    "local construction relation."
)


def base_label(label: str) -> str:
    return label.split("-", 1)[0].split("=", 1)[0]


def function_tags(label: str) -> set[str]:
    pieces = re.split(r"[-=]", label)
    return set(pieces[1:])


def tokenize_tree(tree: str) -> List[str]:
    return re.findall(r"\(|\)|[^\s()]+", tree)


def parse_tree(tree: str) -> Node:
    tokens = tokenize_tree(tree)
    pos = 0

    def parse_expr() -> Node | str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of tree")
        tok = tokens[pos]
        pos += 1
        if tok != "(":
            return tok
        if pos >= len(tokens):
            raise ValueError("Missing node label")
        first = parse_expr()
        children: List[Node] = []
        atoms: List[str] = []
        while pos < len(tokens) and tokens[pos] != ")":
            child = parse_expr()
            if isinstance(child, Node):
                children.append(child)
            else:
                atoms.append(child)
        if pos >= len(tokens) or tokens[pos] != ")":
            raise ValueError("Unbalanced tree")
        pos += 1
        if isinstance(first, Node):
            # CTB often wraps the real tree as: ( (IP ...) )
            children = [first] + children
            return Node("ROOT", children=children)
        label = first
        if atoms and not children:
            return Node(label, word="".join(atoms))
        for atom in atoms:
            children.append(Node("TOK", word=atom))
        return Node(label, children=children)

    roots: List[Node] = []
    while pos < len(tokens):
        root_expr = parse_expr()
        if not isinstance(root_expr, Node):
            raise ValueError("Tree did not parse to a node")
        roots.append(root_expr)
    root = roots[0] if len(roots) == 1 else Node("ROOT", children=roots)
    while root.base == "ROOT" and len(root.children) == 1:
        root = root.children[0]
    assign_spans(root)
    return root


def assign_spans(root: Node) -> None:
    index = 0

    def visit(node: Node) -> Tuple[int, int]:
        nonlocal index
        if node.is_leaf():
            if keep_terminal(node):
                node.start = index
                node.end = index + 1
                index += 1
            else:
                node.start = index
                node.end = index
            return node.start, node.end
        starts: List[int] = []
        ends: List[int] = []
        for child in node.children:
            start, end = visit(child)
            starts.append(start)
            ends.append(end)
        node.start = min(starts) if starts else index
        node.end = max(ends) if ends else index
        return node.start, node.end

    visit(root)


def keep_terminal(node: Node) -> bool:
    if node.base in EMPTY_TAGS or node.base in PUNCT_TAGS:
        return False
    if node.word is None:
        return False
    if node.word.startswith("*") or node.word == "0":
        return False
    return True


def terminals(node: Node, include_punct: bool = False) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []

    def visit(cur: Node) -> None:
        if cur.is_leaf():
            if include_punct or keep_terminal(cur):
                out.append((cur.base, cur.word or ""))
            return
        for child in cur.children:
            visit(child)

    visit(node)
    return out


def text_of(node: Node) -> str:
    return "".join(word for _, word in terminals(node))


def sentence_of(root: Node) -> str:
    return text_of(root)


def iter_nodes(root: Node) -> Iterable[Node]:
    yield root
    for child in root.children:
        yield from iter_nodes(child)


def child_signature(node: Node) -> str:
    return " ".join(child.label for child in node.children if not child.is_leaf())


def has_func(node: Node, func: str) -> bool:
    return func in node.funcs


def contains_func(node: Node, func: str) -> bool:
    return any(func in cur.funcs for cur in iter_nodes(node))


def has_base(node: Node, bases: set[str]) -> bool:
    return node.base in bases


def first_content_children(node: Node) -> List[Node]:
    return [child for child in node.children if text_of(child)]


def has_verbal_material(node: Node) -> bool:
    return any(cur.base in VERB_TAGS or cur.base == "VP" for cur in iter_nodes(node))


def has_coordination(node: Node) -> bool:
    return any(cur.base in {"CC", "ETC"} for cur in iter_nodes(node))


def too_short_or_long(text: str, min_chars: int, max_chars: int) -> bool:
    return len(text) < min_chars or len(text) > max_chars


def make_candidate(
    doc_id: str,
    file_name: str,
    sent_id: str,
    root: Node,
    node: Node,
    label: str,
    rule_id: str,
    confidence: float,
    reason: str,
    tree: str,
) -> Optional[Candidate]:
    phrase = text_of(node)
    if too_short_or_long(phrase, 2, 24):
        return None
    if not phrase or re.search(r"[*０-９0-9]", phrase):
        return None
    return Candidate(
        doc_id=doc_id,
        file_name=file_name,
        sent_id=sent_id,
        label=label,
        text=phrase,
        span_start=node.start,
        span_end=node.end,
        sentence=sentence_of(root),
        rule_id=rule_id,
        confidence=confidence,
        reason=reason,
        node_label=node.label,
        child_signature=child_signature(node),
        tree=tree,
    )


def match_subject_predicate(node: Node) -> Optional[Tuple[str, float, str]]:
    if node.base not in {"IP", "FRAG"}:
        return None
    children = first_content_children(node)
    if len(children) < 2:
        return None
    has_subject = any(
        child.base in NOMINAL_PHRASES and has_func(child, "SBJ")
        for child in children[:-1]
    )
    has_predicate = any(
        child.base in {"VP", "ADJP", "NP", "QP", "IP"} and not has_func(child, "SBJ")
        for child in children[1:]
    )
    if has_subject and has_predicate and not contains_func(node, "TPC"):
        return ("ctb_subject_predicate", 0.86, "local subject-marked phrase followed by predicate projection")
    if any(contains_func(child, "PRD") for child in children):
        return ("ctb_predicative_clause", 0.72, "predicative CTB function tag within clause")
    return None


def match_preposition_object(node: Node) -> Optional[Tuple[str, float, str]]:
    if node.base != "PP":
        return None
    children = first_content_children(node)
    if len(children) < 2:
        return None
    if children[0].base == "P" and any(child.base in NOMINAL_PHRASES for child in children[1:]):
        return ("ctb_preposition_object", 0.94, "PP headed by P with nominal/clausal complement")
    return None


def match_modifier_head(node: Node) -> Optional[Tuple[str, float, str]]:
    if node.base not in {"NP", "DP", "QP"}:
        return None
    children = first_content_children(node)
    if len(children) < 2 or has_coordination(node):
        return None
    head = children[-1]
    modifier_bases = {"DNP", "ADJP", "CP", "NP", "DP", "QP", "LCP", "CLP"}
    if head.base in {"NP", "NN", "NR", "NT", "QP", "CLP"} and any(child.base in modifier_bases for child in children[:-1]):
        if len(text_of(node)) <= 3 and all(child.base in {"NN", "NR", "NT"} for child in children):
            return None
        return ("ctb_modifier_head", 0.78, "nominal modifier before nominal head")
    if any(cur.base in {"DEG", "DEC"} for cur in iter_nodes(node)) and head.base in {"NP", "NN", "NR", "NT"}:
        return ("ctb_de_modifier_head", 0.82, "DEG/DEC-mediated nominal modification")
    return None


def match_adverbial_head(node: Node) -> Optional[Tuple[str, float, str]]:
    if node.base not in {"VP", "ADJP", "IP"}:
        return None
    children = first_content_children(node)
    if len(children) < 2:
        return None
    modifier = children[0]
    if modifier.base in {"ADVP", "PP", "LCP"} and any(child.base in {"VP", "ADJP", "VV", "VA"} for child in children[1:]):
        return ("ctb_adverbial_head", 0.84, "adverbial/PP/localizer modifier before predicate head")
    if has_func(modifier, "TMP") and any(child.base in {"VP", "ADJP"} for child in children[1:]):
        return ("ctb_temporal_adverbial_head", 0.78, "temporal modifier before predicate head")
    return None


def match_serial_verb(node: Node) -> Optional[Tuple[str, float, str]]:
    if node.base != "VP":
        return None
    children = first_content_children(node)
    if len(children) < 2 or has_coordination(node):
        return None
    vp_count = sum(1 for child in children if child.base == "VP")
    verbish_count = sum(1 for child in children if child.base in VERB_TAGS or child.base == "VP")
    has_object_or_complement = any(contains_func(child, "OBJ") or contains_func(child, "EXT") or contains_func(child, "PRD") for child in children[1:])
    if vp_count >= 2 and not has_object_or_complement:
        return ("ctb_serial_vp_vp", 0.72, "consecutive VP projections without object/complement marking")
    if children[0].base in VERB_TAGS and any(child.base == "VP" for child in children[1:]) and verbish_count >= 2:
        return ("ctb_serial_verb_vp", 0.68, "verbal head followed by verbal projection")
    return None


def match_verb_object(node: Node) -> Optional[Tuple[str, float, str]]:
    if node.base != "VP":
        return None
    children = first_content_children(node)
    if len(children) < 2:
        return None
    if not (children[0].base in VERB_TAGS or has_verbal_material(children[0])):
        return None
    for child in children[1:]:
        if child.base in NOMINAL_PHRASES and (contains_func(child, "OBJ") or has_func(child, "OBJ")):
            if contains_func(child, "EXT") or contains_func(child, "PRD"):
                continue
            return ("ctb_verb_object", 0.9, "verbal head followed by object-marked complement")
    return None


def match_verb_complement(node: Node) -> Optional[Tuple[str, float, str]]:
    if node.base != "VP":
        return None
    children = first_content_children(node)
    if len(children) < 1:
        return None
    if any(cur.base in {"VRD", "VPT", "VCP"} for cur in iter_nodes(node)):
        return ("ctb_verbal_complement_tag", 0.82, "CTB verbal-complement tag in VP")
    if not (children[0].base in VERB_TAGS or has_verbal_material(children[0])):
        return None
    for child in children[1:]:
        if contains_func(child, "EXT") or contains_func(child, "PRD") or has_func(child, "EXT") or has_func(child, "PRD"):
            return ("ctb_verb_complement", 0.86, "verbal head followed by extent/result/predicative complement")
    return None


MATCHERS = [
    ("介宾", match_preposition_object),
    ("述补", match_verb_complement),
    ("述宾", match_verb_object),
    ("连谓", match_serial_verb),
    ("状中", match_adverbial_head),
    ("主谓", match_subject_predicate),
    ("定中", match_modifier_head),
]


def extract_candidates_from_tree(
    doc_id: str,
    file_name: str,
    sent_id: str,
    tree: str,
) -> List[Candidate]:
    root = parse_tree(tree)
    candidates: List[Candidate] = []
    seen: set[Tuple[str, int, int]] = set()
    for node in iter_nodes(root):
        if node.is_leaf():
            continue
        for label, matcher in MATCHERS:
            match = matcher(node)
            if match is None:
                continue
            rule_id, confidence, reason = match
            key = (label, node.start, node.end)
            if key in seen:
                continue
            candidate = make_candidate(
                doc_id=doc_id,
                file_name=file_name,
                sent_id=sent_id,
                root=root,
                node=node,
                label=label,
                rule_id=rule_id,
                confidence=confidence,
                reason=reason,
                tree=tree,
            )
            if candidate is not None:
                candidates.append(candidate)
                seen.add(key)
            break
    return candidates


def read_ctb_file(path: Path) -> Tuple[str, List[Tuple[str, str]]]:
    text = path.read_text(encoding="utf-8")
    doc_match = re.search(r"<DOCID>(.*?)</DOCID>", text, flags=re.S)
    doc_id = doc_match.group(1).strip() if doc_match else path.stem
    sent_re = re.compile(r"<S\s+ID=\"?([^>\" ]+)\"?>\s*(.*?)\s*</S>", flags=re.S)
    sentences = [(m.group(1), m.group(2).strip()) for m in sent_re.finditer(text)]
    return doc_id, sentences


def extract_candidates(ctb_dir: Path, limit_files: Optional[int] = None) -> List[Candidate]:
    files = sorted(ctb_dir.glob("chtb_*"))
    if limit_files is not None:
        files = files[:limit_files]
    all_candidates: List[Candidate] = []
    for file_path in files:
        doc_id, sentences = read_ctb_file(file_path)
        for sent_id, tree in sentences:
            try:
                all_candidates.extend(
                    extract_candidates_from_tree(doc_id, file_path.name, sent_id, tree)
                )
            except Exception as exc:
                print(
                    f"[warn] failed to parse {file_path.name} sentence {sent_id}: {exc}",
                    file=sys.stderr,
                )
    return dedupe_candidates(all_candidates)


def dedupe_candidates(candidates: Sequence[Candidate]) -> List[Candidate]:
    best: Dict[Tuple[str, str, int, int, str], Candidate] = {}
    for cand in candidates:
        key = (cand.file_name, cand.sent_id, cand.span_start, cand.span_end, cand.label)
        old = best.get(key)
        if old is None or cand.confidence > old.confidence:
            best[key] = cand
    return sorted(
        best.values(),
        key=lambda c: (
            c.file_name,
            0 if c.sent_id.isdigit() else 1,
            int(c.sent_id) if c.sent_id.isdigit() else c.sent_id,
            c.span_start,
            c.span_end,
            c.label,
        ),
    )


def write_json(path: Path, obj: Any, indent: Optional[int] = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
        f.write("\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


def write_outputs(
    candidates: Sequence[Candidate],
    out_dir: Path,
    write_internal: bool,
    write_safe: bool,
    write_llm_tasks: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(candidates)
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "rulebook.json", {"labels": LABELS, "rules": RULEBOOK})
    if write_internal:
        write_json(out_dir / "syntax_candidates.internal.json", [c.to_internal_record() for c in candidates])
        write_json(out_dir / "syntax_probe_data.internal.json", [c.to_probe_record() for c in candidates])
    if write_safe:
        write_json(out_dir / "syntax_candidates.ctb_safe_metadata.json", [c.to_safe_metadata() for c in candidates])
    if write_llm_tasks:
        write_jsonl(out_dir / "llm_tasks.internal.jsonl", (c.to_llm_task(i) for i, c in enumerate(candidates)))


def summarize(candidates: Sequence[Candidate]) -> Dict[str, Any]:
    counts = {label: 0 for label in LABELS}
    rule_counts: Dict[str, int] = {}
    for cand in candidates:
        counts[cand.label] = counts.get(cand.label, 0) + 1
        rule_counts[cand.rule_id] = rule_counts.get(cand.rule_id, 0) + 1
    return {
        "total": len(candidates),
        "label_counts": counts,
        "rule_counts": dict(sorted(rule_counts.items())),
        "labels": LABELS,
    }


def split_records(
    records: Sequence[Dict[str, str]],
    seed: int,
    ratios: Tuple[float, float, float],
) -> Dict[str, List[Dict[str, str]]]:
    rng = random.Random(seed)
    by_label: Dict[str, List[Dict[str, str]]] = {label: [] for label in LABELS}
    for record in records:
        by_label.setdefault(record["label"], []).append(record)
    splits = {"train": [], "val": [], "test": []}
    for label in LABELS:
        items = list(by_label.get(label, []))
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])
    for name in splits:
        rng.shuffle(splits[name])
    return splits


def downsample_balanced(records: Sequence[Dict[str, str]], seed: int, per_label: Optional[int] = None) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    by_label: Dict[str, List[Dict[str, str]]] = {label: [] for label in LABELS}
    for record in records:
        by_label.setdefault(record["label"], []).append(record)
    available = [len(by_label[label]) for label in LABELS if by_label.get(label)]
    if not available:
        return []
    target = min(available) if per_label is None else per_label
    balanced: List[Dict[str, str]] = []
    for label in LABELS:
        items = list(by_label.get(label, []))
        rng.shuffle(items)
        balanced.extend(items[: min(target, len(items))])
    rng.shuffle(balanced)
    return balanced


def write_splits(candidates: Sequence[Candidate], out_dir: Path, seed: int, balanced: bool, per_label: Optional[int]) -> None:
    records = [c.to_probe_record() for c in candidates]
    if balanced:
        records = downsample_balanced(records, seed=seed, per_label=per_label)
    splits = split_records(records, seed=seed, ratios=(0.8, 0.1, 0.1))
    split_dir = out_dir / ("sentence_balanced" if balanced else "sentence")
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_json(split_dir / f"{name}.json", rows)
    write_json(
        split_dir / "label_mapping.json",
        {
            "label_to_id": LABEL_TO_ID,
            "id_to_label": {str(i): label for label, i in LABEL_TO_ID.items()},
        },
    )


def load_llm_decisions(path: Path) -> Dict[int, Dict[str, Any]]:
    decisions: Dict[int, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            decisions[int(row["task_id"])] = row
    return decisions


def apply_llm_decisions(candidates: Sequence[Candidate], decisions: Dict[int, Dict[str, Any]]) -> List[Candidate]:
    accepted: List[Candidate] = []
    for i, cand in enumerate(candidates):
        decision = decisions.get(i)
        if decision is None:
            accepted.append(cand)
            continue
        cand.llm_decision = decision
        action = str(decision.get("decision", "")).lower()
        if action == "reject":
            continue
        if action == "relabel":
            new_label = decision.get("label")
            if new_label in LABEL_TO_ID:
                cand.label = new_label
        accepted.append(cand)
    return accepted


def call_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    timeout: int,
) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload["choices"][0]["message"]["content"]


def run_llm_adjudication(
    candidates: Sequence[Candidate],
    out_path: Path,
    base_url: str,
    api_key: str,
    model: str,
    limit: Optional[int],
    sleep_seconds: float,
    timeout: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = len(candidates) if limit is None else min(limit, len(candidates))
    with out_path.open("w", encoding="utf-8") as f:
        for i, cand in enumerate(candidates[:count]):
            task = cand.to_llm_task(i)
            messages = [
                {"role": "system", "content": LLM_INSTRUCTION},
                {"role": "user", "content": json.dumps(task, ensure_ascii=False)},
            ]
            try:
                content = call_chat_completion(base_url, api_key, model, messages, timeout)
                decision = json.loads(content)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
                decision = {
                    "task_id": i,
                    "decision": "error",
                    "label": cand.label,
                    "confidence": 0,
                    "rationale": str(exc),
                }
            decision["task_id"] = i
            f.write(json.dumps(decision, ensure_ascii=False))
            f.write("\n")
            f.flush()
            if sleep_seconds:
                time.sleep(sleep_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ctb-dir",
        type=Path,
        default=Path("probing/raw_data/LDC2013T21/ctb8.0/data/bracketed"),
        help="Directory containing licensed CTB bracketed files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("probing/syntax_extraction"),
        help="Output directory.",
    )
    parser.add_argument("--limit-files", type=int, default=None, help="Debug: process only the first N CTB files.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-internal", action="store_true", help="Write phrase text/tree-derived internal data.")
    parser.add_argument("--write-safe", action="store_true", help="Write CTB-safe metadata without text/tree content.")
    parser.add_argument("--write-llm-tasks", action="store_true", help="Write internal LLM tasks containing CTB text/tree context.")
    parser.add_argument("--write-splits", action="store_true", help="Write train/val/test JSON in existing probing format.")
    parser.add_argument("--balanced", action="store_true", help="Downsample labels before writing splits.")
    parser.add_argument("--per-label", type=int, default=None, help="Optional per-label count for balanced output.")
    parser.add_argument("--llm-decisions", type=Path, default=None, help="Apply existing LLM decisions JSONL.")
    parser.add_argument("--run-llm", action="store_true", help="Call an OpenAI-compatible chat-completions endpoint.")
    parser.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "gpt-4o-mini"))
    parser.add_argument("--llm-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--llm-output", type=Path, default=None)
    parser.add_argument("--llm-limit", type=int, default=None)
    parser.add_argument("--llm-sleep", type=float, default=0.0)
    parser.add_argument("--llm-timeout", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.ctb_dir.exists():
        raise SystemExit(f"CTB directory not found: {args.ctb_dir}")

    candidates = extract_candidates(args.ctb_dir, limit_files=args.limit_files)
    if args.run_llm:
        api_key = os.environ.get(args.llm_api_key_env)
        if not api_key:
            raise SystemExit(f"Missing API key environment variable: {args.llm_api_key_env}")
        llm_output = args.llm_output or (args.out_dir / "llm_decisions.internal.jsonl")
        run_llm_adjudication(
            candidates,
            out_path=llm_output,
            base_url=args.llm_base_url,
            api_key=api_key,
            model=args.llm_model,
            limit=args.llm_limit,
            sleep_seconds=args.llm_sleep,
            timeout=args.llm_timeout,
        )
        args.llm_decisions = llm_output
    if args.llm_decisions is not None:
        candidates = apply_llm_decisions(candidates, load_llm_decisions(args.llm_decisions))

    write_outputs(
        candidates,
        args.out_dir,
        write_internal=args.write_internal,
        write_safe=args.write_safe,
        write_llm_tasks=args.write_llm_tasks,
    )
    if args.write_splits:
        write_splits(candidates, args.out_dir, seed=args.seed, balanced=args.balanced, per_label=args.per_label)

    print(json.dumps(summarize(candidates), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
