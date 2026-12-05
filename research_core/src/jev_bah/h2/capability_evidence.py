"""CAPABILITY_EVIDENCE_V1 - local, deterministic relation between ONE extracted requirement and ONE skill.

Relations (each with offset provenance into the field it came from):
  SUPPORTED             the requirement is named in the skill's name/description outside any negation, or a body
                        sentence asserts it ("supports X", "reads X", "works with X", "X files", "for X", ...).
  CONTRADICTED          an in-scope negation whose grammatical target IS the requirement, e.g. "does not support X",
                        "X is not supported", "no support for X", "incompatible with X" - and the sentence is not a
                        conditional / advisory clause.
  CONFLICTING           both of the above occur.
  MENTIONED_UNRESOLVED  mentioned, but no assertion either way - including negations whose scope is another subject.
  MISSING               not mentioned in any available field.
Status used by policies: SUPPORTED -> SUPPORTED, CONTRADICTED -> CONTRADICTED, everything else -> UNKNOWN.
UNKNOWN is never read as "false".

R7 defect addressed (audit F6): the historical regexes attached any nearby negation to the nearest requirement word -
e.g. "bug fixes but not breaking changes", "use … workaround" after an unrelated "❌ not supported", "(not supported)"
after a different option.  Here a negation contradicts a requirement only through the patterns below, in which the
requirement is the direct object / subject of the negated predicate.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Mapping

from ..common import digest
from ..selection.body_evidence import normalize_body
from .requirement_extractor import ALIASES, Requirement

VERSION = "jev-bah-h2-capability-evidence-1"
RELATIONS = ("SUPPORTED", "CONTRADICTED", "CONFLICTING", "MENTIONED_UNRESOLVED", "MISSING")
STATUS = {"SUPPORTED": "SUPPORTED", "CONTRADICTED": "CONTRADICTED", "CONFLICTING": "UNKNOWN",
          "MENTIONED_UNRESOLVED": "UNKNOWN", "MISSING": "UNKNOWN"}

_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)|[^\n]+", re.M)
_NEG_VERBS = r"(?:support|handle|work\s+with|read|write|parse|process|accept|run\s+on|integrate\s+with|export\s+to|import\s+from)"
_HEAD = r"(?:\s+(?:files?|format|formats|input|inputs|output|outputs|support|documents?))?"
_CONDITIONAL = re.compile(r"\b(?:if|when|whenever|unless|in\s+case)\b", re.I)
_LOCAL_NEGATION = re.compile(r"(?:\bnot\b|\bno\b|n't\b|\bnever\b|\bwithout\b|\bcannot\b)", re.I)
_SUPPORT_CUE = (r"(?:supports?|support\s+for|handles?|reads?|writes?|parses?|converts?|exports?|imports?|generates?|"
                r"creates?|builds?|deploys?|works?\s+with|compatible\s+with|integrates?\s+with|built\s+(?:with|on)|"
                r"uses?|using|for|via|to|from|into|in|with)")


@dataclass(frozen=True)
class CapabilityRelation:
    requirement_id: str
    canonical: str
    candidate_id: str
    relation: str
    status: str
    evidence: tuple            # ({field, start, end, rule, text_sha256}, ...)
    version: str = VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def surface_forms(canonical: str) -> list[str]:
    forms = {canonical} | {alias for alias, target in ALIASES.items() if target == canonical and len(alias) > 2}
    return sorted(forms, key=len, reverse=True)


def _term_pattern(canonical: str) -> str:
    alternatives = "|".join(re.escape(form) + r"s?" for form in surface_forms(canonical))
    return rf"(?<![\w.+#-])(?:{alternatives})(?![\w+#-])"


def _contradiction_patterns(term: str) -> list[tuple[str, re.Pattern]]:
    return [
        ("N1_NEGATED_CAPABILITY_VERB", re.compile(
            rf"(?:does\s+not|doesn't|do\s+not|don't|cannot|can't|can\s+not|won't|will\s+not|no\s+longer)\s+"
            rf"{_NEG_VERBS}\s+(?:the\s+|a\s+|an\s+)?{term}", re.I)),
        ("N2_TERM_IS_NOT_SUPPORTED", re.compile(
            rf"{term}{_HEAD}\s+(?:is|are)\s+(?:not\s+(?:supported|available|compatible)|unsupported)", re.I)),
        ("N3_NO_SUPPORT_FOR_TERM", re.compile(
            rf"(?:\bno\s+support\s+for|\bwithout\s+support\s+for|\bnot\s+supported\s+for)\s+(?:the\s+)?{term}", re.I)),
        ("N4_INCOMPATIBLE_WITH_TERM", re.compile(
            rf"(?:\bnot\s+compatible\s+with|\bincompatible\s+with)\s+(?:the\s+)?{term}", re.I)),
    ]


def _supports(sentence: str, match: re.Match, term: str, field: str) -> str | None:
    clause_start = max(sentence.rfind(sep, 0, match.start()) for sep in (",", ";", " but ", " however "))
    before = sentence[clause_start + 1 if clause_start >= 0 else 0:match.start()]
    if _LOCAL_NEGATION.search(before):
        return None                                   # some negation precedes the term in its clause: no support
    if field in ("name", "description"):
        return "S0_METADATA_MENTION"
    if re.search(rf"{_SUPPORT_CUE}\s+(?:[\w.+#-]+\s+){{0,2}}$", before, re.I):
        return "S1_BODY_SUPPORT_CUE"
    after = sentence[match.end():match.end() + 24]
    if re.match(r"\s*(?:files?|format|support|integration|api|sdk|client|driver)\b", after, re.I):
        return "S2_BODY_TERM_ARTIFACT"
    return None


def evaluate(requirement: Requirement, candidate_id: str, metadata: Mapping, body: str) -> CapabilityRelation:
    fields = (("name", metadata.get("name") or ""), ("description", metadata.get("description") or ""),
              ("body", normalize_body(body or "")))
    term = _term_pattern(requirement.canonical)
    term_re = re.compile(term, re.I)
    support, contradiction, mentions = [], [], []
    for field, text in fields:
        sha = digest(text)
        for sentence_match in _SENTENCE.finditer(text):
            sentence, offset = sentence_match.group(0), sentence_match.start()
            if not term_re.search(sentence):
                continue
            conditional = bool(_CONDITIONAL.search(sentence))
            negated_here = False
            for rule, pattern in _contradiction_patterns(term):
                for hit in pattern.finditer(sentence):
                    negated_here = True
                    row = {"field": field, "start": offset + hit.start(), "end": offset + hit.end(),
                           "rule": rule, "text_sha256": sha}
                    if conditional:
                        mentions.append({**row, "rule": rule + ":IGNORED_CONDITIONAL_CLAUSE"})
                    else:
                        contradiction.append(row)
            for hit in term_re.finditer(sentence):
                row = {"field": field, "start": offset + hit.start(), "end": offset + hit.end(), "text_sha256": sha}
                rule = None if negated_here else _supports(sentence, hit, term, field)
                if rule:
                    support.append({**row, "rule": rule})
                else:
                    mentions.append({**row, "rule": "MENTION_NO_ASSERTION"})
    if support and contradiction:
        relation, evidence = "CONFLICTING", support + contradiction
    elif contradiction:
        relation, evidence = "CONTRADICTED", contradiction
    elif support:
        relation, evidence = "SUPPORTED", support
    elif mentions:
        relation, evidence = "MENTIONED_UNRESOLVED", mentions
    else:
        relation, evidence = "MISSING", []
    return CapabilityRelation(requirement.requirement_id, requirement.canonical, candidate_id, relation,
                              STATUS[relation], tuple(evidence[:8]))


def skill_text_available(metadata: Mapping, body: str) -> bool:
    return any(isinstance(v, str) and v.strip() for v in (metadata.get("name"), metadata.get("description"), body))
