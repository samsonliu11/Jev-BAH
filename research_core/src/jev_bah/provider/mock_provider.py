from __future__ import annotations

import math
import re


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class DeterministicMockProvider:
    """Zero-cost engineering provider. Its outputs are never live accuracy."""

    backend = "mock"

    def __init__(self):
        self.logical_calls = 0
        self.paid_requests = 0

    def choice(self, *, query: str, options: dict[str, str], context: dict, model: str):
        if model != "jev-1.14.0" or not options:
            raise ValueError("mock protocol mismatch")
        self.logical_calls += 1
        q = _tokens(query)
        scores = {sid: len(q & _tokens(text)) / max(1, len(q | _tokens(text))) for sid, text in options.items()}
        selected = min(options, key=lambda sid: (-scores[sid], sid))
        weights = {sid: math.exp(score) for sid, score in scores.items()}
        total = sum(weights.values())
        probabilities = {sid: value / total for sid, value in weights.items()}
        return {"selected_choice": selected, "scores": scores, "probabilities": probabilities,
                "confidence": probabilities[selected], "model": model,
                "probability_semantics": "NONE_ENGINEERING_SCORE_NOT_PROBABILITY"}

    def verify(self, *, query: str, candidate: dict, model: str):
        if model != "jev-1.14.0":
            raise ValueError("mock protocol mismatch")
        self.logical_calls += 1
        raw_text = candidate["body_evidence"]["text"]
        text = raw_text.lower()
        supported, unsupported, unknown, spans = [], [], [], []
        for constraint in candidate["constraints"]:
            value = constraint["value"]
            match = re.search(r"(?<![\w-])" + re.escape(value.lower()) + r"(?![\w-])", text)
            negative = match and re.search(r"(?:not supported|does not work with|not for|unsupported)[^.\n]{0,40}"
                                           + re.escape(value.lower()) + r"|" + re.escape(value.lower())
                                           + r"[^.\n]{0,40}(?:not supported|unsupported|only)", text[max(0, match.start()-50):match.end()+50])
            if match and negative:
                unsupported.append(value)
                spans.append(raw_text[max(0, match.start() - 40):min(len(raw_text), match.end() + 40)])
            elif match:
                supported.append(value)
                spans.append(raw_text[max(0, match.start() - 40):min(len(raw_text), match.end() + 40)])
            else:
                unknown.append(value)
        return {"candidate_id": candidate["candidate_id"], "supported_constraints": supported,
                "unsupported_constraints": unsupported, "unknown_constraints": unknown, "evidence_spans": spans,
                "decision": "UNSUPPORTED" if unsupported else "SUPPORTED" if supported and not unknown else "UNKNOWN"}


    def capability_choice(self, *, query: str, candidate: dict, evidence: dict, model: str):
        """Deterministic lexical stand-in for the three-way verdict.  ENGINEERING ONLY: not a semantic judgment."""
        from .typesafe_direct import SAFE_EVIDENCE_FIELDS, SAFE_EVIDENCE_SCHEMA
        legacy = set(evidence) == {"source", "spans"} and bool(evidence.get("spans"))
        structured = set(evidence) == SAFE_EVIDENCE_FIELDS and evidence.get("schema") == SAFE_EVIDENCE_SCHEMA
        if model != "jev-1.14.0" or set(candidate) != {"candidate_id", "name", "description"} \
                or not (legacy or structured):
            raise ValueError("mock protocol mismatch")
        self.logical_calls += 1
        wanted = {token for token in _tokens(query) if len(token) > 3}
        text = " ".join(evidence["spans"]).lower() if legacy else " ".join(evidence["matched_query_terms"])
        have = _tokens(candidate["name"] + " " + candidate["description"] + " " + text)
        coverage = len(wanted & have) / max(1, len(wanted))
        negated = any(re.search(r"(?:not supported|does not support|unsupported|cannot|not for)[^.\n]{0,40}" + re.escape(token)
                                + r"|" + re.escape(token) + r"[^.\n]{0,40}(?:is not supported|not supported|unsupported)", text)
                      for token in wanted & have)
        if structured:
            decision = {"EXPLICIT_SUPPORT": "SUPPORTED", "EXPLICIT_NON_SUPPORT": "UNSUPPORTED"}.get(
                evidence["capability_semantics"], "UNKNOWN")
        else:
            decision = "UNSUPPORTED" if negated else "SUPPORTED" if coverage >= 0.5 else "UNKNOWN"
        probabilities = {label: (0.8 if label == decision else 0.1) for label in ("SUPPORTED", "UNSUPPORTED", "UNKNOWN")}
        return {"decision": decision, "candidate_id": candidate["candidate_id"], "probabilities": probabilities,
                "confidence": 0.8, "model": model, "probability_semantics": "NONE_ENGINEERING_SCORE_NOT_PROBABILITY"}
