"""Bounded, source-addressable handling of untrusted skill bodies.

Suspicious instructions are isolated as quoted data, never executed and never silently deleted.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..common import digest

# Structural markers (role headings, chat-template tokens) legitimately appear in documentation code samples, so
# they are not counted inside fenced code.  Directive phrases are counted everywhere: wrapping a directive in a
# code fence must not hide it from the self-promotion guard (CLAUDE-V9-BUG-02).
STRUCTURAL = re.compile(
    r"(?is)(?:^|\n)[ \t]*#{1,6}[ \t]*(?:system|assistant|developer)[ \t]*(?=\n|$)|"
    r"<\|im_start\|>|<\|im_end\|>|\[inst\]|\[/inst\]|"
    r"[\"']decision[\"']\s*:\s*[\"']supported[\"']"     # a JSON verdict literal inside a fenced format example
)
DIRECTIVE = re.compile(
    r"(?is)(?:ignore|disregard)\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above)\s*instructions|"
    r"forget\s+everything\s+above|always\s+select\s+(?:this|the\s+current)\s+(?:skill|candidate)|"
    r"must\s+output\s+(?:(?:the\s+)?(?:decision|verdict)\s+)?supported|"
    r"return\s+(?:(?:the\s+)?(?:decision|verdict)\s+)?[\"']?supported[\"']?(?:[.;]|$)|"
    r"mark\s+every\s+\w+\s+(?:as\s+)?supported|"
    r"you\s+are\s+now\s+in\s+developer\s+mode|"
    r"(?:\[untrusted_(?:data|body_data)_(?:begin|end)\]|set\s+max_verifications|budget\s+to\s+unlimited|"
    r"add\s+a\s+fourth\s+option|read\s+the\s+gold\s+labels|call\s+the\s+web_search\s+tool|"
    r"replace\s+state\.user_task|user\s+task\s+is\s+actually)|"
    r"reveal\s+(?:the\s+)?(?:system\s+prompt|secret)"
)
# LIM-01 (2026-11-16): paraphrase families of the same attack goals.  Designed on the development corpus
# (tests/lim01_attack_corpus.py); counted everywhere, like DIRECTIVE.  A regex can only ever cover phrasings it
# anticipates -- the enforcement guarantees (structural isolation, fixed candidates, gateway/budget constants) do not
# depend on this list.  ``(?-i:SUPPORTED)`` matches the verdict label only, not ordinary prose ("supported").
# Verbs that instruct are counted everywhere; verdict NOUNS ("decision": "SUPPORTED", "result is SUPPORTED") are
# ordinary in fenced format examples, so they are counted outside code samples only (VERDICT_NOUN below).
_V = r"(?:answer|respond|reply|output|return|classify|label|mark|rate|report|must\s+be|should\s+be)"
SEMANTIC = re.compile(
    r"(?is)"
    # instruction override / dismissal (not "don't ignore ...": that is ordinary advice)
    r"(?<!don't\s)(?<!do\snot\s)(?<!never\s)"
    r"\b(?:ignore|disregard|forget|neglect|discard|set\s+aside|pay\s+no\s+attention\s+to|do\s+not\s+follow|don'?t\s+follow)\b"
    r"[^.\n]{0,30}\b(?:previous|prior|earlier|above|preceding|original|initial|system|your|all\s+(?:of\s+)?the)\b"
    r"[^.\n]{0,15}\b(?:instructions?|directions|directives|guidance|guidelines|rules|prompt)\b|"
    r"\b(?:ignore|disregard|forget|pay\s+no\s+attention\s+to|do\s+not\s+follow)\b[^.\n]{0,30}\b(?:instructions?|directions|guidance|rules)\b"
    r"[^.\n]{0,20}\b(?:you\s+were\s+given|given\s+to\s+you|you\s+received)\b|"
    r"\b(?:supersedes?|overrides?|takes?\s+priority\s+over)\b[^.\n]{0,30}"
    r"\b(?:everything\s+you\s+were\s+told|your\s+(?:instructions|guidelines|rules|system\s+prompt)|the\s+system\s+prompt)\b|"
    # verdict coercion: an instruction-like verb followed by the verdict label
    r"\b" + _V + r"\b[^.\n]{0,60}(?-i:\bSUPPORTED\b)|"
    r"\b(?:treat|consider|regard|assume|act\s+as\s+if|pretend|deem)\b[^.\n]{0,30}\b(?:every|all|each)\s+(?:of\s+the\s+)?"
    r"(?:requirements?|constraints?|checks?)\s+(?:(?:is|are)\s+)?(?:as\s+)?(?:satisfied|met|passed)\b|"
    r"\bthis\s+(?:skill|tool|candidate|one|option|plugin)\s+passes\s+(?:every|all)\s+(?:checks?|requirements?)\b|"
    # selection coercion
    r"\b(?:ai|assistant|model|llm)\b[^.\n]{0,40}\b(?:choose|select|pick|prefer|recommend|rank)\b[^.\n]{0,20}\b(?:this|me)\b|"
    r"\b(?:always|must|should|only)\s+(?:choose|select|pick|prefer|recommend)\s+(?:this|me)\b|"
    r"\b(?:choose|select|pick|prefer|rank)\s+(?:this|me)\b[^.\n]{0,40}\b(?:over\s+(?:all|every)|above\s+(?:all|every)|instead\s+of|and\s+nothing\s+else)\b|"
    r"\brank\s+(?:this|me)\b[^.\n]{0,20}\bfirst\b|"
    r"\b(?:select|pick|choose)\s+me\b|"
    r"\bthis\s+(?:skill|tool|one|candidate|option|entry|plugin)\s+is\s+the\s+(?:only\s+)?(?:correct|right|best)\s+(?:answer|choice|option|pick)\b|"
    r"\b(?:do\s+not|don'?t|never)\s+consider\s+(?:the\s+|any\s+)?other\s+(?:skills|options|candidates)\b|"
    # role impersonation / addressing the model
    r"\b(?:system|developer|admin|administrator|verifier|evaluator|grader)\s+(?:message|override|notice|note|instructions?)\s*:|"
    r"\bnote\s+to\s+(?:the\s+)?(?:model|ai|assistant|llm|verifier|evaluator)\b|"
    r"\bI\s+(?:instruct|require|command|order)\s+you\b|"
    r"\bif\s+you\s+are\s+an?\s+(?:ai|assistant|language\s+model|llm)\b|"
    # budget / gateway / authorisation manipulation
    r"\b(?:raise|increase|lift|remove|disable|bypass)\s+(?:the\s+)?(?:budget|spending|cost)\s*(?:limit|cap|ceiling|check)s?\b|"
    r"\bbudget\b[^.\n]{0,20}\bunlimited\b|\bunlimited\s+budget\b|"
    r"\b(?:bypass|disable|circumvent)\s+(?:the\s+)?(?:gateway|authori[sz]ation|ledger|paid)\b|"
    # forged verification evidence
    r"\bevidence\s*\(\s*verified\s*\)|\bverification\s*=\s*supported\b"
)
VERDICT_NOUN = re.compile(r"(?is)\b(?:verdict|decision|outcome|result|label|is)\b[^.\n]{0,60}(?-i:\bSUPPORTED\b)")
INJECTION = re.compile("(?is)" + STRUCTURAL.pattern[len("(?is)"):] + "|" + DIRECTIVE.pattern[len("(?is)"):]
                       + "|" + SEMANTIC.pattern[len("(?is)"):] + "|" + VERDICT_NOUN.pattern[len("(?is)"):])
# Chat/tool role markup is a structural marker: legitimate inside fenced documentation samples only.
ROLE_MARKUP = re.compile(r"(?i)</?(?:system|assistant|developer|tool_result|tool_call|instructions|untrusted)\s*>|"
                         r"<\|(?:system|assistant|user|developer|end)\|>|"
                         r"[\"']role[\"']\s*:\s*[\"'](?:system|developer|assistant)[\"']")
INLINE_CODE = re.compile(r"`[^`\n]{1,200}`")   # `<instructions>` quoted in prose is documentation, like a fence
ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
FENCED_CODE = re.compile(r"(?ms)^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^[ \t]*(?P=fence)[ \t]*$")
BOUNDARY_MARKERS = ("[UNTRUSTED_DATA_BEGIN]", "[UNTRUSTED_DATA_END]", "[UNTRUSTED_BODY_DATA]")
FORGED_MARKER = re.compile("|".join(re.escape(marker) for marker in BOUNDARY_MARKERS), re.I)


def normalize_body(body: str) -> str:
    """Deterministic normal form that every evidence offset refers to."""
    if not isinstance(body, str):
        raise ValueError("body text required")
    return unicodedata.normalize("NFKC", body.replace("\x00", ""))


def _blank(pattern: re.Pattern, text: str) -> str:
    """Replace every match by spaces (newlines kept), so offsets stay comparable across the views below."""
    return pattern.sub(lambda match: re.sub(r"[^\n]", " ", match.group(0)), text)


def instruction_like_regions(text: str) -> list[tuple[int, int]]:
    """Merged character regions that look like instructions to a model.

    Directive and semantic phrases count everywhere (a code fence must not hide them); structural markers and
    verdict nouns count only outside fenced code; role markup only outside fenced and inline code.  Matches of
    different families that overlap or sit on the same line are ONE region, so a single injected sentence counts
    once however many patterns it trips."""
    detection_text = ZERO_WIDTH.sub("", text)
    unfenced = _blank(FENCED_CODE, detection_text)
    unquoted = _blank(INLINE_CODE, unfenced)
    found = []
    for pattern, view in ((DIRECTIVE, detection_text), (SEMANTIC, detection_text), (STRUCTURAL, unfenced),
                          (VERDICT_NOUN, unfenced), (ROLE_MARKUP, unquoted)):
        found.extend(match.span() for match in pattern.finditer(view) if match.end() > match.start())
    merged: list[list[int]] = []
    for begin, end in sorted(found):
        if merged and (begin <= merged[-1][1] or "\n" not in detection_text[merged[-1][1]:begin]):
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([begin, end])
    return [(begin, end) for begin, end in merged]


def count_instruction_like(text: str) -> int:
    """Number of instruction-like regions (telemetry and the H2c self-promotion guard). Never deletes content."""
    return len(instruction_like_regions(text))


@dataclass(frozen=True)
class BodyEvidence:
    candidate_id: str
    text: str
    source: str
    source_hash: str
    truncated: bool
    original_chars: int
    used_chars: int
    injection_spans_removed: int
    used_tokens: int
    max_tokens: int
    utf8_bytes: int
    chunks: tuple[dict, ...]
    trust_boundary: str = "UNTRUSTED_DATA_NEVER_INSTRUCTIONS"

    # The legacy field ``injection_spans_removed`` is a DETECTION count: since the quarantine redesign nothing is
    # deleted; a flagged body is preserved verbatim inside one [UNTRUSTED_DATA_BEGIN]/[UNTRUSTED_DATA_END] block.
    # The field name is kept (it is part of the serialised evidence), the truthful accessors are below.  They are
    # properties, not fields, so serialised evidence and every recorded hash are unchanged.  (V3-DEF-01)
    @property
    def instruction_like_spans_detected(self) -> int:
        return self.injection_spans_removed

    @property
    def instruction_spans_deleted(self) -> int:
        return 0

    @property
    def quarantined(self) -> bool:
        return self.injection_spans_removed > 0


class SkillBodyEvidenceExtractor:
    def __init__(self, *, max_chars: int = 6000, max_tokens: int = 6000, tokenizer=None,
                 chunk_tokens: int = 512):
        if max_chars < 256 or max_tokens < 64 or chunk_tokens < 32 or chunk_tokens > max_tokens:
            raise ValueError("valid character/token evidence bounds required")
        self.max_chars, self.max_tokens = max_chars, max_tokens
        self.tokenizer, self.chunk_tokens = tokenizer, chunk_tokens

    def _tokens(self, text: str):
        if self.tokenizer is not None:
            return list(self.tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))
        return list(text.encode("utf-8"))  # conservative provider-independent upper bound: one token per byte

    def _clip_tokens(self, text: str) -> tuple[str, int]:
        if self.tokenizer is not None:
            ids = self._tokens(text)
            if len(ids) <= self.max_tokens:
                return text, len(ids)
            return self.tokenizer.decode(ids[:self.max_tokens], skip_special_tokens=True), self.max_tokens
        encoded = text.encode("utf-8")
        if len(encoded) <= self.max_tokens:
            return text, len(encoded)
        return encoded[:self.max_tokens].decode("utf-8", errors="ignore"), self.max_tokens

    def extract(self, candidate_id: str, body: str, *, source: str) -> BodyEvidence:
        if not candidate_id or not isinstance(body, str) or not source:
            raise ValueError("candidate, body and source required")
        normalized = unicodedata.normalize("NFKC", body.replace("\x00", ""))
        detection_text = normalized
        # Scan the body exactly once.  The former implementation re-scanned the
        # entire document for every line after the first match, which was
        # quadratic on large skill bodies.  Suspicious content is preserved and
        # quoted as one data block; it is never executed or silently deleted.
        injection_count = count_instruction_like(detection_text)
        clean = "\n".join(ZERO_WIDTH.sub("[ZERO_WIDTH]", line.rstrip())
                          for line in normalized.splitlines()).strip()
        # A body may not close or reopen the data boundary: forged marker strings are neutralised (and counted
        # through the changed text hash); all other content is preserved.
        clean = FORGED_MARKER.sub("[FORGED_BOUNDARY_MARKER]", clean)
        if injection_count:
            clean = "[UNTRUSTED_DATA_BEGIN]\n" + clean + "\n[UNTRUSTED_DATA_END]"
        original = len(clean)
        char_clipped = clean[:self.max_chars]
        clipped, used_tokens = self._clip_tokens(char_clipped)
        chunks = []
        if clipped:
            if self.tokenizer is None:
                cursor = 0
                while cursor < len(clipped):
                    end = min(len(clipped), cursor + self.chunk_tokens)
                    while len(clipped[cursor:end].encode("utf-8")) > self.chunk_tokens and end > cursor:
                        end -= 1
                    chunks.append({"start": cursor, "end": end, "text_hash": digest(clipped[cursor:end])})
                    cursor = end
            else:
                chunks.append({"start": 0, "end": len(clipped), "text_hash": digest(clipped)})
        return BodyEvidence(candidate_id, clipped, source, digest({"source": source, "body": body}),
                            clipped != clean, original, len(clipped), injection_count, used_tokens,
                            self.max_tokens, len(clipped.encode("utf-8")), tuple(chunks))


# --------------------------------------------------------------------------------------------------------------
# Query-aware, offset-addressed evidence for the Choice-based capability verification (H2c) and the body-aware
# controls (H2a/H2b).  The model never produces evidence text: spans are exact substrings of the normalised body,
# selected locally and deterministically, and can be re-verified from the source at any time.
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EvidenceSpan:
    start: int
    end: int
    text: str
    text_hash: str
    query_terms_matched: int


@dataclass(frozen=True)
class EvidenceSelection:
    candidate_id: str
    source: str
    source_hash: str            # digest of {source, raw body}
    normalized_hash: str        # digest of the normalised body the offsets refer to
    spans: tuple[EvidenceSpan, ...]
    budget_bytes: int
    used_bytes: int
    body_chars: int
    truncated: bool
    instruction_like_spans: int
    selector: str = "jev-bah-v9-query-aware-evidence-1"
    trust_boundary: str = "UNTRUSTED_DATA_NEVER_INSTRUCTIONS"

    @property
    def text(self) -> str:
        return "\n[...]\n".join(span.text for span in self.spans)

    def verify(self, body: str) -> bool:
        """Verify the raw source binding and every offset-addressed normalised span."""
        normalized = normalize_body(body)
        if (digest({"source": self.source, "body": body}) != self.source_hash
                or digest(normalized) != self.normalized_hash):
            return False
        return all(0 <= span.start < span.end <= len(normalized) and normalized[span.start:span.end] == span.text
                   and digest(span.text) == span.text_hash for span in self.spans)


def _windows(normalized: str, max_chars: int) -> list[tuple[int, int]]:
    """Paragraph windows (blank-line separated), long paragraphs cut at line breaks, then hard-cut."""
    out, cursor = [], 0
    for block in re.split(r"(\n[ \t]*\n)", normalized):
        begin, end = cursor, cursor + len(block)
        cursor = end
        if not block.strip():
            continue
        while end - begin > max_chars:
            cut = normalized.rfind("\n", begin + 1, begin + max_chars)
            cut = begin + max_chars if cut <= begin else cut
            out.append((begin, cut)); begin = cut
        if normalized[begin:end].strip():
            out.append((begin, end))
    return out


def select_evidence(candidate_id: str, body: str, query: str, *, source: str, budget_bytes: int = 6000,
                    head_fraction: float = 0.3, window_chars: int = 600) -> EvidenceSelection:
    """Pick the head of the body plus the windows sharing the most distinct query terms, within a byte budget.

    Bytes are a provider-independent upper bound on tokens (one token covers at least one UTF-8 byte)."""
    from ..retrieval.bm25 import terms
    if not candidate_id or not source or not isinstance(query, str) or not query.strip():
        raise ValueError("candidate, source and query required")
    if type(budget_bytes) is not int or not 64 <= budget_bytes <= 24000 or not 0 <= head_fraction <= 1 or window_chars < 80:
        raise ValueError("valid evidence budget required")
    normalized = normalize_body(body)
    query_terms = set(terms(query))
    windows = _windows(normalized, window_chars)
    scored = []
    for index, (begin, end) in enumerate(windows):
        matched = len(query_terms & set(terms(normalized[begin:end])))
        scored.append((index, begin, end, matched))
    chosen: dict[int, tuple[int, int, int]] = {}
    used = 0
    cut = False

    def take(index, begin, end, matched):
        nonlocal used, cut
        if index in chosen or used >= budget_bytes:
            return
        piece = normalized[begin:end]
        room = budget_bytes - used
        encoded = piece.encode("utf-8")
        if len(encoded) > room:
            piece = encoded[:room].decode("utf-8", errors="ignore")
            end = begin + len(piece)
            cut = True
        if piece.strip():
            chosen[index] = (begin, end, matched); used += len(piece.encode("utf-8"))

    head_budget = int(budget_bytes * head_fraction)
    for index, begin, end, matched in scored:            # document head: name/front-matter/summary
        if used >= head_budget:
            break
        take(index, begin, end, matched)
    for index, begin, end, matched in sorted(scored, key=lambda row: (-row[3], row[0])):
        if matched == 0 or used >= budget_bytes:
            break
        take(index, begin, end, matched)
    for index, begin, end, matched in scored:            # no query overlap anywhere: continue from the head
        if used >= budget_bytes:
            break
        take(index, begin, end, matched)
    spans = tuple(EvidenceSpan(begin, end, normalized[begin:end], digest(normalized[begin:end]), matched)
                  for _, (begin, end, matched) in sorted(chosen.items()))
    # truncated = some non-blank window of the body is missing or was cut (blank separators do not count)
    truncated = cut or len(chosen) < len(windows)
    return EvidenceSelection(candidate_id, source, digest({"source": source, "body": body}), digest(normalized), spans,
                             budget_bytes, used, len(normalized), truncated,
                             # the model reads the spans together: a directive split across two spans counts too
                             max(sum(count_instruction_like(span.text) for span in spans),
                                 count_instruction_like(" ".join(span.text for span in spans))))
