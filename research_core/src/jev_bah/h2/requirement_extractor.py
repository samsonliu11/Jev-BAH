"""REQUIREMENT_EXTRACTOR_V1 - versioned, provenance-carrying capability-requirement extraction from a task query.

Why the R7 extractor failed (audit F4): ``provider.typesafe_direct.semantic_requirements`` returned every query term
minus 99 action/context words, so "our", "new", "can", "then" became "required capabilities" and no skill could ever
satisfy an all-requirements gate.

Architecture (no ad-hoc blacklist of offending words):
1. Tokenise with character offsets; split into clauses at sentence punctuation, semicolons and contrastive "but".
2. A requirement candidate must be a *technical entity*: a member of the typed entity lexicon (formats, languages,
   data stores, platforms, frameworks, services) or a token with technical morphology (internal digit, "+", "#",
   ".", or mixed-case / all-caps acronym).  Closed-class words (determiners, pronouns, prepositions, conjunctions,
   auxiliaries, quantifiers, discourse adverbs) are a finite linguistic category and can never be entities, so
   grammatical words cannot become capabilities by construction.
3. Construction rules decide the requirement type:
     HARD       entity in a constraint construction (object of a capability verb, technology preposition
                "in/with/using/to/from/into/via/for/on", artifact modifier "<X> script|file|app|...", or a mandate cue)
                - typed-lexicon entities are HARD unless a scope rule below applies.
     OPTIONAL   a preference cue in the same comma-delimited segment ("preferably", "ideally", "if possible", ...).
     CONTEXT    an environment cue in the same clause ("currently", "already", "we use", "existing", ...).
     NEGATED    a negation cue governing the entity within the clause ("without", "not", "no", "avoid", "instead of",
                "rather than", "except", "don't use") -> polarity FORBIDDEN.
     UNCERTAIN  a morphology-only entity (acronym, versioned token, ...) not in the typed lexicon: kept for the
                trace, never treated as hard - morphology alone cannot tell "PostgreSQL" from "PR" or "API".
4. Every requirement records id, canonical text, evidence span (query offsets), polarity, type, extraction method and
   confidence = "UNKNOWN" (no probability is invented; the extractor is rule-based and unvalidated).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

VERSION = "jev-bah-h2-requirement-extractor-1"

TYPE_ORDER = ("HARD", "CONTEXT", "OPTIONAL", "UNCERTAIN")       # strongest first when an entity repeats

# --- closed-class lexical categories (English function words; finite by definition) -------------------------------
CLOSED_CLASS = frozenset("""
a an the this that these those some any each every either neither no all both few many much more most other another such
i me my mine we us our ours you your yours he him his she her hers it its they them their theirs who whom whose which what
myself ourselves yourself yourselves itself themselves
in on at by for with without from to into onto upon of off over under about above below between among through during
before after since until till via per across along around against toward towards within like unlike than as
and or nor but so yet if then else when whenever while whereas although though because unless whether once
is am are was were be been being do does did done doing have has had having will would shall should can could may might
must ought need needs not never also just only even still already very quite rather really too again further here there
now currently instead thus however therefore hence please
""".split())

# --- typed technical-entity lexicon (positive list of things a skill can support; canonical -> type) -----------------
ENTITY_TYPES = {
    "FORMAT": """csv tsv json jsonl ndjson yaml toml xml html markdown pdf docx xlsx xls pptx odt rtf epub svg png
                 jpeg gif webp tiff heic mp3 mp4 wav flac mkv webm parquet avro orc ics vcf geojson kml protobuf
                 latex utf-8 ascii base64 zip tar gzip""",
    "LANGUAGE": """python javascript typescript java kotlin swift rust golang ruby php scala c++ c# haskell elixir erlang
                   bash zsh powershell sql graphql lua perl dart julia matlab fortran cobol solidity objective-c
                   clojure ocaml f# groovy""",
    "DATA_STORE": """postgresql mysql mariadb sqlite mongodb redis cassandra dynamodb elasticsearch opensearch neo4j
                     bigquery snowflake redshift clickhouse supabase firebase firestore s3 duckdb pinecone weaviate
                     qdrant chroma milvus""",
    "PLATFORM": """docker kubernetes helm terraform ansible aws gcp azure linux windows macos ios android wasm
                   cloudflare vercel netlify heroku github gitlab bitbucket jenkins circleci git nginx apache
                   kafka rabbitmq airflow spark hadoop ec2 ecs fargate""",
    "FRAMEWORK": """react vue angular svelte next.js nuxt django flask fastapi rails laravel spring express node.js
                    deno bun webpack vite turbopack rollup babel jest pytest playwright cypress selenium tailwind
                    bootstrap pandas numpy scipy pytorch tensorflow keras jax scikit-learn langchain llamaindex
                    jupyter streamlit gradio electron flutter unity unreal graphene prisma sqlalchemy""",
    "SERVICE": """excel slack jira notion stripe shopify quickbooks salesforce hubspot figma openai anthropic zapier
                  twilio sendgrid mailchimp discord telegram whatsapp gmail outlook trello asana confluence sentry
                  datadog grafana prometheus""",
}
ALIASES = {"postgres": "postgresql", "psql": "postgresql", "k8s": "kubernetes", "js": "javascript",
           "ts": "typescript", "py": "python", "yml": "yaml", "jpg": "jpeg", "md": "markdown", "nodejs": "node.js",
           "node": "node.js", "nextjs": "next.js", "webassembly": "wasm", "mongo": "mongodb", "tf": "terraform",
           "sklearn": "scikit-learn", "gh": "github", "mssql": "sql", "es": "elasticsearch", "htm": "html",
           "tex": "latex", "jsonlines": "jsonl", "golang": "golang"}
# Excluded as polysemous (v1 review, disclosed in H2B_REQUIREMENT_REDESIGN.md): "doc" (documentation vs .doc),
# "lambda" (language construct vs AWS Lambda), "go"/"r"/"c" (ordinary words / single letters).
ENTITY_TYPE = {term: kind for kind, words in ENTITY_TYPES.items() for term in words.split()}

CAPABILITY_VERBS = frozenset("""support supports supporting read reads reading write writes writing parse parses parsing
convert converts converting export exports exporting import imports importing generate generates generating create
creates creating build builds building deploy deploys deploying migrate migrates migrating handle handles handling
process processes processing query queries querying load loads loading save saves saving extract extracts extracting
render renders rendering upload uploads uploading download downloads downloading send sends sending integrate
integrates integrating connect connects connecting sync syncs syncing transform transforms transforming
analyze analyzes analyse analyses analyzing visualize visualizes edit edits editing merge merges split splits
compile compiles run runs running test tests testing""".split())
TECH_PREPOSITIONS = frozenset("in with using to from into via for on onto through".split())
ARTIFACT_NOUNS = frozenset("""script scripts file files app apps application applications project projects api apis
server servers database databases db cluster clusters pipeline pipelines component components function functions
endpoint endpoints schema schemas table tables query queries spreadsheet spreadsheets document documents report
reports notebook notebooks bot bots workflow workflows template templates package packages library libraries
service services container containers image images job jobs plugin plugins extension extensions sheet sheets""".split())
MANDATE_CUES = ("must", "required", "requires", "require", "need to", "needs to", "has to", "have to", "only in",
                "only with", "mandatory")
NEGATION_CUES = ("without", "not", "no", "never", "avoid", "avoiding", "instead of", "rather than", "except",
                 "excluding", "don't use", "do not use", "don't want", "do not want", "other than", "no longer")
PREFERENCE_CUES = ("preferably", "ideally", "if possible", "optionally", "optional", "nice to have", "would be nice",
                   "bonus", "if you can", "where possible")
CONTEXT_CUES = ("currently", "already", "we use", "we're using", "we are using", "existing", "used to", "previously",
                "at the moment", "right now", "our stack")

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#._-]*[A-Za-z0-9+#]|[A-Za-z0-9]")
_CLAUSE = re.compile(r"[.!?;:\n]+(?:\s+|$)|,?\s+\bbut\b\s+", re.I)
_MORPHOLOGY = re.compile(r"^(?=.*[A-Za-z])(?:.*[0-9+#].*|.*[a-z][A-Z].*|[A-Z]{2,6}s?|.+\.[a-z]{2,})$")


@dataclass(frozen=True)
class Requirement:
    requirement_id: str
    canonical: str
    span_start: int
    span_end: int
    span_text: str
    polarity: str             # REQUIRED | FORBIDDEN
    requirement_type: str     # HARD | OPTIONAL | CONTEXT | NEGATED | UNCERTAIN
    entity_type: str          # lexicon type or MORPHOLOGY
    method: str
    confidence: str = "UNKNOWN"
    extractor: str = VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def canonical(token: str) -> str:
    lowered = token.casefold().rstrip(".")
    return ALIASES.get(lowered, lowered)


def _clauses(query: str) -> list[tuple[int, int]]:
    out, cursor = [], 0
    for match in _CLAUSE.finditer(query):
        if match.start() > cursor:
            out.append((cursor, match.start()))
        cursor = match.end()
    if cursor < len(query):
        out.append((cursor, len(query)))
    return out


def _cue_before(text: str, cues, limit_words: int | None = None) -> bool:
    lowered = " " + re.sub(r"\s+", " ", text.casefold()) + " "
    if limit_words is not None:
        lowered = " " + " ".join(lowered.split()[-limit_words:]) + " "
    return any(re.search(r"(?<![\w'])" + re.escape(cue) + r"(?![\w'])", lowered) for cue in cues)


def _segment(query: str, clause: tuple[int, int], start: int, end: int) -> str:
    """The comma-delimited part of the clause that contains the entity (scope of preference cues)."""
    left = query.rfind(",", clause[0], start)
    right = query.find(",", end, clause[1])
    return query[(left + 1 if left >= 0 else clause[0]):(right if right >= 0 else clause[1])]


def _lookup(surface: str) -> tuple[str, str | None]:
    """Canonical form and lexicon type; tries the plural-stripped form ("PDFs") and hyphen parts ("CSV-Datei")."""
    name = canonical(surface)
    if name in ENTITY_TYPE:
        return name, ENTITY_TYPE[name]
    if name.endswith("s") and canonical(name[:-1]) in ENTITY_TYPE:
        return canonical(name[:-1]), ENTITY_TYPE[canonical(name[:-1])]
    for part in name.split("-"):
        part = canonical(part)
        if part in ENTITY_TYPE:
            return part, ENTITY_TYPE[part]
    return name, None


def _classify(query: str, clause: tuple[int, int], tokens: list, index: int, entity_type: str) -> tuple[str, str]:
    start, end = tokens[index].span()
    before = query[clause[0]:start]
    previous = [t.group(0).casefold() for t in tokens[max(0, index - 4):index]]
    following = tokens[index + 1].group(0).casefold() if index + 1 < len(tokens) and tokens[index + 1].start() < clause[1] else ""
    if _cue_before(before, NEGATION_CUES, limit_words=4):
        return "NEGATED", "NEGATION_SCOPE_4_TOKENS"
    if _cue_before(_segment(query, clause, start, end), PREFERENCE_CUES):
        return "OPTIONAL", "PREFERENCE_CUE_IN_SEGMENT"
    if _cue_before(before, CONTEXT_CUES):
        return "CONTEXT", "ENVIRONMENT_CUE_BEFORE_ENTITY"
    constructions = []
    if any(word in CAPABILITY_VERBS for word in previous):
        constructions.append("CAPABILITY_VERB_OBJECT")
    if previous and previous[-1] in TECH_PREPOSITIONS:
        constructions.append("TECH_PREPOSITION")
    if following in ARTIFACT_NOUNS:
        constructions.append("ARTIFACT_MODIFIER")
    if _cue_before(before, MANDATE_CUES):
        constructions.append("MANDATE_CUE")
    if entity_type == "MORPHOLOGY":
        return "UNCERTAIN", "MORPHOLOGY_ONLY_NOT_TYPED" + ("(" + "+".join(constructions) + ")" if constructions else "")
    return "HARD", "+".join(constructions) if constructions else "TYPED_LEXICON_ENTITY"


def extract_requirements(query: str) -> list[Requirement]:
    if not isinstance(query, str):
        raise TypeError("query text required")
    found: dict[tuple[str, str], Requirement] = {}
    for clause in _clauses(query):
        tokens = [t for t in _TOKEN.finditer(query, clause[0], clause[1])]
        for index, token in enumerate(tokens):
            surface = token.group(0)
            if surface.casefold() in CLOSED_CLASS:
                continue                                           # grammatical words are never capabilities
            name, entity_type = _lookup(surface)
            if entity_type is None:
                if not _MORPHOLOGY.match(surface) or surface.casefold() in CLOSED_CLASS:
                    continue
                entity_type = "MORPHOLOGY"
            kind, method = _classify(query, clause, tokens, index, entity_type)
            polarity = "FORBIDDEN" if kind == "NEGATED" else "REQUIRED"
            key = (name, polarity)
            candidate = Requirement("", name, token.start(), token.end(), surface, polarity, kind, entity_type,
                                    method)
            existing = found.get(key)
            if existing is None or (kind in TYPE_ORDER and existing.requirement_type in TYPE_ORDER
                                    and TYPE_ORDER.index(kind) < TYPE_ORDER.index(existing.requirement_type)):
                found[key] = candidate
    ordered = sorted(found.values(), key=lambda r: (r.span_start, r.canonical, r.polarity))
    return [Requirement(f"R{i + 1}", *list(asdict(r).values())[1:]) for i, r in enumerate(ordered)]


def hard_requirements(requirements) -> list[Requirement]:
    return [r for r in requirements if r.requirement_type == "HARD" and r.polarity == "REQUIRED"]
