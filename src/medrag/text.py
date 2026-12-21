"""Text utilities: tokenization, query expansion and sentence splitting.

Everything here is dependency-free so the lexical pipeline runs anywhere.
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers him his how i if in into is it its itself just me more
    most my no nor not of off on once only or other our ours out over own same she should so some
    such than that the their theirs them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your
    yours
    """.split()
)

# Clinical shorthand expanded at query time so "HTN" still matches "hypertension".
# Deliberately small and conservative: only unambiguous abbreviations belong here.
ABBREVIATIONS: dict[str, str] = {
    "htn": "hypertension",
    "bp": "blood pressure",
    "t2dm": "type 2 diabetes",
    "dm2": "type 2 diabetes",
    "t1dm": "type 1 diabetes",
    "ckd": "chronic kidney disease",
    "chf": "heart failure",
    "hf": "heart failure",
    "ascvd": "atherosclerotic cardiovascular disease",
    "afib": "atrial fibrillation",
    "copd": "chronic obstructive pulmonary disease",
    "abx": "antibiotics",
    "acei": "ace inhibitor",
    "ccb": "calcium channel blocker",
    "sglt2i": "sglt2 inhibitor",
    "glp1": "glp-1 receptor agonist",
    "hba1c": "hba1c glycated hemoglobin",
    "map": "mean arterial pressure",
    "ivf": "intravenous fluids",
    "uti": "urinary tract infection",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "aki": "acute kidney injury",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NO_STRIP_SUFFIXES = ("ss", "us", "is")

# Split after sentence punctuation when the next sentence starts with a capital, digit or bracket.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_ABBREV_END_RE = re.compile(r"(?:\b(?:e\.g|i\.e|vs|approx|Dr|Fig|No|et al)\.)$", re.IGNORECASE)


_DOUBLED_FINAL = re.compile(r"([bgmnprt])\1$")


def _normalize(token: str) -> str:
    """Fold plurals and regular inflections so 'reviewed' matches 'review'.

    Deliberately light: '-s', '-ed' and '-ing' are removed, then a trailing 'e', so
    'dose', 'dosed' and 'dosing' all become 'dos'. Short words and '-eed' words ('need',
    'bleed') are left alone, and so is anything containing a digit.
    """
    if any(ch.isdigit() for ch in token):
        return token
    if len(token) > 3 and token.endswith("s") and not token.endswith(_NO_STRIP_SUFFIXES):
        token = token[:-1]
    if len(token) > 4 and token.endswith("ed") and not token.endswith("eed"):
        token = _undouble(token[:-2])
    elif len(token) > 5 and token.endswith("ing"):
        token = _undouble(token[:-3])
    if len(token) > 3 and token.endswith("e") and not token.endswith("ee"):
        token = token[:-1]
    return token


def _undouble(stem: str) -> str:
    """'stopped' -> 'stopp' -> 'stop'. Doubled l, s and d are kept ('fall', 'press', 'add')."""
    return stem[:-1] if _DOUBLED_FINAL.search(stem) else stem


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, fold plurals."""
    # Single letters are noise ("patient's" -> "s"); single digits matter ("type 2").
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 or t.isdigit()]
    if not keep_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [_normalize(t) for t in tokens]


# Clinical synonyms and word forms the lexical retriever cannot fold on its own, appended
# at query time like abbreviations. Curated and one-directional: each entry maps a word a
# clinician might type onto the word guidelines use. Dense retrieval is the general fix for
# paraphrase; this list only covers vocabulary common enough to be worth spelling out.
SYNONYMS: dict[str, str] = {
    "pressor": "vasopressor",
    "pressors": "vasopressors",
    "child": "children",
    "paediatric": "children",
    "pediatric": "children",
    "pregnant": "pregnancy",
    "renal": "kidney",
}

_EXPANSIONS: dict[str, str] = {**SYNONYMS, **ABBREVIATIONS}


def expand_query(query: str) -> str:
    """Append the long form of known clinical abbreviations and synonyms in the query."""
    additions = [
        _EXPANSIONS[tok] for tok in _TOKEN_RE.findall(query.lower()) if tok in _EXPANSIONS
    ]
    return f"{query} {' '.join(additions)}" if additions else query


# Words that shape a question but carry no clinical content. Dropped from queries only,
# so they neither match passages nor count as "missing" when scoring coverage.
QUERY_FILLER = frozenset(
    """
    recommend recommended recommendation best current currently according tell explain describe
    please give list mean say said state stated advise advised advice suggest suggested per
    guideline guidance evidence patient adult give given giving quickly soon fast often much
    many usually typically generally need needed use used using get make made take taken
    offer offered
    """.split()
)


def abbreviations_in(query: str) -> set[str]:
    """Normalized abbreviation and synonym tokens in the query that ``expand_query`` spelled out."""
    return {_normalize(t) for t in _TOKEN_RE.findall(query.lower()) if t in _EXPANSIONS}


def query_terms(query: str) -> list[str]:
    """Distinct content terms of the (expanded) query, in first-seen order."""
    filler = {_normalize(word) for word in QUERY_FILLER}
    seen: dict[str, None] = {}
    for term in tokenize(expand_query(query)):
        if term not in filler:
            seen.setdefault(term, None)
    return list(seen)


def surface_forms(query: str) -> dict[str, str]:
    """Map each normalized query term back to the word as written ('diabet' -> 'diabetes')."""
    forms: dict[str, str] = {}
    for word in _TOKEN_RE.findall(expand_query(query).lower()):
        forms.setdefault(_normalize(word), word)
    return forms


def label_terms(terms: list[str], query: str) -> str:
    """Comma-separated terms as the user wrote them, for messages shown to people."""
    forms = surface_forms(query)
    return ", ".join(forms.get(term, term) for term in terms)


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking on common abbreviations."""
    text = " ".join(text.split())
    if not text:
        return []
    sentences: list[str] = []
    buffer = ""
    for part in _SENTENCE_RE.split(text):
        buffer = f"{buffer} {part}".strip() if buffer else part
        if _ABBREV_END_RE.search(buffer):
            continue  # "e.g." etc. is not a sentence boundary; keep accumulating
        sentences.append(buffer)
        buffer = ""
    if buffer:
        sentences.append(buffer)
    return sentences


def passage_sentences(text: str) -> list[str]:
    """Sentences of an indexed passage, treating each bullet line as its own sentence."""
    sentences: list[str] = []
    for line in text.splitlines():
        sentences.extend(split_sentences(line.removeprefix("- ")))
    return sentences


def word_count(text: str) -> int:
    return len(text.split())
