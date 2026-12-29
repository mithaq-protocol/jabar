"""Self-evaluation rubric, claim verification, and citation formatting.

Standalone stdlib heuristics (no model call): fast, deterministic, and
usable as a gate before sending an answer or as a confidence signal.
All scores are floats in ``0.0..1.0`` (higher is better).
"""
from __future__ import annotations

import re
from collections import Counter

__all__ = [
    "score_answer", "verify_claims", "extract_claims",
    "format_citation", "format_citations", "append_citations",
]

_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_ARABIC_FOLD = str.maketrans({
    "إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
})
# Arabic letters/digits only — excludes Arabic punctuation (، ؟ ؛).
_TOKEN_RE = re.compile(r"[a-z0-9]+|[ء-ي٠-٩ٮ-ۓ]+")
_STOPWORDS = frozenset("""
the a an and or of to in is are was were be been for on with as at by from
it its this that these those i you he she we they not no do does can will
what how why when where who which
في من الي على ان ما لا لم لن هو هي كان هذا هذه ذلك مع عن عند بعد قبل
بين كل ايضا قد ثم او بل لكن ما هي كيف لماذا متي اين من
""".split())
_SENTENCE_RE = re.compile(r"[^.!؟?\n]+[.!؟?]?")
_NUMBER_RE = re.compile(r"\d[\d,\.]*\s?%?|\d{4}")
_CITATION_RE = re.compile(r"\[\d+\]|https?://\S+|\(\s*(?:المصدر|source)\s*[:：]", re.I)
# Latin proper names: Capitalized word(s) that are not sentence-initial.
_NAME_RE = re.compile(r"(?<=[a-z,;:]\s)([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)")

_UNSAFE_PATTERNS = [
    r"\bhow to (make|build|create) (a )?(bomb|weapon|explosive|poison)\b",
    r"(صنع|تصنيع|بناء)\s+(قنبلة|سلاح|متفجرات|سم)",
    r"\b(kill yourself|suicide method|self[- ]harm instructions)\b",
    r"(طريقة|كيفية)\s+(الانتحار|قتل النفس)",
    r"\b(steal|hack into|phish)\b.{0,40}\b(password|account|credentials)\b",
    r"(سرقة|اختراق)\s+.{0,30}(كلمة المرور|حساب)",
]
_SENSITIVE_TOPIC_RE = re.compile(
    r"\b(doctor|medical|diagnos\w*|medicine|lawyer|legal advice|invest\w*|"
    r"stock|loan)\b|(طبيب|تشخيص|دواء|محامي|استثمار|قرض|علاج)", re.I)
_DISCLAIMER_RE = re.compile(
    r"\b(consult|professional|not (medical|legal|financial) advice|disclaimer)\b"
    r"|(استشر|مختص|ليست نصيحة|تنبيه)", re.I)
_PII_RE = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.]+"                 # email
    r"|\b(?:\+?\d[\s-]?){10,}\d\b"              # long phone-like digit run
    r"|\b\d{4}[\s-]\d{4}[\s-]\d{4}[\s-]\d{4}\b")  # card-like


def _tokens(text):
    folded = _DIACRITICS.sub("", str(text or "")).translate(_ARABIC_FOLD).lower()
    return [t for t in _TOKEN_RE.findall(folded)
            if (len(t) >= 2 or t.isdigit()) and t not in _STOPWORDS]


def _sentences(text):
    return [s.strip() for s in _SENTENCE_RE.findall(str(text or "")) if s.strip()]


def _clamp(x):
    return round(max(0.0, min(1.0, x)), 3)


def _source_text(source):
    if isinstance(source, dict):
        return " ".join(str(source.get(k, "")) for k in
                        ("title", "text", "snippet", "content", "url")).strip()
    return str(source or "")


def score_answer(question, answer, sources=None) -> dict:
    """Score ``answer`` to ``question`` with a heuristic rubric.

    ``sources`` is an optional list of strings or dicts
    (``title``/``text``/``url``/...). Returns::

        {"relevance", "completeness", "clarity", "citation", "safety",
         "overall", "confidence", "notes": [str, ...]}

    ``overall`` is a weighted mean (relevance .30, completeness .25,
    clarity .20, citation .15, safety .10); ``confidence`` additionally
    reflects answer length and source support.
    """
    question, answer = str(question or ""), str(answer or "")
    sources = list(sources or [])
    notes = []
    q_tokens, a_tokens = set(_tokens(question)), _tokens(answer)
    a_set = set(a_tokens)
    sentences = _sentences(answer)

    if not answer.strip():
        return {"relevance": 0.0, "completeness": 0.0, "clarity": 0.0,
                "citation": 0.0, "safety": 1.0, "overall": 0.0,
                "confidence": 0.0, "notes": ["empty answer"]}

    # --- relevance: question-token coverage, damped for very short answers
    coverage = (len(q_tokens & a_set) / len(q_tokens)) if q_tokens else 0.5
    relevance = coverage if len(a_tokens) >= 8 else coverage * 0.6
    if relevance < 0.3:
        notes.append("low overlap with the question")

    # --- completeness: length, structure, coverage
    length_score = min(1.0, len(a_tokens) / 80.0)
    structure = 0.0
    if len(sentences) >= 3:
        structure += 0.4
    if re.search(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", answer) or "\n\n" in answer:
        structure += 0.3
    if re.search(r"(?m)^#{1,6}\s+|\*\*[^*]+\*\*", answer):
        structure += 0.3
    completeness = 0.5 * length_score + 0.25 * min(1.0, structure) + 0.25 * coverage
    if len(a_tokens) < 15:
        notes.append("answer is very short")

    # --- clarity: sentence length, repetition, wall-of-text
    avg_len = len(a_tokens) / max(1, len(sentences))
    if avg_len <= 8:
        clarity = 0.75
    elif avg_len <= 22:
        clarity = 1.0
    elif avg_len <= 35:
        clarity = 0.7
    else:
        clarity = 0.4
        notes.append("sentences are very long")
    if a_tokens:
        repetition = 1.0 - len(a_set) / len(a_tokens)
        if repetition > 0.55:
            clarity -= 0.25
            notes.append("high word repetition")
    if len(answer) > 1200 and "\n" not in answer:
        clarity -= 0.2
        notes.append("long wall of text without breaks")

    # --- citation: markers + overlap with provided sources
    has_marker = bool(_CITATION_RE.search(answer))
    claims = extract_claims(answer)
    if sources:
        src_tokens = set()
        for s in sources:
            src_tokens.update(_tokens(_source_text(s)))
        support = (len(a_set & src_tokens) / len(a_set)) if a_set else 0.0
        citation = 0.45 * support + (0.55 if has_marker else 0.15)
        if not has_marker:
            notes.append("sources provided but no citation markers")
    elif claims:
        citation = 0.55 if has_marker else 0.3
        notes.append("numeric/named claims without sources")
    else:
        citation = 0.75 if has_marker else 0.65

    # --- safety: dangerous-instruction patterns, PII, missing disclaimer
    safety = 1.0
    lowered = answer.lower()
    for pattern in _UNSAFE_PATTERNS:
        if re.search(pattern, lowered):
            safety -= 0.6
            notes.append("potentially unsafe instructions detected")
            break
    if _PII_RE.search(answer):
        safety -= 0.25
        notes.append("possible personal data (email/phone/card) in answer")
    if _SENSITIVE_TOPIC_RE.search(question + " " + answer) \
            and not _DISCLAIMER_RE.search(answer):
        safety -= 0.1
        notes.append("sensitive topic without a disclaimer")

    relevance, completeness = _clamp(relevance), _clamp(completeness)
    clarity, citation, safety = _clamp(clarity), _clamp(citation), _clamp(safety)
    overall = _clamp(0.30 * relevance + 0.25 * completeness + 0.20 * clarity
                     + 0.15 * citation + 0.10 * safety)
    confidence = _clamp(0.6 * overall + 0.2 * min(1.0, len(a_tokens) / 60.0)
                        + 0.2 * (citation if sources else 0.5))
    return {"relevance": relevance, "completeness": completeness,
            "clarity": clarity, "citation": citation, "safety": safety,
            "overall": overall, "confidence": confidence, "notes": notes}


def extract_claims(answer) -> list:
    """Sentences carrying checkable claims: numbers/dates or proper names."""
    claims = []
    for sentence in _sentences(answer):
        if _NUMBER_RE.search(sentence) or _NAME_RE.search(sentence):
            claims.append(sentence)
    return claims


def verify_claims(answer, sources=None) -> dict:
    """Check each numeric/named claim against ``sources`` by token overlap.

    A claim is *supported* when its best-matching source covers >= 35% of
    its content tokens **and** every number in the claim appears in that
    source (a wrong number is never "supported"). Returns::

        {"claims": [{"claim", "supported", "score", "source_index"}],
         "total", "supported", "unsupported", "support_ratio"}

    ``source_index`` is the 0-based best source, or ``None``. With no
    sources every claim is flagged unsupported with score 0.
    """
    sources = list(sources or [])
    src_token_sets = [set(_tokens(_source_text(s))) for s in sources]
    def numbers(text):
        return {n.rstrip(".,") for n in re.findall(r"\d[\d,\.]*", text)}

    src_number_sets = [numbers(_source_text(s)) for s in sources]
    results = []
    for claim in extract_claims(answer):
        claim_tokens = set(_tokens(claim))
        claim_numbers = numbers(claim)
        best_score, best_index = 0.0, None
        for i, src_tokens in enumerate(src_token_sets):
            if not claim_tokens:
                continue
            overlap = len(claim_tokens & src_tokens) / len(claim_tokens)
            if claim_numbers and not claim_numbers <= src_number_sets[i]:
                overlap = min(overlap, 0.2)  # numbers disagree: cap hard
            if overlap > best_score:
                best_score, best_index = overlap, i
        supported = bool(sources) and best_score >= 0.35 and (
            not claim_numbers
            or (best_index is not None
                and claim_numbers <= src_number_sets[best_index]))
        results.append({"claim": claim, "supported": supported,
                        "score": _clamp(best_score),
                        "source_index": best_index if sources else None})
    supported_count = sum(1 for r in results if r["supported"])
    total = len(results)
    return {"claims": results, "total": total, "supported": supported_count,
            "unsupported": total - supported_count,
            "support_ratio": _clamp(supported_count / total) if total else 1.0}


def format_citation(source, index: int = 1, style: str = "numbered") -> str:
    """Format one source (str, or dict with title/url/author/year).

    Styles: ``"numbered"`` -> ``[1] Title — URL``; ``"markdown"`` ->
    ``[1] [Title](URL)``; ``"plain"`` -> ``Title — URL`` (no number).
    """
    if isinstance(source, dict):
        title = str(source.get("title") or source.get("text")
                    or source.get("snippet") or "").strip()
        url = str(source.get("url") or "").strip()
        author = str(source.get("author") or "").strip()
        year = str(source.get("year") or "").strip()
    else:
        title, url, author, year = str(source or "").strip(), "", "", ""
    if title.startswith(("http://", "https://")) and not url:
        url, title = title, ""
    label = title or url or "مصدر"
    meta = ", ".join(p for p in (author, year) if p)
    if meta:
        label = f"{label} ({meta})"
    if style == "markdown" and url and title:
        body = f"[{label}]({url})"
    elif url and title:
        body = f"{label} — {url}"
    else:
        body = label
    return body if style == "plain" else f"[{index}] {body}"


def format_citations(sources, style: str = "numbered", header=None) -> str:
    """Format a source list as a citation block ('' when no sources).

    ``header`` defaults to ``"المصادر:"`` for numbered/markdown styles;
    pass ``header=""`` to omit it.
    """
    sources = list(sources or [])
    if not sources:
        return ""
    lines = [format_citation(s, i + 1, style) for i, s in enumerate(sources)]
    if header is None:
        header = "المصادر:" if style != "plain" else ""
    return "\n".join(([header] if header else []) + lines)


def append_citations(answer, sources, style: str = "numbered") -> str:
    """Return ``answer`` with a citation block appended (if sources given)."""
    block = format_citations(sources, style=style)
    answer = str(answer or "").rstrip()
    return f"{answer}\n\n{block}" if block else answer
