"""Stdlib TF-IDF semantic search for Arabic + English text.

Standalone (stdlib only, no DB dependency). Typical use::

    idx = SemanticIndex()
    idx.add("doc1", "طرابلس عاصمة ليبيا", meta={"title": "ليبيا"})
    idx.add("doc2", "Paris is the capital of France")
    idx.search("عاصمة ليبيا", k=5)
    # -> [{"doc_id": "doc1", "score": 0.9..., "text": ..., "meta": {...}}]
    idx.save("index.json"); idx2 = SemanticIndex.load("index.json")

An optional :class:`EmbeddingHook` talks to any OpenAI-compatible
``/embeddings`` endpoint via urllib; it returns ``None`` (never raises)
when unconfigured or on any error, and :func:`hybrid_search` then simply
falls back to pure TF-IDF ranking.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter

__all__ = [
    "normalize_arabic", "tokenize", "chunk_text", "cosine_similarity",
    "SemanticIndex", "EmbeddingHook", "hybrid_search",
]

# Arabic diacritics (tashkeel), superscript alef, and tatweel (kashida).
_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_ARABIC_FOLD = str.maketrans({
    "إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
})
# Arabic letters/digits only — excludes Arabic punctuation (، ؟ ؛) which
# lives in the same Unicode block and would otherwise glue onto words.
_TOKEN_RE = re.compile(r"[a-z0-9]+|[ء-ي٠-٩ٮ-ۓ]+")

_STOPWORDS = frozenset("""
the a an and or of to in is are was were be been for on with as at by from
it its this that these those i you he she we they not no do does can will
في من الي على ان أن إن ما لا لم لن هو هي كان كانت يكون هذا هذه ذلك تلك
مع عن عند بعد قبل بين غير كل أي ايضا أيضا قد لقد ثم أو ام بل لكن
""".split())


def normalize_arabic(text: str) -> str:
    """Fold Arabic letter variants and strip diacritics/tatweel.

    إ/أ/آ/ٱ -> ا, ى -> ي, ة -> ه, ؤ -> و, ئ -> ي. Latin text is untouched
    (lower-casing happens in :func:`tokenize`).
    """
    return _DIACRITICS.sub("", str(text or "")).translate(_ARABIC_FOLD)


def tokenize(text: str, remove_stopwords: bool = True) -> list:
    """Tokenize Arabic+English text into normalized word/number tokens.

    Lower-cases, folds Arabic variants (see :func:`normalize_arabic`),
    drops punctuation, single letters (numbers are kept), and — by
    default — a small Arabic/English stopword list.
    """
    tokens = _TOKEN_RE.findall(normalize_arabic(text).lower())
    out = []
    for tok in tokens:
        if len(tok) < 2 and not tok.isdigit():
            continue
        if remove_stopwords and tok in _STOPWORDS:
            continue
        out.append(tok)
    return out


def chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> list:
    """Split ``text`` into chunks of at most ``max_chars`` characters.

    Prefers paragraph/sentence boundaries; a single over-long sentence is
    hard-split. Consecutive chunks share up to ``overlap`` characters of
    trailing context (clamped to ``max_chars // 2``).
    """
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    max_chars = max(50, int(max_chars))
    overlap = max(0, min(int(overlap), max_chars // 2))
    if len(text) <= max_chars:
        return [text]

    # Sentence-ish pieces, keeping the delimiter attached.
    pieces = [p.strip() for p in re.findall(r"[^.!؟?؛;\n]+[.!؟?؛;]?", text) if p.strip()]
    chunks, current = [], ""
    for piece in pieces:
        while len(piece) > max_chars:  # hard-split a monster sentence
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece[:max_chars])
            piece = piece[max_chars - overlap:] if overlap else piece[max_chars:]
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= max_chars:
            current += " " + piece
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + " " + piece).strip() if tail else piece
            if len(current) > max_chars:  # overlap pushed it over; trim head
                current = current[-max_chars:]
    if current.strip():
        chunks.append(current.strip())
    return chunks


def cosine_similarity(a, b) -> float:
    """Cosine similarity of two dense sequences or two sparse dicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
    else:
        a, b = list(a or []), list(b or [])
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class SemanticIndex:
    """In-memory TF-IDF index with JSON persistence.

    Documents are stored verbatim; TF-IDF vectors (sublinear TF,
    smoothed IDF) are rebuilt lazily after any mutation.
    """

    def __init__(self):
        self._docs = {}          # doc_id -> {"text": str, "meta": dict}
        self._vectors = {}       # doc_id -> {token: weight}
        self._idf = {}
        self._dirty = True

    def __len__(self):
        return len(self._docs)

    def __contains__(self, doc_id):
        return str(doc_id) in self._docs

    @property
    def doc_ids(self):
        return list(self._docs)

    def add(self, doc_id, text, meta=None):
        """Add or replace a document. Returns ``self`` for chaining."""
        self._docs[str(doc_id)] = {"text": str(text or ""), "meta": dict(meta or {})}
        self._dirty = True
        return self

    def remove(self, doc_id) -> bool:
        existed = self._docs.pop(str(doc_id), None) is not None
        if existed:
            self._dirty = True
        return existed

    def get(self, doc_id):
        doc = self._docs.get(str(doc_id))
        return None if doc is None else {"doc_id": str(doc_id), **doc}

    def _rebuild(self):
        if not self._dirty:
            return
        tokenized = {d: Counter(tokenize(doc["text"]))
                     for d, doc in self._docs.items()}
        n = len(tokenized)
        df = Counter()
        for counts in tokenized.values():
            df.update(counts.keys())
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._vectors = {
            d: {t: (1.0 + math.log(c)) * self._idf[t] for t, c in counts.items()}
            for d, counts in tokenized.items()
        }
        self._dirty = False

    def _query_vector(self, query):
        counts = Counter(tokenize(query))
        default_idf = math.log(1 + len(self._docs)) + 1.0
        return {t: (1.0 + math.log(c)) * self._idf.get(t, default_idf)
                for t, c in counts.items()}

    def search(self, query, k: int = 5) -> list:
        """Top-``k`` TF-IDF cosine matches, best first, score > 0 only.

        Each hit: ``{"doc_id", "score", "text", "meta"}``.
        """
        k = max(0, int(k))
        if k == 0 or not self._docs or not tokenize(query):
            return []
        self._rebuild()
        qv = self._query_vector(query)
        hits = []
        for doc_id, vec in self._vectors.items():
            score = cosine_similarity(qv, vec)
            if score > 0:
                doc = self._docs[doc_id]
                hits.append({"doc_id": doc_id, "score": round(score, 6),
                             "text": doc["text"], "meta": dict(doc["meta"])})
        hits.sort(key=lambda h: (-h["score"], h["doc_id"]))
        return hits[:k]

    def hybrid_search(self, query, k: int = 5, embedding_hook=None,
                      doc_embeddings=None, alpha: float = 0.5) -> list:
        """Convenience wrapper around module-level :func:`hybrid_search`."""
        return hybrid_search(self, query, k=k, embedding_hook=embedding_hook,
                             doc_embeddings=doc_embeddings, alpha=alpha)

    def to_dict(self) -> dict:
        return {"version": 1,
                "docs": [{"doc_id": d, "text": doc["text"], "meta": doc["meta"]}
                         for d, doc in self._docs.items()]}

    @classmethod
    def from_dict(cls, data):
        idx = cls()
        for doc in (data or {}).get("docs", []):
            idx.add(doc["doc_id"], doc.get("text", ""), doc.get("meta"))
        return idx

    def save(self, path) -> str:
        """Write the index as JSON to ``path`` (creating parent dirs)."""
        path = str(path)
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path):
        """Load an index previously written by :meth:`save`."""
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


class EmbeddingHook:
    """Optional OpenAI-compatible embeddings client (urllib, stdlib).

    ``url`` may be a base URL (``https://api.openai.com/v1``) or a full
    ``.../embeddings`` endpoint. With no ``url``/``key`` — or on any
    network/parse error — :meth:`embed` returns ``None`` so callers can
    fall back to TF-IDF. It never raises.
    """

    def __init__(self, url=None, key=None, model="text-embedding-3-small",
                 timeout=30):
        self.url = (url or "").rstrip("/") or None
        self.key = key or None
        self.model = model
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.url and self.key)

    def embed(self, texts):
        """Embed a list of texts -> list of float vectors, or ``None``."""
        if not self.configured or not texts:
            return None
        endpoint = self.url if self.url.endswith("/embeddings") \
            else self.url + "/embeddings"
        payload = json.dumps({"model": self.model,
                              "input": [str(t) for t in texts]}).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.key}",
        })
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            vectors = [[float(x) for x in item["embedding"]] for item in items]
        except Exception:
            return None
        return vectors if len(vectors) == len(texts) else None

    def embed_one(self, text):
        vectors = self.embed([text])
        return vectors[0] if vectors else None


def hybrid_search(index, query, k: int = 5, embedding_hook=None,
                  doc_embeddings=None, alpha: float = 0.5) -> list:
    """Rank by ``(1-alpha) * tfidf + alpha * embedding_cosine``.

    ``embedding_hook`` is any object with ``embed(texts) -> list|None``
    (e.g. :class:`EmbeddingHook`). ``doc_embeddings`` optionally maps
    ``doc_id -> vector`` (precomputed); without it, document texts are
    embedded on the fly (bounded to the first 200 docs). If embeddings
    are unavailable for any reason, this degrades to pure TF-IDF.

    Hits look like :meth:`SemanticIndex.search` hits plus
    ``tfidf_score`` and ``embedding_score`` (``None`` when unused);
    ``score`` is the combined score used for ranking.
    """
    k = max(0, int(k))
    if k == 0 or len(index) == 0:
        return []
    alpha = max(0.0, min(1.0, float(alpha)))

    tfidf = {h["doc_id"]: h["score"] for h in index.search(query, k=len(index))}

    emb_scores = {}
    if embedding_hook is not None and alpha > 0:
        try:
            query_vec = embedding_hook.embed([query])
            query_vec = query_vec[0] if query_vec else None
        except Exception:
            query_vec = None
        if query_vec:
            vectors = dict(doc_embeddings or {})
            missing = [d for d in index.doc_ids[:200] if d not in vectors]
            if missing and doc_embeddings is None:
                try:
                    embedded = embedding_hook.embed(
                        [index.get(d)["text"] for d in missing])
                except Exception:
                    embedded = None
                if embedded and len(embedded) == len(missing):
                    vectors.update(zip(missing, embedded))
            for doc_id, vec in vectors.items():
                if doc_id in index:
                    emb_scores[doc_id] = max(0.0, cosine_similarity(query_vec, vec))

    hits = []
    for doc_id in index.doc_ids:
        t_score = tfidf.get(doc_id, 0.0)
        e_score = emb_scores.get(doc_id)
        combined = t_score if e_score is None else \
            (1.0 - alpha) * t_score + alpha * e_score
        if combined <= 0:
            continue
        doc = index.get(doc_id)
        hits.append({
            "doc_id": doc_id, "score": round(combined, 6),
            "tfidf_score": round(t_score, 6),
            "embedding_score": None if e_score is None else round(e_score, 6),
            "text": doc["text"], "meta": doc["meta"],
        })
    hits.sort(key=lambda h: (-h["score"], h["doc_id"]))
    return hits[:k]
