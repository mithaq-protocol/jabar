"""JABAR i18n: language packs ar/en/fr/es, RTL/LTR, locale detection.

Usage:
    from i18n import detect_locale, t, direction
    loc = detect_locale(accept_language="fr-CA,fr;q=0.9,en;q=0.8", query_lang=None, cookie=None)
    t(loc, "tagline")          # -> localized string, falls back to English, then key
    direction(loc)             # -> "rtl" | "ltr"
API: pass ?lang=xx or Accept-Language; respond with {"locale": loc, "dir": direction(loc)}.
Dashboard: set <html lang=loc dir=direction(loc)> and load i18n.js.
"""
import json, pathlib, re

_DIR = pathlib.Path(__file__).parent
SUPPORTED = ("ar", "en", "fr", "es")
RTL = {"ar", "fa", "ur", "he"}
DEFAULT = "ar"  # Arabic-first; change to "en" for global default if desired
_cache = {}

def _pack(code):
    if code not in _cache:
        p = _DIR / f"{code}.json"
        _cache[code] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"strings": {}}
    return _cache[code]

def normalize(tag):
    """'fr-CA' / 'AR_ly' -> 'fr' / 'ar'; None if unsupported."""
    if not tag:
        return None
    base = re.split(r"[-_]", str(tag).strip().lower())[0]
    return base if base in SUPPORTED else None

def detect_locale(accept_language=None, query_lang=None, cookie=None, default=DEFAULT):
    """Priority: explicit ?lang > cookie > Accept-Language (by q) > default."""
    for cand in (query_lang, cookie):
        loc = normalize(cand)
        if loc:
            return loc
    if accept_language:
        parts = []
        for i, chunk in enumerate(str(accept_language).split(",")):
            bits = [b.strip() for b in chunk.split(";")]
            q = 1.0
            for b in bits[1:]:
                if b.startswith("q="):
                    try: q = float(b[2:])
                    except ValueError: pass
            parts.append((-q, i, bits[0]))
        for _, _, tag in sorted(parts):
            loc = normalize(tag)
            if loc:
                return loc
    return default

def direction(locale):
    return "rtl" if normalize(locale) in RTL or str(locale).lower()[:2] in RTL else "ltr"

def t(locale, key, **fmt):
    loc = normalize(locale) or DEFAULT
    s = _pack(loc)["strings"].get(key) or _pack("en")["strings"].get(key) or key
    return s.format(**fmt) if fmt else s

def pack(locale):
    loc = normalize(locale) or DEFAULT
    return {"locale": loc, "dir": direction(loc), "strings": _pack(loc)["strings"]}
