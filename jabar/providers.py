"""Real cloud brain providers for JABAR — keys from environment ONLY.

Configure any of (never commit a real key to code or chat):
  GEMINI_API_KEY      -> Google Gemini Flash
  GROQ_API_KEY        -> Groq (Llama)
  OPENROUTER_API_KEY  -> OpenRouter (free models)
  DATABRICKS_HOST + DATABRICKS_TOKEN -> Databricks AI Gateway
    (trial credits; token from workspace Developer Settings, env only)
Optional model overrides: GEMINI_MODEL, GROQ_MODEL, OPENROUTER_MODEL,
  DATABRICKS_MODEL.
Optional order: JABAR_PROVIDER_ORDER=databricks,gemini,groq,openrouter

No-key fallback (tried last, before local/mock): Pollinations free text API
  POST https://text.pollinations.ai/openai?referrer=jabar (OpenAI-compatible,
  no key). Honest label: pollinations-free. Anonymous rate limit is
  1 request / 45s, enforced in-process below; extra calls get an Arabic
  queue/retry message instead of hammering the free service.
  Disable with JABAR_POLLINATIONS=off. Model override: POLLINATIONS_MODEL.
"""
import json, math, os, threading, time, urllib.request, urllib.error

SYSTEM_PROMPT = (
    "أنت جبّار JABAR، مساعد ذكاء اصطناعي عربي أولاً، قوي ومباشر ومفيد. "
    "أجب بلغة المستخدم (العربية غالباً، وبلهجته إن كتب بلهجة). "
    "كن دقيقاً وصادقاً: لا تخترع حقائق، وقل بوضوح عندما لا تعرف. "
    "نسّق الإجابة بعناوين وقوائم قصيرة عند الحاجة، واختصر دون إخلال."
)

PROVIDERS = {
    "databricks": {
        "env_key": "DATABRICKS_TOKEN", "env_model": "DATABRICKS_MODEL",
        "default_model": "databricks-qwen3-next-80b-a3b-instruct",
        "label": "Databricks AI Gateway", "env_host": "DATABRICKS_HOST",
    },
    "gemini": {
        "env_key": "GEMINI_API_KEY", "env_model": "GEMINI_MODEL",
        "default_model": "gemini-3.5-flash", "label": "Gemini Flash",
    },
    "groq": {
        "env_key": "GROQ_API_KEY", "env_model": "GROQ_MODEL",
        "default_model": "llama-3.3-70b-versatile", "label": "Groq Llama 3.3",
    },
    "openrouter": {
        "env_key": "OPENROUTER_API_KEY", "env_model": "OPENROUTER_MODEL",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "label": "OpenRouter",
    },
}

TEXT_CAPABILITIES = {"chat", "code", "agent", "rag", "search", "browser", "memory"}

# --- Pollinations free fallback (no key, anonymous 1 req / 45s) ---
POLLINATIONS_URL = "https://text.pollinations.ai/openai?referrer=jabar"
POLLINATIONS_LABEL = "pollinations-free"
POLLINATIONS_DEFAULT_MODEL = "openai"
POLLINATIONS_INTERVAL = 45.0  # seconds between anonymous requests
_poll_lock = threading.Lock()
_poll_last = 0.0  # monotonic timestamp of last Pollinations attempt


class PollinationsRateLimited(Exception):
    """Local 1/45s guard (or upstream 429): caller should queue/retry."""

    def __init__(self, retry_after):
        self.retry_after = max(1, int(math.ceil(retry_after)))
        super().__init__(f"pollinations rate limited, retry in {self.retry_after}s")


def pollinations_enabled(environ=None):
    env = _environ(environ)
    raw = (env.get("JABAR_POLLINATIONS")
           or env.get("POLLINATIONS_ENABLED") or "").strip().lower()
    return raw not in ("0", "off", "false", "no", "disabled")


def pollinations_model(environ=None):
    env = _environ(environ)
    return (env.get("POLLINATIONS_MODEL") or "").strip() \
        or POLLINATIONS_DEFAULT_MODEL


def pollinations_retry_after(now=None):
    """Seconds until the next anonymous Pollinations call is allowed."""
    now = time.monotonic() if now is None else now
    return max(0.0, POLLINATIONS_INTERVAL - (now - _poll_last))


def _pollinations_reserve():
    """Claim the single anonymous slot or raise PollinationsRateLimited."""
    global _poll_last
    with _poll_lock:
        wait = pollinations_retry_after()
        if wait > 0:
            raise PollinationsRateLimited(wait)
        _poll_last = time.monotonic()


def _wait_ar(retry_after):
    s = max(1, int(math.ceil(retry_after)))
    if s < 120:
        return f"{s} ثانية"
    if s < 7200:
        return f"{math.ceil(s / 60)} دقيقة"
    return f"{math.ceil(s / 3600)} ساعة"


def queue_message(retry_after):
    quota = (" وقد تكون حصة اليوم المجانية لهذا السيرفر انتهت"
             if retry_after > 3600 else "")
    return (f"⏳ جبّار في الانتظار: العقل المجاني (pollinations-free) "
            f"بلا مفتاح محدود (طلب واحد كل 45 ثانية وحصة يومية){quota}. "
            f"أعد المحاولة بعد {_wait_ar(retry_after)}، "
            f"أو وصّل عقلاً خاصاً/مفتاحاً لسرعة بلا انتظار.")


def _environ(environ):
    return os.environ if environ is None else environ


def provider_order(environ=None):
    env = _environ(environ)
    raw = env.get("JABAR_PROVIDER_ORDER", "databricks,gemini,groq,openrouter")
    order = [p.strip().lower() for p in raw.split(",") if p.strip().lower() in PROVIDERS]
    return order or list(PROVIDERS)


def configured_providers(environ=None):
    """Names of providers that have a key in env, in try-order. No key values."""
    env = _environ(environ)
    out = []
    for name in provider_order(env):
        cfg = PROVIDERS[name]
        if not (env.get(cfg["env_key"]) or "").strip():
            continue
        if cfg.get("env_host") and not (env.get(cfg["env_host"]) or "").strip():
            continue  # Databricks needs workspace host + token
        out.append(name)
    return out


def provider_model(name, environ=None):
    env = _environ(environ)
    cfg = PROVIDERS[name]
    return (env.get(cfg["env_model"]) or "").strip() or cfg["default_model"]


def _post_json(url, payload, headers=None, timeout=90):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def call_gemini(api_key, model, prompt, system=None):
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent")
    out = _post_json(url, {
        "system_instruction": {"parts": [{"text": system or SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
    }, headers={"x-goog-api-key": api_key})  # header, never key in URL
    parts = out["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip()


def call_openai_chat(url, api_key, model, prompt, extra_headers=None, system=None):
    out = _post_json(url, {
        "model": model,
        "messages": [{"role": "system", "content": system or SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}],
    }, headers={"Authorization": f"Bearer {api_key}", **(extra_headers or {})})
    return out["choices"][0]["message"]["content"].strip()


def call_pollinations(prompt, environ=None, system=None):
    """Free no-key call. Returns (text, model).

    Raises PollinationsRateLimited when the 1/45s anonymous slot is taken
    (or upstream answers 429); other errors propagate for mock fallback.
    """
    env = _environ(environ)
    model = pollinations_model(env)
    _pollinations_reserve()
    # Anonymous classic API: 16,000-char prompt cap; keep headroom.
    prompt = prompt[-12000:]
    try:
        out = _post_json(POLLINATIONS_URL, {
            "model": model,
            "messages": [{"role": "system", "content": system or SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}],
            "referrer": "jabar",
        }, headers={"User-Agent": "JABAR/4.0 (+pollinations-free)"})
    except urllib.error.HTTPError as e:
        # Beyond the free limit upstream answers 402 (or 429) + Retry-After.
        if e.code in (402, 429):
            retry = POLLINATIONS_INTERVAL
            try:
                retry = float(e.headers.get("Retry-After") or retry)
            except (TypeError, ValueError, AttributeError):
                pass
            raise PollinationsRateLimited(retry) from e
        raise
    content = out["choices"][0]["message"]["content"]
    if isinstance(content, list):  # tolerate content-parts shape
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p)
                          for p in content)
    text = str(content).strip()
    if not text:
        raise ValueError("pollinations returned empty response")
    return text, model


def call_provider(name, prompt, environ=None, system=None):
    """Return (text, model). Raises on failure; caller records sanitized status."""
    env = _environ(environ)
    key = (env.get(PROVIDERS[name]["env_key"]) or "").strip()
    if not key:
        raise ValueError(f"{name} not configured")
    model = provider_model(name, env)
    if name == "databricks":
        host = (env.get("DATABRICKS_HOST") or "").strip().rstrip("/")
        if not host:
            raise ValueError("databricks host not configured")
        if not host.startswith(("https://", "http://")):
            host = "https://" + host
        text = call_openai_chat(
            f"{host}/ai-gateway/mlflow/v1/chat/completions", key, model, prompt, system=system)
    elif name == "gemini":
        text = call_gemini(key, model, prompt, system=system)
    elif name == "groq":
        text = call_openai_chat(
            "https://api.groq.com/openai/v1/chat/completions", key, model, prompt, system=system)
    elif name == "openrouter":
        text = call_openai_chat(
            "https://openrouter.ai/api/v1/chat/completions", key, model, prompt,
            extra_headers={"X-Title": "JABAR"}, system=system)
    else:
        raise ValueError(f"unknown provider {name}")
    if not text:
        raise ValueError(f"{name} returned empty response")
    return text, model


def _safe_error(e):
    """Error label without URLs, headers or key material."""
    if isinstance(e, urllib.error.HTTPError):
        return f"http {e.code}"
    return type(e).__name__


def try_cloud(prompt, capability, environ=None, system=None):
    """Try configured providers in order.

    Returns (result_dict_or_None, tried_list). Result mode='live'.
    """
    tried = []
    if capability not in TEXT_CAPABILITIES:
        return None, tried
    for name in configured_providers(environ):
        try:
            text, model = call_provider(name, prompt, environ, system=system)
            return {"mode": "live", "backend": name, "provider": name,
                    "model": model, "capability": capability,
                    "response": text, "tried": tried}, tried
        except Exception as e:  # fall through to next provider / free / mock
            tried.append({"backend": name, "status": f"error: {_safe_error(e)}"})
    # Last resort before local/mock: free no-key Pollinations (1 req / 45s).
    if pollinations_enabled(environ):
        try:
            text, model = call_pollinations(prompt, environ, system=system)
            return {"mode": "live", "backend": "pollinations",
                    "provider": POLLINATIONS_LABEL, "label": POLLINATIONS_LABEL,
                    "model": model, "capability": capability, "free": True,
                    "rate_limit": "1 request / 45s (anonymous, no key)",
                    "response": text, "tried": tried}, tried
        except PollinationsRateLimited as e:
            tried.append({"backend": "pollinations",
                          "status": f"rate-limited: retry in {e.retry_after}s"})
            return {"mode": "queued", "backend": "pollinations",
                    "provider": POLLINATIONS_LABEL, "label": POLLINATIONS_LABEL,
                    "model": pollinations_model(environ),
                    "capability": capability, "free": True,
                    "rate_limit": "1 request / 45s (anonymous, no key)",
                    "retry_after_seconds": e.retry_after,
                    "response": queue_message(e.retry_after),
                    "tried": tried}, tried
        except Exception as e:  # free service down: honest local/mock next
            tried.append({"backend": "pollinations",
                          "status": f"error: {_safe_error(e)}"})
    return None, tried


def brain_status(environ=None, own_brain=False):
    """Dashboard-safe brain status: provider + model ONLY.

    Never includes tokens, keys, hosts or URLs. `own_brain` says whether
    JABAR_BRAIN_URL is configured (own brain is always tried first).
    """
    env = _environ(environ)
    configured = set(configured_providers(env))
    providers = [{"name": name, "label": PROVIDERS[name]["label"],
                  "model": provider_model(name, env),
                  "configured": name in configured}
                 for name in provider_order(env)]
    free = pollinations_enabled(env)
    if free:
        providers.append({"name": "pollinations", "label": POLLINATIONS_LABEL,
                          "model": pollinations_model(env),
                          "configured": True, "free": True, "key_required": False,
                          "rate_limit": "1 request / 45s (anonymous)"})
    active = None
    if own_brain:
        active = {"name": "jabar-brain", "label": "عقل جبّار الخاص",
                  "model": (env.get("JABAR_BRAIN_MODEL") or "qwen3-1.7b").strip()}
    elif configured:
        first = next(p for p in providers if p["configured"]
                     and p["name"] != "pollinations")
        active = {"name": first["name"], "label": first["label"],
                  "model": first["model"]}
    elif free:
        active = {"name": "pollinations", "label": POLLINATIONS_LABEL,
                  "model": pollinations_model(env), "free": True,
                  "rate_limit": "1 request / 45s (anonymous, no key)"}
    return {"mode": "live" if active else "mock",
            "own_brain_first": True, "own_brain_configured": bool(own_brain),
            "free_fallback": POLLINATIONS_LABEL if free else None,
            "active": active, "providers": providers,
            "note": ("عقل مجاني بلا مفتاح (pollinations-free): طلب واحد كل "
                     "45 ثانية؛ وصّل عقلاً خاصاً أو مفتاحاً لسرعة أعلى."
                     if active and active["name"] == "pollinations" else
                     None if active else
                     "لا عقل موصول بعد: عقل جبّار الخاص (JABAR_BRAIN_URL) أولاً، "
                     "ثم Databricks/Gemini/Groq/OpenRouter من متغيرات البيئة فقط.")}
