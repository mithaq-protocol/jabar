"""Real cloud brain providers for JABAR — keys from environment ONLY.

Configure any of (never commit a real key to code or chat):
  GEMINI_API_KEY      -> Google Gemini Flash
  GROQ_API_KEY        -> Groq (Llama)
  OPENROUTER_API_KEY  -> OpenRouter (free models)
Optional model overrides: GEMINI_MODEL, GROQ_MODEL, OPENROUTER_MODEL.
Optional order: JABAR_PROVIDER_ORDER=gemini,groq,openrouter
"""
import json, os, urllib.request, urllib.error

SYSTEM_PROMPT = (
    "أنت جبّار JABAR، مساعد ذكاء اصطناعي عربي أولاً، قوي ومباشر ومفيد. "
    "أجب بلغة المستخدم (العربية غالباً، وبلهجته إن كتب بلهجة). "
    "كن دقيقاً وصادقاً: لا تخترع حقائق، وقل بوضوح عندما لا تعرف. "
    "نسّق الإجابة بعناوين وقوائم قصيرة عند الحاجة، واختصر دون إخلال."
)

PROVIDERS = {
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


def _environ(environ):
    return os.environ if environ is None else environ


def provider_order(environ=None):
    env = _environ(environ)
    raw = env.get("JABAR_PROVIDER_ORDER", "gemini,groq,openrouter")
    order = [p.strip().lower() for p in raw.split(",") if p.strip().lower() in PROVIDERS]
    return order or list(PROVIDERS)


def configured_providers(environ=None):
    """Names of providers that have a key in env, in try-order. No key values."""
    env = _environ(environ)
    return [name for name in provider_order(env)
            if (env.get(PROVIDERS[name]["env_key"]) or "").strip()]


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


def call_gemini(api_key, model, prompt):
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent")
    out = _post_json(url, {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
    }, headers={"x-goog-api-key": api_key})  # header, never key in URL
    parts = out["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip()


def call_openai_chat(url, api_key, model, prompt, extra_headers=None):
    out = _post_json(url, {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}],
    }, headers={"Authorization": f"Bearer {api_key}", **(extra_headers or {})})
    return out["choices"][0]["message"]["content"].strip()


def call_provider(name, prompt, environ=None):
    """Return (text, model). Raises on failure; caller records sanitized status."""
    env = _environ(environ)
    key = (env.get(PROVIDERS[name]["env_key"]) or "").strip()
    if not key:
        raise ValueError(f"{name} not configured")
    model = provider_model(name, env)
    if name == "gemini":
        text = call_gemini(key, model, prompt)
    elif name == "groq":
        text = call_openai_chat(
            "https://api.groq.com/openai/v1/chat/completions", key, model, prompt)
    elif name == "openrouter":
        text = call_openai_chat(
            "https://openrouter.ai/api/v1/chat/completions", key, model, prompt,
            extra_headers={"X-Title": "JABAR"})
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


def try_cloud(prompt, capability, environ=None):
    """Try configured providers in order.

    Returns (result_dict_or_None, tried_list). Result mode='live'.
    """
    tried = []
    if capability not in TEXT_CAPABILITIES:
        return None, tried
    for name in configured_providers(environ):
        try:
            text, model = call_provider(name, prompt, environ)
            return {"mode": "live", "backend": name, "provider": name,
                    "model": model, "capability": capability,
                    "response": text, "tried": tried}, tried
        except Exception as e:  # fall through to next provider / local / mock
            tried.append({"backend": name, "status": f"error: {_safe_error(e)}"})
    return None, tried
