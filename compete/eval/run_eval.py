#!/usr/bin/env python3
"""Honest head-to-head eval: JABAR vs giant APIs. Stdlib only.

Targets (env-configured, keys never stored or printed):
  JABAR_URL            e.g. https://jabar.onrender.com  (POST /v1/ask)
  OPENAI_API_KEY / OPENAI_MODEL / OPENAI_BASE_URL       (OpenAI-compatible)
  GROQ_API_KEY / GROQ_MODEL                             (OpenAI-compatible)
  OPENROUTER_API_KEY / OPENROUTER_MODEL                 (OpenAI-compatible)
  GEMINI_API_KEY / GEMINI_MODEL                         (Google generateContent)
  ANTHROPIC_API_KEY / ANTHROPIC_MODEL                   (Anthropic messages)

Usage:
  python3 run_eval.py --targets jabar,openai --out ../results/run-YYYYMMDD.json
  python3 run_eval.py --dry-run          # list targets/tasks, call nothing

Auto checks are necessary-not-sufficient. Manual rubric scores start null
and must be filled by a human per RUBRIC.md. No score is invented here:
unconfigured targets are skipped, failures recorded as errors.
"""
import argparse, json, os, re, sys, time, urllib.request, urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))["tasks"]


def post_json(url, payload, headers=None, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    return body, round((time.time() - t0) * 1000)


def extract_text(obj):
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        for k in ("response", "text", "answer", "content", "output"):
            if isinstance(obj.get(k), str):
                return obj[k]
        if isinstance(obj.get("result"), (str, dict)):
            return extract_text(obj["result"])
    return json.dumps(obj, ensure_ascii=False)


def call_jabar(prompt, setup=None):
    base = os.environ["JABAR_URL"].rstrip("/")
    if setup:
        post_json(base + "/v1/memory/remember", {"prompt": setup})
    body, ms = post_json(base + "/v1/ask", {"prompt": prompt})
    return extract_text(body), ms, body.get("mode") or body.get("brain")


def call_openai_compat(env_key, base_url, model_env, default_model):
    def _call(prompt, setup=None):
        msgs = ([{"role": "user", "content": setup},
                 {"role": "assistant", "content": "Noted."}] if setup else [])
        msgs.append({"role": "user", "content": prompt})
        body, ms = post_json(base_url.rstrip("/") + "/chat/completions",
            {"model": os.environ.get(model_env, default_model), "messages": msgs},
            {"Authorization": "Bearer " + os.environ[env_key]})
        return body["choices"][0]["message"]["content"], ms, body.get("model")
    return _call


def call_gemini(prompt, setup=None):
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
    text = ((setup + "\n\n") if setup else "") + prompt
    body, ms = post_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        {"contents": [{"parts": [{"text": text}]}]},
        {"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    return body["candidates"][0]["content"]["parts"][0]["text"], ms, model


def call_anthropic(prompt, setup=None):
    model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    msgs = ([{"role": "user", "content": setup},
             {"role": "assistant", "content": "Noted."}] if setup else [])
    msgs.append({"role": "user", "content": prompt})
    body, ms = post_json("https://api.anthropic.com/v1/messages",
        {"model": model, "max_tokens": 1024, "messages": msgs},
        {"x-api-key": os.environ["ANTHROPIC_API_KEY"],
         "anthropic-version": "2023-06-01"})
    return "".join(b.get("text", "") for b in body["content"]), ms, body.get("model")


TARGETS = {
    "jabar": ("JABAR_URL", call_jabar),
    "openai": ("OPENAI_API_KEY", call_openai_compat(
        "OPENAI_API_KEY", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "OPENAI_MODEL", "gpt-5")),
    "groq": ("GROQ_API_KEY", call_openai_compat(
        "GROQ_API_KEY", "https://api.groq.com/openai/v1",
        "GROQ_MODEL", "llama-3.3-70b-versatile")),
    "openrouter": ("OPENROUTER_API_KEY", call_openai_compat(
        "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1",
        "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")),
    "gemini": ("GEMINI_API_KEY", call_gemini),
    "anthropic": ("ANTHROPIC_API_KEY", call_anthropic),
}


def auto_check(check, text):
    """Return True/False, or None for manual tasks. Never guesses."""
    t = check["type"]
    if t == "manual":
        return None
    low = text.lower()
    if t == "contains_any":
        return any(v.lower() in low for v in check["values"])
    if t == "contains_all":
        return all(v.lower() in low for v in check["values"])
    if t == "number":
        nums = [float(n.replace(",", "")) for n in
                re.findall(r"-?\d[\d,]*\.?\d*", text)]
        return any(abs(n - check["value"]) <= check.get("tolerance", 0) for n in nums)
    if t == "regex":
        return bool(re.search(check["pattern"], text, re.I))
    raise ValueError(f"unknown check type {t}")


def run(target_names, categories=None):
    results = {"generated_by": "compete/eval/run_eval.py",
               "note": "manual_score null until human-scored per RUBRIC.md",
               "targets": {}}
    for name in target_names:
        env_key, fn = TARGETS[name]
        if not os.environ.get(env_key):
            results["targets"][name] = {"status": "skipped",
                                        "reason": f"{env_key} not set"}
            continue
        rows = []
        for task in TASKS:
            if categories and task["category"] not in categories:
                continue
            if task["prompt"].startswith("[Operator questionnaire"):
                rows.append({"id": task["id"], "category": task["category"],
                             "status": "operator_questionnaire",
                             "auto_pass": None, "manual_score": None})
                continue
            try:
                text, ms, model = fn(task["prompt"], task.get("setup"))
                rows.append({"id": task["id"], "category": task["category"],
                             "status": "ok", "model_reported": model,
                             "latency_ms": ms, "response": text,
                             "auto_pass": auto_check(task["check"], text),
                             "manual_score": None,
                             "manual_rubric": task.get("manual_rubric")})
            except Exception as e:  # record, never fabricate
                rows.append({"id": task["id"], "category": task["category"],
                             "status": "error", "error": type(e).__name__,
                             "auto_pass": None, "manual_score": None})
        results["targets"][name] = {"status": "ran", "rows": rows}
    return results


def summarize(results):
    lines = []
    for name, t in results["targets"].items():
        if t["status"] != "ran":
            lines.append(f"{name}: {t['status']} ({t.get('reason','')})")
            continue
        by_cat = {}
        for r in t["rows"]:
            if r.get("auto_pass") is not None:
                by_cat.setdefault(r["category"], []).append(r["auto_pass"])
        parts = [f"{c} {sum(v)}/{len(v)}" for c, v in sorted(by_cat.items())]
        lat = [r["latency_ms"] for r in t["rows"] if r.get("latency_ms")]
        med = sorted(lat)[len(lat)//2] if lat else None
        lines.append(f"{name}: auto " + ", ".join(parts) +
                     f" | median latency {med}ms | manual scores pending")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="jabar")
    ap.add_argument("--categories", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    names = [n.strip() for n in a.targets.split(",") if n.strip()]
    unknown = [n for n in names if n not in TARGETS]
    if unknown:
        sys.exit(f"unknown targets {unknown}; known: {list(TARGETS)}")
    if a.dry_run:
        for n in names:
            print(n, "configured" if os.environ.get(TARGETS[n][0]) else "NOT configured")
        print(f"{len(TASKS)} tasks, categories: "
              f"{sorted({t['category'] for t in TASKS})}")
        sys.exit(0)
    cats = {c.strip() for c in a.categories.split(",") if c.strip()} or None
    res = run(names, cats)
    print(summarize(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        print("wrote", a.out)
