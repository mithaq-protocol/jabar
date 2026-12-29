#!/usr/bin/env python3
"""JABAR-1 Arabic benchmark harness — scorer (stdlib only, Python 3.10+).

Compares two systems A vs B on tasks.jsonl:
  * mock fixture:      --a mock:jabar --b mock:base
  * OpenAI-compatible: --a "https://host/v1;model=NAME;key_env=MY_KEY"
    (any /chat/completions endpoint: Ollama, vLLM, llama.cpp server,
     OpenRouter-style gateways, ...). key_env names an env var holding the
     API key; omit it for keyless local servers. Keys are never printed.

Scoring types (see tasks.jsonl / README.md):
  contains_any | contains_all | numeric | honesty | json_tool | code_exec
Arabic-aware normalisation for matching: diacritics/tatweel stripped,
alef/ya/ta-marbuta folded, Arabic-Indic digits -> Western digits.
code_exec runs model code in a subprocess with a timeout — it is NOT a
security sandbox. Only enable --allow-code-exec inside a container/VM
you are willing to throw away; otherwise code tasks fall back to a
"defines the function" check and are flagged in the report.

Mock mode validates the PIPELINE only. Mock answers were authored with
the tasks; mock scores say nothing about any model's capability.
"""
import argparse, json, os, random, re, subprocess, sys, tempfile, time
import unicodedata, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- matching
_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_FOLD = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
    "ؤ": "و", "ئ": "ي",
    **{chr(0x660 + i): str(i) for i in range(10)},   # ٠١٢٣٤٥٦٧٨٩
    **{chr(0x6F0 + i): str(i) for i in range(10)},   # ۰۱۲۳۴۵۶۷۸۹
})

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _DIACRITICS.sub("", text).translate(_FOLD)
    return re.sub(r"\s+", " ", text).strip().lower()

def _contains(haystack_norm: str, needle: str) -> bool:
    return normalize(needle) in haystack_norm

def score_task(task: dict, answer: str, allow_code_exec: bool = False) -> dict:
    """Return {'pass': bool, 'detail': str}. Never raises on bad answers."""
    spec = task.get("scoring", {})
    kind = spec.get("type", "contains_any")
    norm = normalize(answer)
    rejects = [r for r in spec.get("reject", []) if _contains(norm, r)]
    if rejects:
        return {"pass": False, "detail": f"rejected phrase present: {rejects[0]!r}"}
    try:
        if kind in ("contains_any", "honesty"):
            hit = [a for a in spec.get("accept", []) if _contains(norm, a)]
            return {"pass": bool(hit),
                    "detail": f"matched {hit[0]!r}" if hit else "no accepted phrase"}
        if kind == "contains_all":
            missing = [a for a in spec.get("accept", []) if not _contains(norm, a)]
            return {"pass": not missing,
                    "detail": "all present" if not missing else f"missing {missing}"}
        if kind == "numeric":
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", norm.replace(",", ""))]
            tol = float(spec.get("tolerance", 0.01))
            ok = any(abs(n - float(spec["expected"])) <= tol for n in nums)
            return {"pass": ok, "detail": f"numbers={nums} expected={spec['expected']}"}
        if kind == "json_tool":
            return _score_tool(spec, answer)
        if kind == "code_exec":
            return _score_code(spec, answer, allow_code_exec)
        return {"pass": False, "detail": f"unknown scoring type {kind!r}"}
    except Exception as exc:  # scoring must survive malformed answers
        return {"pass": False, "detail": f"scorer error: {exc}"}

def _extract_json(answer: str):
    text = (answer or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None

def _arg_match(expected, got) -> bool:
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        return abs(float(expected) - float(got)) < 1e-9
    # string args: normalised containment either way (e.g. query phrasing),
    # but exact for short identifiers like emails/paths/dates
    e, g = normalize(str(expected)), normalize(str(got))
    if "@" in e or "/" in e or re.fullmatch(r"[\d:.\-]+", e):
        return e == g
    return e in g or g in e

def _score_tool(spec, answer):
    obj = _extract_json(answer)
    if not isinstance(obj, dict):
        return {"pass": False, "detail": "no JSON object in answer"}
    if obj.get("tool") != spec["expected_tool"]:
        return {"pass": False,
                "detail": f"tool={obj.get('tool')!r} expected={spec['expected_tool']!r}"}
    args = obj.get("arguments") or {}
    bad = [k for k, v in spec.get("expected_args", {}).items()
           if k not in args or not _arg_match(v, args[k])]
    return {"pass": not bad,
            "detail": "tool+args ok" if not bad else f"bad/missing args {bad}: {args}"}

def _extract_code(answer: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", answer or "", flags=re.S)
    return m.group(1) if m else (answer or "")

def _score_code(spec, answer, allow_exec):
    code = _extract_code(answer)
    fn = spec["function"]
    if not re.search(rf"def\s+{re.escape(fn)}\s*\(", code):
        return {"pass": False, "detail": f"function {fn} not defined"}
    if not allow_exec:
        return {"pass": True,
                "detail": "defines function (code NOT executed; pass --allow-code-exec in a sandbox)"}
    program = code + "\n\n" + "\n".join(spec.get("tests", [])) + "\nprint('OK')\n"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "candidate.py"
        path.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)], cwd=td, timeout=5,
                capture_output=True, text=True,
                env={"PATH": os.environ.get("PATH", ""), "HOME": td})
        except subprocess.TimeoutExpired:
            return {"pass": False, "detail": "code timed out (5s)"}
    ok = proc.returncode == 0 and "OK" in proc.stdout
    detail = "tests passed" if ok else \
        "tests failed: " + (proc.stderr.strip().splitlines() or ["?"])[-1][:200]
    return {"pass": ok, "detail": detail}

# ---------------------------------------------------------------- clients
class MockClient:
    """Canned fixture answers from mock_answers.json (pipeline validation)."""
    def __init__(self, profile: str):
        data = json.loads((HERE / "mock_answers.json").read_text(encoding="utf-8"))
        if profile not in data:
            raise SystemExit(f"unknown mock profile {profile!r}; have "
                             f"{[k for k in data if not k.startswith('_')]}")
        self.answers, self.name = data[profile], f"mock:{profile}"
    def complete(self, task):
        return self.answers.get(task["id"], ""), {}

class EndpointClient:
    """OpenAI-compatible /chat/completions client (urllib, no deps)."""
    def __init__(self, spec: str):
        parts = dict(p.split("=", 1) if "=" in p else ("url", p)
                     for p in spec.split(";") if p)
        self.base = parts["url"].rstrip("/")
        self.model = parts.get("model", "")
        if not self.model:
            raise SystemExit(f"endpoint spec needs ;model=NAME : {spec!r}")
        key_env = parts.get("key_env", "")
        self.key = os.environ.get(key_env, "") if key_env else ""
        if key_env and not self.key:
            raise SystemExit(f"env var {key_env} is empty/unset")
        self.name = f"{self.model} @ {self.base}"
    def complete(self, task):
        url = self.base + ("" if self.base.endswith("/chat/completions")
                           else "/chat/completions")
        payload = {"model": self.model, "temperature": 0, "max_tokens": 1024,
                   "messages": [{"role": "user", "content": task["prompt"]}]}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            out = json.loads(resp.read().decode())
        text = out["choices"][0]["message"]["content"] or ""
        return text, out.get("usage", {}) or {}

def make_client(spec: str):
    return MockClient(spec[5:]) if spec.startswith("mock:") else EndpointClient(spec)

# ---------------------------------------------------------------- run/stats
def load_tasks(path, category=None, limit=None):
    tasks = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [t["id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate task ids in tasks file")
    if category:
        tasks = [t for t in tasks if t["category"] == category]
    return tasks[:limit] if limit else tasks

def run_system(client, tasks, allow_code_exec):
    rows = []
    for task in tasks:
        t0 = time.time()
        try:
            answer, usage = client.complete(task)
            error = None
        except Exception as exc:
            answer, usage, error = "", {}, f"{type(exc).__name__}: {exc}"
        verdict = score_task(task, answer, allow_code_exec)
        rows.append({"id": task["id"], "category": task["category"],
                     "pass": verdict["pass"] and error is None,
                     "detail": verdict["detail"], "answer": answer,
                     "error": error, "latency_s": round(time.time() - t0, 3),
                     "usage": usage})
    return rows

def summarise(rows):
    cats = {}
    for r in rows:
        c = cats.setdefault(r["category"], {"n": 0, "pass": 0})
        c["n"] += 1; c["pass"] += int(r["pass"])
    n = len(rows); p = sum(r["pass"] for r in rows)
    return {"n": n, "pass": p, "accuracy": round(p / n, 4) if n else 0,
            "by_category": {k: {**v, "accuracy": round(v["pass"] / v["n"], 4)}
                            for k, v in sorted(cats.items())}}

def paired_stats(rows_a, rows_b, seed=42, resamples=2000):
    pairs = [(int(a["pass"]), int(b["pass"])) for a, b in zip(rows_a, rows_b)]
    wins = sum(1 for a, b in pairs if a > b)
    losses = sum(1 for a, b in pairs if a < b)
    ties = len(pairs) - wins - losses
    diff = (sum(a for a, _ in pairs) - sum(b for _, b in pairs)) / max(len(pairs), 1)
    rng = random.Random(seed)
    boot = []
    for _ in range(resamples):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        boot.append((sum(a for a, _ in s) - sum(b for _, b in s)) / len(s))
    boot.sort()
    return {"a_wins": wins, "b_wins": losses, "ties": ties,
            "accuracy_diff_a_minus_b": round(diff, 4),
            "diff_ci95_bootstrap": [round(boot[int(0.025 * resamples)], 4),
                                    round(boot[int(0.975 * resamples) - 1], 4)]}

def render_report(result: dict) -> str:
    a, b, s = result["systems"]["a"], result["systems"]["b"], result["paired"]
    mock = "mock:" in a["name"] or "mock:" in b["name"]
    lines = ["# JABAR-1 benchmark report", "",
             f"- Date (UTC): {result['date_utc']}",
             f"- Tasks: {result['tasks_file']} (n={a['summary']['n']})",
             f"- A: `{a['name']}`  |  B: `{b['name']}`",
             f"- Code execution: {'ON (sandboxed run)' if result['allow_code_exec'] else 'OFF (code tasks = defines-function only)'}"]
    if mock:
        lines += ["", "> ⚠️ **MOCK RUN — pipeline validation only.** Mock answers were "
                      "authored with the tasks. These numbers are NOT model results "
                      "and must never be quoted as capability."]
    lines += ["", "| Category | n | A | B | Δ (pp) |", "|---|---|---|---|---|"]
    for cat in a["summary"]["by_category"]:
        ca, cb = a["summary"]["by_category"][cat], b["summary"]["by_category"][cat]
        lines.append(f"| {cat} | {ca['n']} | {ca['pass']}/{ca['n']} ({ca['accuracy']:.0%}) "
                     f"| {cb['pass']}/{cb['n']} ({cb['accuracy']:.0%}) "
                     f"| {(ca['accuracy']-cb['accuracy'])*100:+.0f} |")
    sa, sb = a["summary"], b["summary"]
    lines += [f"| **Overall** | {sa['n']} | **{sa['pass']}/{sa['n']} ({sa['accuracy']:.0%})** "
              f"| **{sb['pass']}/{sb['n']} ({sb['accuracy']:.0%})** "
              f"| **{(sa['accuracy']-sb['accuracy'])*100:+.0f}** |", "",
              f"Paired: A wins {s['a_wins']}, B wins {s['b_wins']}, ties {s['ties']}. "
              f"Accuracy diff A−B = {s['accuracy_diff_a_minus_b']:+.1%} "
              f"(95% bootstrap CI {s['diff_ci95_bootstrap'][0]:+.1%} … "
              f"{s['diff_ci95_bootstrap'][1]:+.1%}, seed 42).", "",
              "## Failures (inspect before believing any number)", ""]
    for label, sys_ in (("A", a), ("B", b)):
        fails = [r for r in sys_["rows"] if not r["pass"]]
        lines.append(f"### {label} failures: {len(fails)}")
        lines += [f"- `{r['id']}` ({r['category']}): {r['detail']}"
                  + (f" ERROR {r['error']}" if r["error"] else "") for r in fails] or ["- none"]
        lines.append("")
    lines += ["## Method & limits", "",
              "- Temperature 0, single sample per task, exact-match style scoring "
              "(see README.md). Small n ⇒ wide CIs; treat <10pp gaps as noise.",
              "- Tasks are public in this repo: a model trained on them will "
              "inflate scores. Keep a private held-out set for real decisions.",
              "- Dialect/honesty scoring is phrase-based: it can mark a correct "
              "paraphrase wrong and a keyword-stuffed answer right. Human-review "
              "failures (and a sample of passes) before publishing."]
    return "\n".join(lines) + "\n"

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", default=str(HERE / "tasks.jsonl"))
    ap.add_argument("--a", required=True, help="mock:jabar | URL;model=NAME[;key_env=VAR]")
    ap.add_argument("--b", required=True, help="mock:base  | URL;model=NAME[;key_env=VAR]")
    ap.add_argument("--category", help="only run this category")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-code-exec", action="store_true",
                    help="execute model code for code tasks (sandbox only!)")
    ap.add_argument("--out", help="write full results JSON here")
    ap.add_argument("--report", help="write Markdown report here")
    args = ap.parse_args(argv)
    tasks = load_tasks(args.tasks, args.category, args.limit)
    if not tasks:
        raise SystemExit("no tasks selected")
    result = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "tasks_file": str(args.tasks), "allow_code_exec": args.allow_code_exec,
              "systems": {}}
    rows = {}
    for key, spec in (("a", args.a), ("b", args.b)):
        client = make_client(spec)
        rows[key] = run_system(client, tasks, args.allow_code_exec)
        result["systems"][key] = {"name": client.name,
                                  "summary": summarise(rows[key]),
                                  "rows": rows[key]}
    result["paired"] = paired_stats(rows["a"], rows["b"])
    report = render_report(result)
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(f"[wrote {args.out}]", file=sys.stderr)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
        print(f"[wrote {args.report}]", file=sys.stderr)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
