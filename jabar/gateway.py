"""JABAR unified API gateway (stdlib only)."""
import json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .registry import load_registry
from .router import route
from .backends import execute, health
from .providers import configured_providers, brain_status
from .prompts import registry as prompt_registry, compose
from .swarm import run_swarm
from .tools import run_tool, TOOLS, TOOL_META
from .memory import Memory
from .semantic import SemanticIndex
from .scheduler import Scheduler
from .approvals import Approvals
from .voice import voice_status
from .mithaq_trust import risk_check
from .personas import PERSONAS, list_personas, normalize_persona
from .examples import EXAMPLE_FLOWS

MEMORY = Memory(os.environ.get("JABAR_MEMORY_DB", ":memory:"))
SEMANTIC = SemanticIndex()
SCHEDULER = Scheduler()
APPROVALS = Approvals()

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = load_registry()
API_KEY = os.environ.get("JABAR_API_KEY", "")

CAP_ENDPOINTS = {
    "/v1/chat": "chat", "/v1/code": "code", "/v1/agent": "agent",
    "/v1/image": "image", "/v1/rag": "rag", "/v1/embed": "embed",
    "/v1/voice/transcribe": "voice_stt", "/v1/voice/speak": "voice_tts",
}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth_ok(self):
        return not API_KEY or self.headers.get("Authorization") == f"Bearer {API_KEY}"

    def do_GET(self):
        if self.path in ("/", "/dashboard"):
            html = (ROOT / "dashboard" / "index.html").read_bytes()
            return self._send(200, html, "text/html")
        if self.path == "/health":
            comps = REGISTRY["components"]
            live = [c["id"] for c in comps if c["endpoint"] != "-" and health(c["endpoint"])]
            cloud = configured_providers()
            own = bool((os.environ.get("JABAR_BRAIN_URL") or "").strip())
            status = brain_status(own_brain=own)
            if not status["active"] and live:
                status["mode"] = "live"
                status["active"] = {"name": live[0], "label": live[0], "model": "local"}
            return self._send(200, {"status": "ok", "name": "JABAR", "version": "4.0",
                                    "components": len(comps), "live_backends": live,
                                    "cloud_providers": cloud,
                                    "free_providers": ([status["free_fallback"]]
                                                       if status.get("free_fallback")
                                                       else []),
                                    "brain_status": status,
                                    "brain": status["mode"] if status["active"]
                                    else ("live" if live else "mock")})
        if self.path == "/v1/brain":
            own = bool((os.environ.get("JABAR_BRAIN_URL") or "").strip())
            return self._send(200, brain_status(own_brain=own))
        if self.path == "/v1/examples":
            return self._send(200, {"examples": EXAMPLE_FLOWS})
        if self.path == "/v1/tools":
            return self._send(200, {"tools": TOOLS, "meta": TOOL_META})
        if self.path == "/v1/personas":
            return self._send(200, {"personas": PERSONAS, "list": list_personas(),
                                    "default": "fusha"})
        if self.path == "/v1/voice/status":
            return self._send(200, voice_status())
        if self.path == "/v1/briefing":
            return self._send(200, {"briefing": SCHEDULER.briefing(MEMORY, MEMORY)})
        if self.path == "/v1/memory":
            return self._send(200, {"goals": MEMORY.goals(),
                                    "tracking": MEMORY.open_tracking(),
                                    "recent": MEMORY.recent(10),
                                    "counts": MEMORY.counts(),
                                    "semantic_docs": len(SEMANTIC)})
        if self.path == "/v1/prompts":
            return self._send(200, prompt_registry())
        if self.path == "/v1/components":
            return self._send(200, REGISTRY)
        if self.path == "/v1/models":
            models = [c for c in REGISTRY["components"] if c["category"] in ("model", "image-model", "embedding")]
            return self._send(200, {"models": models})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._auth_ok():
            return self._send(401, {"error": "unauthorized"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 1_000_000:
                return self._send(413, {"error": "body too large"})
            data = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self._send(400, {"error": "invalid json"})
        prompt = str(data.get("prompt") or data.get("text") or "")
        if self.path == "/v1/prompt/compose":
            return self._send(200, {"prompt": compose(data.get("lang","ar"), data.get("actions",[]))})
        if self.path == "/v1/swarm":
            if not prompt:
                return self._send(400, {"error": "prompt required"})
            return self._send(200, run_swarm(REGISTRY, prompt,
                                             include_coder=data.get("coder", True)))
        if self.path.startswith("/v1/tools/"):
            try:
                return self._send(200, run_tool(self.path.rsplit("/",1)[1], data))
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if self.path == "/v1/mithaq/risk-check":
            return self._send(200, risk_check(data))
        if self.path == "/v1/memory/remember":
            MEMORY.remember(prompt, data.get("kind","fact"))
            SEMANTIC.add(f"mem-{len(SEMANTIC)+1}", prompt)
            return self._send(200, {"ok": True})
        if self.path == "/v1/memory/search":
            return self._send(200, {"semantic": SEMANTIC.search(prompt, k=5),
                                    "keyword": MEMORY.search(prompt)})
        if self.path == "/v1/memory/goal":
            return self._send(200, {"id": MEMORY.goal(prompt, data.get("next_action",""))})
        if self.path == "/v1/memory/track":
            return self._send(200, {"id": MEMORY.track(prompt, data.get("detail",""))})
        if self.path == "/v1/approvals":
            return self._send(200, APPROVALS.request(data.get("action",""),
                                                     data.get("detail","")))
        if self.path == "/v1/route":
            return self._send(200, route(prompt, data.get("capability")))
        cap = CAP_ENDPOINTS.get(self.path)
        if cap is None and self.path == "/v1/ask":
            cap = None  # auto-classify
        elif cap is None:
            return self._send(404, {"error": "not found"})
        if not prompt:
            return self._send(400, {"error": "prompt required"})
        plan = route(prompt, cap)
        return self._send(200, execute(REGISTRY, plan, prompt,
                                       persona=data.get("persona")))

def serve(host="0.0.0.0", port=8090):
    print(f"JABAR gateway on http://{host}:{port}  (dashboard at /)")
    ThreadingHTTPServer((host, port), Handler).serve_forever()

if __name__ == "__main__":
    serve(port=int(os.environ.get("PORT", "8090")))
