"""JABAR unified API gateway (stdlib only)."""
import json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .registry import load_registry
from .router import route
from .backends import execute, health
from .providers import configured_providers
from .prompts import registry as prompt_registry, compose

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
            return self._send(200, {"status": "ok", "name": "JABAR",
                                    "components": len(comps), "live_backends": live,
                                    "cloud_providers": cloud,
                                    "brain": "live" if cloud or live else "mock"})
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
        return self._send(200, execute(REGISTRY, plan, prompt))

def serve(host="0.0.0.0", port=8090):
    print(f"JABAR gateway on http://{host}:{port}  (dashboard at /)")
    ThreadingHTTPServer((host, port), Handler).serve_forever()

if __name__ == "__main__":
    serve(port=int(os.environ.get("PORT", "8090")))
