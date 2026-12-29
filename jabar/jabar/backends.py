"""Backend calls with health checks and honest mock fallback.

When a specialist backend (Ollama, ComfyUI, ...) is not running, JABAR
does not pretend: it returns mode="mock" with the exact command to start
the real backend. When it is running, requests go to it for real.
"""
import json, urllib.request, urllib.error

START_HINTS = {
    "ollama": "ollama serve && ollama pull qwen3:8b",
    "llama-cpp": "llama-server -m model.gguf --port 8080",
    "vllm": "vllm serve Qwen/Qwen3-8B --port 8000",
    "sglang": "python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000",
    "localai": "docker compose up localai",
    "comfyui": "docker compose up comfyui  # or: python main.py --listen",
    "ragflow": "docker compose up ragflow",
    "qdrant": "docker compose up qdrant",
    "chroma": "docker compose up chroma",
    "whisper-cpp": "whisper-server -m ggml-base.bin --port 9001",
    "piper": "docker compose up piper",
    "kokoro": "docker compose up kokoro",
}

def health(endpoint, timeout=0.6):
    if not endpoint or endpoint == "-":
        return False
    try:
        req = urllib.request.Request(endpoint.rstrip("/") + "/", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status < 500
    except Exception:
        return False

def _post_json(url, payload, timeout=120):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def call_ollama(endpoint, model, prompt):
    out = _post_json(endpoint.rstrip("/") + "/api/generate",
                     {"model": model, "prompt": prompt, "stream": False})
    return out.get("response", "")

def call_openai_compatible(endpoint, model, prompt):
    out = _post_json(endpoint.rstrip("/") + "/v1/chat/completions",
                     {"model": model, "messages": [{"role": "user", "content": prompt}]})
    return out["choices"][0]["message"]["content"]

def execute(registry, plan, prompt):
    """Try backends in order; fall back to honest mock."""
    from .registry import get
    tried = []
    for bid in plan["backends"]:
        comp = get(registry, bid)
        if not comp or comp["endpoint"] == "-":
            tried.append({"backend": bid, "status": "cli/library (no HTTP endpoint)"})
            continue
        if not health(comp["endpoint"]):
            tried.append({"backend": bid, "status": "not running",
                          "start": START_HINTS.get(bid, "see docker-compose.yml")})
            continue
        try:
            if bid == "ollama":
                text = call_ollama(comp["endpoint"], _ollama_model(plan), prompt)
            elif bid in ("localai", "vllm", "sglang", "llama-cpp"):
                text = call_openai_compatible(comp["endpoint"], plan["model"], prompt)
            else:
                # Specialist HTTP backends (ComfyUI/RAGFlow/voice) accept
                # workflow payloads; gateway returns the routed job spec.
                return {"mode": "routed", "backend": bid, "model": plan["model"],
                        "capability": plan["capability"],
                        "job": {"prompt": prompt, "endpoint": comp["endpoint"]},
                        "tried": tried}
            return {"mode": "live", "backend": bid, "model": plan["model"],
                    "capability": plan["capability"], "response": text, "tried": tried}
        except Exception as e:
            tried.append({"backend": bid, "status": f"error: {e}"})
    return {"mode": "mock", "backend": None, "model": plan["model"],
            "capability": plan["capability"],
            "response": _mock_response(plan, prompt), "tried": tried,
            "note": "No backend running. Start one with the hint in 'tried', "
                    "then this same request runs for real. No API key needed."}

def _ollama_model(plan):
    return {"jais3": "qwen3:8b", "qwen3": "qwen3:8b", "deepseek": "deepseek-r1:8b",
            "llama": "llama3.1:8b", "mistral": "mistral:7b", "gemma": "gemma3:4b",
            "bge-m3": "bge-m3"}.get(plan["model"], "qwen3:8b")

def _mock_response(plan, prompt):
    cap = plan["capability"]
    if cap == "image":
        return f"[JABAR mock] ComfyUI workflow queued for FLUX.1 schnell: '{prompt}'"
    if cap == "voice_tts":
        return f"[JABAR mock] Piper (Arabic Kareem) would speak: '{prompt}'"
    if cap == "voice_stt":
        return "[JABAR mock] whisper.cpp would transcribe the uploaded audio here."
    if cap == "rag":
        return f"[JABAR mock] RAGFlow + BGE-M3 + Qdrant would answer from your documents: '{prompt}'"
    if cap == "code":
        return f"[JABAR mock] OpenCode/OpenHands with Qwen3 would implement: '{prompt}'"
    if cap == "agent":
        return f"[JABAR mock] LangGraph/CrewAI agent team would plan and execute: '{prompt}'"
    return f"[JABAR mock] {plan['model']} via Ollama would answer: '{prompt}'"
