"""Backend calls with health checks and honest mock fallback.

When a specialist backend (Ollama, ComfyUI, ...) is not running, JABAR
does not pretend: it returns mode="mock" with the exact command to start
the real backend. When it is running, requests go to it for real.
"""
import json, os, urllib.request, urllib.error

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


def try_own_brain(prompt, capability, environ=None):
    """JABAR's OWN brain, no API key: JABAR_BRAIN_URL = HF Space or llama-server."""
    env = os.environ if environ is None else environ
    url = (env.get("JABAR_BRAIN_URL") or "").rstrip("/")
    if not url or capability not in ("chat", "code", "agent", "rag"):
        return None, []
    tried = []
    # 1) OpenAI-compatible (llama-server on Termux / Ollama)
    try:
        text = call_openai_compatible(url, env.get("JABAR_BRAIN_MODEL", "qwen3-1.7b"), prompt)
        if text.strip():
            return {"mode": "live", "backend": "jabar-brain", "model": "Qwen3 (own)",
                    "capability": capability, "response": text, "tried": tried}, tried
    except Exception as e:
        tried.append({"backend": "jabar-brain-openai", "status": f"error: {e}"})
    # 2) Gradio Space queue API (HF ZeroGPU)
    try:
        job = _post_json(url + "/gradio_api/call/chat", {"data": [prompt, []]}, timeout=30)
        eid = job.get("event_id")
        req = urllib.request.Request(url + f"/gradio_api/call/chat/{eid}")
        with urllib.request.urlopen(req, timeout=120) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("data:"):
                    data = json.loads(line[5:])
                    text = data[0] if isinstance(data, list) and data else ""
                    if str(text).strip():
                        return {"mode": "live", "backend": "jabar-brain-hf",
                                "model": "Qwen3-4B ZeroGPU (own)", "capability": capability,
                                "response": str(text), "tried": tried}, tried
    except Exception as e:
        tried.append({"backend": "jabar-brain-hf", "status": f"error: {e}"})
    return None, tried

def execute(registry, plan, prompt, environ=None, persona=None):
    """Own brain first (no key), optional cloud keys, local, honest mock.

    persona: optional key from personas.PERSONAS; its instruction is
    prepended for own/local brains and merged into the cloud system
    prompt. Unknown personas fall back to fusha.
    """
    from .registry import get
    from .providers import try_cloud, SYSTEM_PROMPT
    from .personas import PERSONAS, normalize_persona, persona_prompt
    persona = normalize_persona(persona) if persona else None
    if persona:
        prompt = f"[شخصية جبّار: {PERSONAS[persona]['name']}] {persona_prompt(persona)}\n{prompt}"
    own, tried = try_own_brain(prompt, plan["capability"], environ)
    if own:
        own["persona"] = persona
        return own
    cloud, cloud_tried = try_cloud(prompt, plan["capability"], environ,
                                   system=(SYSTEM_PROMPT + " " + persona_prompt(persona)) if persona else None)
    tried += cloud_tried
    if cloud:
        cloud["persona"] = persona
        return cloud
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
                        "persona": persona, "tried": tried}
            return {"mode": "live", "backend": bid, "model": plan["model"],
                    "capability": plan["capability"], "response": text,
                    "persona": persona, "tried": tried}
        except Exception as e:
            tried.append({"backend": bid, "status": f"error: {e}"})
    return {"mode": "mock", "backend": None, "model": plan["model"],
            "capability": plan["capability"],
            "response": _mock_response(plan, prompt), "persona": persona,
            "tried": tried,
            "note": "عقل جبّار الخاص غير موصول بعد: شغّل termux/jabar-brain.sh "
                    "على هاتفك أو انشر hf-space على Hugging Face، ثم ضع رابطه في "
                    "JABAR_BRAIN_URL. بلا أي مفتاح API."}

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
    return ("وضع تجريبي: جبّار شغال، لكن عقله الخاص غير موصول بعد. "
            "شغّل عقل الهاتف (termux/jabar-brain.sh) أو انشر hf-space، "
            "وسيجيبك بنموذجه المفتوح بلا أي مفتاح.")
