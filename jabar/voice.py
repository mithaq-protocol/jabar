"""Arabic voice pipeline hooks: whisper.cpp STT + Piper TTS (local, no key).

Endpoints via env: JABAR_WHISPER_URL (default http://127.0.0.1:9001),
JABAR_PIPER_URL (default http://127.0.0.1:5000). Honest not-running status
with exact start commands when absent.
"""
import json, os, urllib.request
from .backends import health

def voice_status(environ=None):
    env = os.environ if environ is None else environ
    w = env.get("JABAR_WHISPER_URL", "http://127.0.0.1:9001")
    p = env.get("JABAR_PIPER_URL", "http://127.0.0.1:5000")
    return {"stt": {"engine": "whisper.cpp", "url": w, "live": health(w),
                    "start": "whisper-server -m ggml-base.bin --port 9001",
                    "arabic": "99 languages incl. Arabic, runs on phone/server"},
            "tts": {"engine": "Piper (Arabic Kareem)", "url": p, "live": health(p),
                    "start": "docker compose up piper",
                    "arabic": "native Arabic voice, offline"}}

def transcribe(audio_bytes, lang="ar", environ=None):
    env = os.environ if environ is None else environ
    url = env.get("JABAR_WHISPER_URL", "http://127.0.0.1:9001").rstrip("/")
    if not health(url):
        return {"mode": "mock", "text": None,
                "note": "whisper.cpp غير مشغّل: whisper-server -m ggml-base.bin --port 9001"}
    req = urllib.request.Request(url + "/inference", data=audio_bytes,
                                 headers={"Content-Type": "audio/wav"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return {"mode": "live", "text": json.loads(r.read()).get("text", "")}

def speak(text, environ=None):
    env = os.environ if environ is None else environ
    url = env.get("JABAR_PIPER_URL", "http://127.0.0.1:5000").rstrip("/")
    if not health(url):
        return {"mode": "mock", "audio_b64": None,
                "note": "Piper غير مشغّل: docker compose up piper (صوت عربي Kareem)"}
    req = urllib.request.Request(url + "/", data=text.encode(),
                                 headers={"Content-Type": "text/plain"}, method="POST")
    import base64
    with urllib.request.urlopen(req, timeout=60) as r:
        return {"mode": "live", "audio_b64": base64.b64encode(r.read()).decode()}
