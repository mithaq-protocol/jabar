"""Task routing: one request in, the right specialist out."""
import re

# capability -> ordered backend preference (component ids)
ROUTES = {
    "chat":    ["ollama", "localai", "vllm", "sglang", "llama-cpp"],
    "code":    ["opencode", "openhands", "aider", "cline", "ollama"],
    "agent":   ["langgraph", "crewai", "openhands", "ollama"],
    "voice_stt": ["whisper-cpp", "whisper"],
    "voice_tts": ["piper", "kokoro"],
    "image":   ["comfyui", "diffusers"],
    "rag":     ["ragflow", "llamaindex", "qdrant", "chroma"],
    "embed":   ["bge-m3", "ollama"],
    "video":   ["wan", "mochi", "ltx-video", "cogvideox"],
    "vision":  ["qwen-vl", "minicpm-v", "florence2", "moondream"],
    "ocr":     ["paddleocr", "surya", "docling", "tesseract"],
    "audio_gen": ["stable-audio", "musicgen"],
    "browser": ["browser-use", "playwright", "stagehand", "searxng"],
    "memory":  ["mem0", "letta", "zep"],
    "search":  ["searxng", "firecrawl"],
}

# model choice by capability + language
MODELS = {
    "chat_ar": "jais3", "chat": "qwen3", "code": "qwen3",
    "reasoning": "deepseek", "phone": "gemma", "fast": "mistral",
    "ecosystem": "llama", "image": "flux", "embed": "bge-m3", "video": "wan", "vision": "qwen-vl", "ocr": "paddleocr", "audio_gen": "stable-audio", "browser": "browser-use", "search": "searxng", "memory": "mem0",
}

KEYWORDS = {
    "code": ["code", "bug", "function", "python", "javascript", "كود", "برمج", "خطأ", "دالة", "سكريبت", "موقع", "تطبيق"],
    "image": ["image", "picture", "draw", "logo", "صورة", "ارسم", "شعار", "تصميم صورة"],
    "voice_stt": ["transcribe", "speech to text", "فرغ", "تفريغ صوت", "حوّل الصوت"],
    "voice_tts": ["speak", "read aloud", "text to speech", "انطق", "اقرأ بصوت", "حوّل النص لصوت"],
    "rag": ["document", "pdf", "search my files", "مستند", "ابحث في ملفاتي", "لخص الملف"],
    "agent": ["agent team", "research and build", "plan and execute", "فريق وكلاء", "ابحث وابني", "خطط ونفذ"],
    "embed": ["embedding", "vectorize", "تضمين", "متجهات"],
    "video": ["video", "animate", "فيديو", "حرّك", "انيميشن"],
    "vision": ["what is in this image", "describe image", "صف الصورة", "شنو في الصورة"],
    "ocr": ["ocr", "extract text", "استخرج النص", "اقرأ المستند"],
    "audio_gen": ["music", "song", "موسيقى", "أغنية", "لحن"],
    "browser": ["browse", "open website", "book", "احجز", "افتح موقع", "تصفح"],
    "search": ["search web", "latest news", "ابحث في الويب", "آخر الأخبار"],
}

ARABIC = re.compile(r"[\u0600-\u06FF]")

PRIORITY = ["ocr","vision","video","voice_stt","voice_tts","browser","search","audio_gen","code","rag","agent","embed","image"]
def classify(text):
    t = (text or "").lower()
    for cap in PRIORITY:
        words = KEYWORDS.get(cap, [])
        if any(w in t for w in words):
            return cap
    return "chat"

def pick_model(capability, text=""):
    if capability == "image":
        return MODELS["image"]
    if capability == "embed":
        return MODELS["embed"]
    if capability in ("chat", "rag", "agent") and ARABIC.search(text or ""):
        return MODELS["chat_ar"]
    return MODELS.get(capability, MODELS["chat"])

def route(text, capability=None):
    cap = capability or classify(text)
    return {
        "capability": cap,
        "model": pick_model(cap, text),
        "backends": ROUTES.get(cap, ROUTES["chat"]),
        "arabic": bool(ARABIC.search(text or "")),
    }
