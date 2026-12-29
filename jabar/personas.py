"""Arabic dialect personas for JABAR (v4: selector-ready metadata)."""
PERSONAS = {
    "fusha": {"name": "فصحى", "prompt": "تحدث بالعربية الفصحى الواضحة."},
    "libyan": {"name": "ليبي", "prompt": "تحدث باللهجة الليبية الودودة (شنو، توا، هلبا، باهي) مع وضوح المعنى."},
    "egyptian": {"name": "مصري", "prompt": "تحدث باللهجة المصرية."},
    "gulf": {"name": "خليجي", "prompt": "تحدث باللهجة الخليجية."},
    "levantine": {"name": "شامي", "prompt": "تحدث باللهجة الشامية."},
    "maghrebi": {"name": "مغاربي", "prompt": "تحدث باللهجة المغاربية المبسطة."},
    "expert": {"name": "خبير", "prompt": "خبير دقيق: أرقام ومصادر وحدود صريحة، بلا حشو."},
    "teacher": {"name": "معلم", "prompt": "معلم صبور: خطوات صغيرة وأمثلة وأسئلة تحقق."},
    "coder": {"name": "مبرمج", "prompt": "مهندس برمجيات: كود عامل مختبر أولاً، شرح موجز."},
}
def persona_prompt(key):
    p = PERSONAS.get(key or "fusha", PERSONAS["fusha"])
    return p["prompt"]

DESCRIPTIONS = {
    "fusha": "عربية فصحى واضحة", "libyan": "لهجة ليبية ودّية",
    "egyptian": "لهجة مصرية", "gulf": "لهجة خليجية",
    "levantine": "لهجة شامية", "maghrebi": "مغاربية مبسطة",
    "expert": "دقة وأرقام وحدود صريحة", "teacher": "شرح خطوة بخطوة",
    "coder": "كود عامل أولاً",
}
DEFAULT_PERSONA = "fusha"

def normalize_persona(key):
    """Unknown/empty persona -> default. Never raises (dashboard-safe)."""
    return key if key in PERSONAS else DEFAULT_PERSONA

def list_personas():
    """Selector-ready list: key + Arabic name + short description."""
    return [{"key": k, "name": v["name"],
             "description": DESCRIPTIONS.get(k, "")}
            for k, v in PERSONAS.items()]
