"""JABAR agent swarm: planner -> researcher -> coder -> critic -> reviewer.

Each role calls the brain (own-brain first via backends.execute). With no
brain connected, roles return honest structured scaffolds (mode=mock) so the
pipeline, scoring and UI are real; answers become real the moment a brain is
connected. Quality is scored by quality.score_answer + critic pass.
"""
from .quality import score_answer, verify_claims

ROLES = [
    ("planner", "المخطط", "Break the task into 3-5 concrete steps. Reply with the plan only."),
    ("researcher", "الباحث", "Gather the key facts needed. Cite uncertainty honestly."),
    ("coder", "المبرمج", "Implement the solution / produce the concrete deliverable."),
    ("critic", "الناقد", "Attack the draft: errors, gaps, risks. List fixes."),
    ("reviewer", "المراجع", "Produce the final polished answer applying the critic's fixes."),
]

def _ask(registry, role_en, instruction, task, context):
    from .router import route
    from .backends import execute
    prompt = (f"[JABAR swarm role: {role_en}] {instruction}\n"
              f"Task: {task}\nContext so far:\n{context[-4000:]}")
    plan = route(task, "code" if role_en == "coder" else "agent")
    out = execute(registry, plan, prompt)
    return out.get("response", ""), out.get("mode", "mock"), out.get("backend")

def run_swarm(registry, task, include_coder=True):
    steps, context, modes = [], "", []
    for role_en, role_ar, instruction in ROLES:
        if role_en == "coder" and not include_coder:
            continue
        text, mode, backend = _ask(registry, role_en, instruction, task, context)
        modes.append(mode)
        q = score_answer(task, text) if text else {"overall": 0.0, "confidence": 0.0}
        steps.append({"role": role_en, "role_ar": role_ar, "mode": mode,
                      "backend": backend, "output": text,
                      "quality": round(q["overall"], 3),
                      "confidence": round(q["confidence"], 3)})
        context += f"\n[{role_en}] {text}\n"
    final = steps[-1]["output"] if steps else ""
    claims = verify_claims(final) if final else {}
    live = any(m == "live" for m in modes)
    return {"task": task, "mode": "live" if live else "mock",
            "steps": steps, "final": final,
            "quality": round(sum(s["quality"] for s in steps) / max(len(steps), 1), 3),
            "claims": claims,
            "note": None if live else "السرب شغال هيكلياً؛ وصّل عقل جبّار "
                    "(JABAR_BRAIN_URL) لتصبح كل الأدوار حقيقية بلا مفاتيح."}
