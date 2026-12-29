"""Prompt library loader: master + action prompts."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent / "prompts"

def registry():
    return json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))

def master(lang="ar"):
    return (ROOT / f"master_{lang}.md").read_text(encoding="utf-8")

def action(action_id):
    reg = registry()
    for a in reg["actions"]:
        if a["id"] == action_id:
            return (ROOT / a["file"]).read_text(encoding="utf-8")
    raise KeyError(action_id)

def compose(lang="ar", actions=(), memory_context="", user_context=""):
    parts = [master(lang)]
    for a in actions:
        parts.append(action(a))
    if memory_context:
        parts.append("## Memory context\n" + memory_context)
    if user_context:
        parts.append("## User context\n" + user_context)
    return "\n\n".join(parts)
