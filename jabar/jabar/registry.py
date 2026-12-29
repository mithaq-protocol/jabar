import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load_registry(path=None):
    p = Path(path) if path else ROOT / "registry.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    for c in data["components"]:
        env = c.get("endpoint_env", "-")
        c["endpoint"] = os.environ.get(env, c.get("default_endpoint", "-")) if env != "-" else "-"
    return data

def by_category(data, category):
    return [c for c in data["components"] if c["category"] == category]

def get(data, comp_id):
    for c in data["components"]:
        if c["id"] == comp_id:
            return c
    return None
