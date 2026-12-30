import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jabar.registry import load_registry, by_category, get
from jabar.router import classify, route, pick_model
from jabar.backends import execute

class TestRegistry(unittest.TestCase):
    def setUp(self): self.reg = load_registry()
    def test_thirty_components(self):
        self.assertGreaterEqual(len(self.reg["components"]), 110)
    def test_all_have_license_flags(self):
        for c in self.reg["components"]:
            self.assertIn(c["license_flag"],
                ("open", "conditional", "copyleft", "check-release", "open-core"))
    def test_categories_cover_stack(self):
        cats = {c["category"] for c in self.reg["components"]}
        for need in ("serving", "model", "agent", "voice-stt", "voice-tts",
                     "image", "rag", "embedding", "vector-db", "frontend"):
            self.assertIn(need, cats)
    def test_conditional_licenses_flagged(self):
        self.assertEqual(get(self.reg, "llama")["license_flag"], "conditional")
        self.assertEqual(get(self.reg, "flux")["license_flag"], "conditional")
        self.assertEqual(get(self.reg, "qwen3")["license_flag"], "open")

class TestRouter(unittest.TestCase):
    def test_classify_arabic_code(self):
        self.assertEqual(classify("اكتب كود بايثون"), "code")
    def test_classify_image(self):
        self.assertEqual(classify("ارسم صورة مدينة"), "image")
    def test_classify_chat_default(self):
        self.assertEqual(classify("مرحبا كيف حالك"), "chat")
    def test_arabic_chat_picks_jais(self):
        self.assertEqual(route("ما هي عاصمة ليبيا؟")["model"], "jais3")
    def test_english_chat_picks_qwen(self):
        self.assertEqual(route("What is the capital of Libya?")["model"], "qwen3")
    def test_route_has_backends(self):
        self.assertIn("ollama", route("hello")["backends"])

class TestExecute(unittest.TestCase):
    def test_mock_fallback_honest(self):
        reg = load_registry()
        # point every backend at a dead port so fallback is deterministic
        for c in reg["components"]:
            if c["endpoint"] != "-":
                c["endpoint"] = "http://127.0.0.1:9"
        out = execute(reg, route("مرحبا"), "مرحبا",
                      environ={"JABAR_POLLINATIONS": "off"})
        self.assertEqual(out["mode"], "mock")
        self.assertIn("note", out)
        self.assertTrue(out["tried"])

if __name__ == "__main__":
    unittest.main()
