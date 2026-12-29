import sys, unittest, urllib.error
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jabar import providers
from jabar.backends import execute
from jabar.registry import load_registry
from jabar.router import route

FAKE = "test-key-not-real"

def gemini_reply(text="أهلاً من جبّار"):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

def openai_reply(text="hello from provider"):
    return {"choices": [{"message": {"content": text}}]}

class TestProviderSelection(unittest.TestCase):
    def test_none_configured(self):
        self.assertEqual(providers.configured_providers({}), [])
        result, tried = providers.try_cloud("مرحبا", "chat", {})
        self.assertIsNone(result); self.assertEqual(tried, [])

    def test_order_gemini_first(self):
        env = {"GROQ_API_KEY": FAKE, "GEMINI_API_KEY": FAKE,
               "OPENROUTER_API_KEY": FAKE}
        self.assertEqual(providers.configured_providers(env),
                         ["gemini", "groq", "openrouter"])

    def test_custom_order(self):
        env = {"GROQ_API_KEY": FAKE, "GEMINI_API_KEY": FAKE,
               "JABAR_PROVIDER_ORDER": "groq,gemini"}
        self.assertEqual(providers.configured_providers(env), ["groq", "gemini"])

    def test_gemini_called_key_in_header_not_url(self):
        seen = {}
        def fake_post(url, payload, headers=None, timeout=90):
            seen.update(url=url, payload=payload, headers=headers)
            return gemini_reply()
        with mock.patch.object(providers, "_post_json", fake_post):
            result, _ = providers.try_cloud(
                "من أنت؟", "chat", {"GEMINI_API_KEY": FAKE})
        self.assertEqual(result["mode"], "live")
        self.assertEqual(result["backend"], "gemini")
        self.assertEqual(result["model"], "gemini-3.5-flash")
        self.assertEqual(result["response"], "أهلاً من جبّار")
        self.assertNotIn(FAKE, seen["url"])
        self.assertEqual(seen["headers"]["x-goog-api-key"], FAKE)
        self.assertNotIn(FAKE, str(result))

    def test_groq_openai_shape(self):
        seen = {}
        def fake_post(url, payload, headers=None, timeout=90):
            seen.update(url=url, payload=payload, headers=headers)
            return openai_reply()
        with mock.patch.object(providers, "_post_json", fake_post):
            result, _ = providers.try_cloud("hi", "code", {"GROQ_API_KEY": FAKE})
        self.assertEqual(result["backend"], "groq")
        self.assertIn("api.groq.com", seen["url"])
        self.assertEqual(seen["headers"]["Authorization"], f"Bearer {FAKE}")
        self.assertEqual(seen["payload"]["messages"][1]["content"], "hi")

    def test_fallback_to_next_provider_on_error(self):
        calls = []
        def fake_post(url, payload, headers=None, timeout=90):
            calls.append(url)
            if "generativelanguage" in url:
                raise urllib.error.HTTPError(url, 429, "quota", None, None)
            return openai_reply("groq answered")
        env = {"GEMINI_API_KEY": FAKE, "GROQ_API_KEY": FAKE}
        with mock.patch.object(providers, "_post_json", fake_post):
            result, tried = providers.try_cloud("مرحبا", "chat", env)
        self.assertEqual(result["backend"], "groq")
        self.assertEqual(result["response"], "groq answered")
        self.assertEqual(tried, [{"backend": "gemini", "status": "error: http 429"}])
        self.assertNotIn(FAKE, str(result) + str(tried))

    def test_model_override(self):
        env = {"GEMINI_API_KEY": FAKE, "GEMINI_MODEL": "gemini-custom"}
        with mock.patch.object(providers, "_post_json",
                               lambda *a, **k: gemini_reply()):
            result, _ = providers.try_cloud("hi", "chat", env)
        self.assertEqual(result["model"], "gemini-custom")

    def test_non_text_capability_skips_cloud(self):
        with mock.patch.object(providers, "_post_json") as post:
            result, tried = providers.try_cloud(
                "ارسم صورة", "image", {"GEMINI_API_KEY": FAKE})
        self.assertIsNone(result); post.assert_not_called()

class TestExecuteIntegration(unittest.TestCase):
    def _dead_registry(self):
        reg = load_registry()
        for c in reg["components"]:
            if c["endpoint"] != "-":
                c["endpoint"] = "http://127.0.0.1:9"
        return reg

    def test_cloud_wins_over_local_and_mock(self):
        with mock.patch.object(providers, "_post_json",
                               lambda *a, **k: gemini_reply("رد حقيقي")):
            out = execute(self._dead_registry(), route("من أنت؟"), "من أنت؟",
                          environ={"GEMINI_API_KEY": FAKE})
        self.assertEqual(out["mode"], "live")
        self.assertEqual(out["response"], "رد حقيقي")

    def test_honest_mock_when_no_key(self):
        out = execute(self._dead_registry(), route("من أنت؟"), "من أنت؟",
                      environ={})
        self.assertEqual(out["mode"], "mock")
        self.assertIn("JABAR_BRAIN_URL", out["response"] + out["note"])
        self.assertNotIn("[JABAR mock]", out["response"])

if __name__ == "__main__":
    unittest.main()

class TestDatabricks(unittest.TestCase):
    def test_requires_host_and_token(self):
        self.assertEqual(providers.configured_providers(
            {"DATABRICKS_TOKEN": FAKE}), [])
        self.assertEqual(providers.configured_providers(
            {"DATABRICKS_HOST": "ws.example.com"}), [])
        self.assertEqual(providers.configured_providers(
            {"DATABRICKS_HOST": "ws.example.com", "DATABRICKS_TOKEN": FAKE}),
            ["databricks"])

    def test_gateway_call_token_header_only(self):
        seen = {}
        def fake_post(url, payload, headers=None, timeout=90):
            seen.update(url=url, payload=payload, headers=headers)
            return openai_reply("رد داتابريكس")
        env = {"DATABRICKS_HOST": "https://ws.example.com/",
               "DATABRICKS_TOKEN": FAKE}
        with mock.patch.object(providers, "_post_json", fake_post):
            result, _ = providers.try_cloud("من أنت؟", "chat", env)
        self.assertEqual(result["backend"], "databricks")
        self.assertEqual(result["response"], "رد داتابريكس")
        self.assertEqual(seen["url"],
            "https://ws.example.com/ai-gateway/mlflow/v1/chat/completions")
        self.assertEqual(seen["headers"]["Authorization"], f"Bearer {FAKE}")
        self.assertNotIn(FAKE, seen["url"] + str(result))
        self.assertEqual(seen["payload"]["model"],
                         "databricks-qwen3-next-80b-a3b-instruct")

    def test_error_sanitized_and_fallback(self):
        def fake_post(url, payload, headers=None, timeout=90):
            if "ai-gateway" in url:
                raise urllib.error.HTTPError(url, 401, "bad token", None, None)
            return gemini_reply("بديل")
        env = {"DATABRICKS_HOST": "ws.example.com", "DATABRICKS_TOKEN": FAKE,
               "GEMINI_API_KEY": FAKE}
        with mock.patch.object(providers, "_post_json", fake_post):
            result, tried = providers.try_cloud("مرحبا", "chat", env)
        self.assertEqual(result["backend"], "gemini")
        self.assertEqual(tried, [{"backend": "databricks",
                                  "status": "error: http 401"}])
        self.assertNotIn(FAKE, str(result) + str(tried))
