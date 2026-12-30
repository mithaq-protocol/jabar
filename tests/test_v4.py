"""JABAR v4: brain pill data, personas in chat, Mithaq tab API, examples."""
import json, os, threading, unittest, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from jabar.backends import execute
from jabar.examples import EXAMPLE_FLOWS
from jabar.memory import Memory
from jabar.mithaq_trust import risk_check
from jabar.personas import list_personas, normalize_persona
from jabar.providers import brain_status
from jabar.registry import load_registry
from jabar.router import route
from jabar.tools import TOOL_META, TOOLS

FAKE = "fake-token-must-never-leak-123"
ROOT = Path(__file__).resolve().parent.parent


class TestBrainStatus(unittest.TestCase):
    def test_databricks_provider_and_model_no_token_leak(self):
        env = {"DATABRICKS_HOST": "https://secret-ws.example.com",
               "DATABRICKS_TOKEN": FAKE}
        s = brain_status(env)
        self.assertEqual(s["mode"], "live")
        self.assertEqual(s["active"]["name"], "databricks")
        self.assertEqual(s["active"]["label"], "Databricks AI Gateway")
        self.assertEqual(s["active"]["model"],
                         "databricks-qwen3-next-80b-a3b-instruct")
        blob = json.dumps(s)
        self.assertNotIn(FAKE, blob)
        self.assertNotIn("secret-ws", blob)  # host never exposed either

    def test_model_override_shown(self):
        env = {"DATABRICKS_HOST": "ws.example.com", "DATABRICKS_TOKEN": FAKE,
               "DATABRICKS_MODEL": "databricks-gpt-oss-120b"}
        self.assertEqual(brain_status(env)["active"]["model"],
                         "databricks-gpt-oss-120b")

    def test_own_brain_first_and_mock_honest(self):
        env = {"GEMINI_API_KEY": FAKE}
        s = brain_status(env, own_brain=True)
        self.assertTrue(s["own_brain_first"])
        self.assertEqual(s["active"]["name"], "jabar-brain")
        empty = brain_status({})
        self.assertEqual(empty["mode"], "live")  # pollinations-free fallback
        self.assertEqual(empty["active"]["label"], "pollinations-free")
        off = brain_status({"JABAR_POLLINATIONS": "off"})
        self.assertEqual(off["mode"], "mock")
        self.assertIsNone(off["active"])
        self.assertTrue(off["note"])
        self.assertNotIn(FAKE, json.dumps(brain_status(env)))


class TestPersonasWired(unittest.TestCase):
    def test_list_and_normalize(self):
        keys = [p["key"] for p in list_personas()]
        self.assertIn("libyan", keys)
        self.assertTrue(all(p["name"] and p["description"]
                            for p in list_personas()))
        self.assertEqual(normalize_persona("nope"), "fusha")
        self.assertEqual(normalize_persona(None), "fusha")

    def test_execute_stamps_persona_mock(self):
        reg = load_registry()
        out = execute(reg, route("شنو الأخبار؟", "chat"), "شنو الأخبار؟",
                      environ={"JABAR_POLLINATIONS": "off"}, persona="libyan")
        self.assertEqual(out["mode"], "mock")  # honest, no brain in env
        self.assertEqual(out["persona"], "libyan")

    def test_execute_unknown_persona_falls_back(self):
        reg = load_registry()
        out = execute(reg, route("hi", "chat"), "hi",
                      environ={"JABAR_POLLINATIONS": "off"},
                      persona="hacker")
        self.assertEqual(out["persona"], "fusha")


class TestExamplesAndMeta(unittest.TestCase):
    def test_example_flows_cover_tabs(self):
        tabs = {e["tab"] for e in EXAMPLE_FLOWS}
        self.assertTrue({"chat", "swarm", "tools", "memory", "mithaq"} <= tabs)
        for e in EXAMPLE_FLOWS:
            self.assertTrue(e["path"].startswith("/v1/"), e["id"])
            self.assertTrue(e["title_ar"] and e["note_ar"], e["id"])
            json.dumps(e["payload"])  # dashboard-sendable

    def test_mithaq_example_verdicts(self):
        by_id = {e["id"]: e for e in EXAMPLE_FLOWS}
        for eid, verdict in [("mithaq-allow", "allow"),
                             ("mithaq-block", "block"),
                             ("mithaq-review", "review")]:
            r = risk_check(by_id[eid]["payload"], environ={})
            self.assertEqual(r["verdict"], verdict, eid)

    def test_tool_meta_matches_tools(self):
        self.assertEqual([m["name"] for m in TOOL_META], TOOLS)
        self.assertTrue(all(m["label_ar"] and m["example"] for m in TOOL_META))

    def test_memory_recent_counts(self):
        m = Memory()
        m.remember("ميثاق ثقة")
        m.goal("إطلاق جبّار", "نشر v4")
        self.assertEqual(m.recent(1)[0]["text"], "ميثاق ثقة")
        self.assertEqual(m.counts()["memories"], 1)
        self.assertEqual(m.counts()["goals"], 1)


class TestDashboardV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")

    def test_v4_tabs_and_controls(self):
        for marker in ["JABAR v4", 'id="brain"', 'id="providers"',
                       'id="persona"', 'data-t="mithaq"', 'data-t="examples"',
                       'data-t="swarm"', 'data-t="tools"', 'data-t="memory"',
                       'id="dealTrust"', 'id="exampleList"', "/v1/examples",
                       "persona:persona"]:
            self.assertIn(marker, self.html, marker)

    def test_no_token_material_in_dashboard(self):
        for bad in ["DATABRICKS_TOKEN", "GEMINI_API_KEY", "Bearer "]:
            self.assertNotIn(bad, self.html)


class TestGatewayV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from jabar.gateway import Handler
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}",
                                    timeout=10) as r:
            return json.loads(r.read())

    def _post(self, path, body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def test_health_brain_status_no_leak(self):
        old = {k: os.environ.get(k) for k in
               ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "JABAR_BRAIN_URL")}
        os.environ["DATABRICKS_HOST"] = "https://secret-ws.example.com"
        os.environ["DATABRICKS_TOKEN"] = FAKE
        os.environ.pop("JABAR_BRAIN_URL", None)
        try:
            h = self._get("/health")
            b = self._get("/v1/brain")
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(h["version"], "4.0")
        self.assertEqual(h["brain_status"]["active"]["name"], "databricks")
        self.assertEqual(b["active"]["label"], "Databricks AI Gateway")
        self.assertNotIn(FAKE, json.dumps(h) + json.dumps(b))
        self.assertNotIn("secret-ws", json.dumps(h) + json.dumps(b))

    def test_personas_examples_tools_endpoints(self):
        self.assertIn("libyan",
                      [p["key"] for p in self._get("/v1/personas")["list"]])
        self.assertGreaterEqual(len(self._get("/v1/examples")["examples"]), 8)
        tools = self._get("/v1/tools")
        self.assertEqual(len(tools["meta"]), len(tools["tools"]))
        mem = self._get("/v1/memory")
        self.assertIn("counts", mem)
        self.assertIn("recent", mem)

    def test_ask_accepts_persona(self):
        # No brain keys in test env expected; either way persona is stamped
        # and mode is honestly reported.
        old = os.environ.get("JABAR_POLLINATIONS")
        os.environ["JABAR_POLLINATIONS"] = "off"
        try:
            r = self._post("/v1/ask", {"prompt": "شنو هي ميثاق؟",
                                       "persona": "libyan"})
        finally:
            if old is None:
                os.environ.pop("JABAR_POLLINATIONS", None)
            else:
                os.environ["JABAR_POLLINATIONS"] = old
        self.assertEqual(r["persona"], "libyan")
        self.assertIn(r["mode"], ("live", "mock", "routed", "queued"))


if __name__ == "__main__":
    unittest.main()
