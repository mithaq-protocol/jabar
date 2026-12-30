import base64, json, os, threading, unittest, urllib.request
from http.server import ThreadingHTTPServer
from jabar.registry import load_registry
from jabar.swarm import run_swarm, ROLES
from jabar.tools import run_tool, TOOLS, file_analyze, web_search
from jabar.mithaq_trust import risk_check
from jabar.voice import voice_status, transcribe, speak
from jabar.personas import PERSONAS, persona_prompt
from jabar.semantic import SemanticIndex
from jabar.quality import score_answer

class TestSwarm(unittest.TestCase):
    def test_five_roles_scored(self):
        r = run_swarm(load_registry(), "ابنِ تطبيق مهام",
                      environ={"JABAR_POLLINATIONS": "off"})
        self.assertEqual([s["role"] for s in r["steps"]],
                         [x[0] for x in ROLES])
        self.assertTrue(all(0 <= s["quality"] <= 1 for s in r["steps"]))
        self.assertIn(r["mode"], ("live", "mock"))
        self.assertTrue(r["final"])

class TestTools(unittest.TestCase):
    def test_code_sandbox(self):
        self.assertEqual(run_tool("code", {"code": "print(sum(range(101)))"})["stdout"].strip(), "5050")
        with self.assertRaises(Exception):
            run_tool("code", {"code": "import os"})
    def test_csv_and_chart(self):
        csv = "city,sales\nTripoli,10\nBenghazi,7"
        self.assertEqual(run_tool("csv_stats", {"csv": csv})["rows"], 2)
        png = base64.b64decode(run_tool("chart", {"csv": csv})["png_b64"])
        self.assertTrue(png.startswith(b"\x89PNG"))
    def test_documents(self):
        for name, args in [("docx", {"title": "T", "paragraphs": ["مرحبا"]}),
                           ("xlsx", {"rows": [["a", 1]]}),
                           ("pptx", {"title": "T", "slides": [{"title": "S", "bullets": ["x"]}]})]:
            out = run_tool(name, args)
            data = base64.b64decode(out[name + "_b64"])
            self.assertTrue(data.startswith(b"PK"), name)
    def test_qr(self):
        png = base64.b64decode(run_tool("qr", {"text": "https://jabar.onrender.com"})["png_b64"])
        self.assertTrue(png.startswith(b"\x89PNG"))
    def test_file_analyze(self):
        self.assertEqual(file_analyze("a.csv", "x,y\n1,2")["csv"]["rows"], 1)
        self.assertIn("arabic_ratio", file_analyze("a.txt", "مرحبا بالعالم"))
    def test_web_search_honest_mock(self):
        self.assertEqual(web_search("test", environ={})["mode"], "mock")
    def test_tools_list(self):
        self.assertEqual(len(TOOLS), 9)

class TestTrust(unittest.TestCase):
    def test_blocks_over_cap(self):
        r = risk_check({"amount": 500, "mandate_cap": 100}, environ={})
        self.assertEqual(r["verdict"], "block")
    def test_blocks_self_deal(self):
        self.assertEqual(risk_check({"amount": 1, "self_deal": True},
                                     environ={})["verdict"], "block")
    def test_unknown_counterparty_reviews(self):
        r = risk_check({"amount": 10, "mandate_cap": 100}, environ={})
        self.assertEqual(r["verdict"], "review")  # no trust evidence
    def test_allows_clean(self):
        r = risk_check({"amount": 10, "mandate_cap": 100, "trust_score": 90,
                        "trust_floor": 50}, environ={})
        self.assertEqual(r["verdict"], "allow")

class TestVoicePersonasMemory(unittest.TestCase):
    def test_voice_status_honest(self):
        s = voice_status(environ={})
        self.assertIn("whisper", s["stt"]["engine"])
        self.assertEqual(transcribe(b"x", environ={})["mode"], "mock")
        self.assertEqual(speak("مرحبا", environ={})["mode"], "mock")
    def test_personas(self):
        self.assertIn("libyan", PERSONAS)
        self.assertIn("ليبية", persona_prompt("libyan"))
    def test_semantic_arabic(self):
        ix = SemanticIndex()
        ix.add("m", "ميثاق بروتوكول ثقة للوكلاء")
        ix.add("f", "وصفة كسكسي ليبي")
        self.assertEqual(ix.search("ثقة الوكلاء", k=1)[0]["doc_id"], "m")
    def test_quality(self):
        self.assertGreater(score_answer("عاصمة ليبيا؟",
                           "عاصمة ليبيا هي طرابلس، أكبر مدنها.")["overall"], 0)

class TestGatewayV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from jabar.gateway import Handler
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
    def _post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}",
                                    timeout=10) as r:
            return json.loads(r.read())
    def test_health_version(self):
        self.assertEqual(self._get("/health")["version"], "4.0")
    def test_swarm_endpoint(self):
        # deterministic, no live free-brain call in tests
        old = os.environ.get("JABAR_POLLINATIONS")
        os.environ["JABAR_POLLINATIONS"] = "off"
        try:
            r = self._post("/v1/swarm", {"prompt": "خطة تسويق"})
        finally:
            if old is None:
                os.environ.pop("JABAR_POLLINATIONS", None)
            else:
                os.environ["JABAR_POLLINATIONS"] = old
        self.assertEqual(len(r["steps"]), 5)
    def test_tool_endpoint(self):
        r = self._post("/v1/tools/code", {"code": "print(6*7)"})
        self.assertEqual(r["stdout"].strip(), "42")
    def test_memory_roundtrip(self):
        self._post("/v1/memory/remember", {"prompt": "محمد يبني ميثاق وجبّار"})
        r = self._post("/v1/memory/search", {"prompt": "ميثاق"})
        self.assertTrue(r["semantic"])
    def test_mithaq_endpoint(self):
        r = self._post("/v1/mithaq/risk-check",
                       {"amount": 999, "mandate_cap": 10})
        self.assertEqual(r["verdict"], "block")
    def test_briefing_and_personas(self):
        self.assertIn("briefing", self._get("/v1/briefing"))
        self.assertIn("libyan", self._get("/v1/personas")["personas"])

if __name__ == "__main__":
    unittest.main()
