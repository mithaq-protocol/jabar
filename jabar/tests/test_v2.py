import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jabar.registry import load_registry, get
from jabar.router import classify, route
from jabar import prompts, connectors, spaces, sandbox, browser_hook
from jabar.memory import Memory
from jabar.scheduler import Scheduler
from jabar.approvals import Approvals

class TestRegistryV2(unittest.TestCase):
    def setUp(self): self.reg=load_registry()
    def test_expanded(self): self.assertGreaterEqual(len(self.reg["components"]),110)
    def test_no_api_key(self):
        for c in self.reg["components"]: self.assertFalse(c.get("api_key_required",False))
    def test_license_honesty(self):
        self.assertEqual(get(self.reg,"codestral")["license_flag"],"conditional")
        self.assertEqual(get(self.reg,"yolo")["license_flag"],"copyleft")
        self.assertEqual(get(self.reg,"wan")["license_flag"],"open")
        self.assertEqual(get(self.reg,"qwen25-coder")["license_flag"],"open")
    def test_new_categories(self):
        cats={c["category"] for c in self.reg["components"]}
        for need in ("video-gen","vision","ocr","browser","memory","training","audio-gen"):
            self.assertIn(need,cats)

class TestPrompts(unittest.TestCase):
    def test_master_bilingual(self):
        self.assertIn("JABAR",prompts.master("en")); self.assertIn("جبّار",prompts.master("ar"))
    def test_actions(self):
        self.assertGreaterEqual(len(prompts.registry()["actions"]),18)
        self.assertIn("approval",prompts.action("browser").lower())
    def test_compose(self):
        out=prompts.compose("ar",["code","safety"],"ذاكرة: محمد من ليبيا")
        self.assertIn("جبّار",out); self.assertIn("محمد",out)

class TestParity(unittest.TestCase):
    def test_memory_people_goals(self):
        m=Memory(); m.remember("محمد يبني ميثاق من ليبيا"); m.person("Mohf","founder")
        self.assertTrue(m.search("ميثاق")); self.assertEqual(m.person("Mohf"),"founder")
        m.goal("إطلاق جبّار","سيرفر"); self.assertEqual(len(m.goals()),1)
        self.assertEqual(m.forget("ميثاق"),1)
    def test_scheduler_approval(self):
        s=Scheduler()
        with self.assertRaises(PermissionError): s.add("x",60,"scope",approved=False)
        s.add("brief",60,"morning",approved=True); self.assertIn("صباح",s.briefing(Memory(),None))
    def test_approvals(self):
        a=Approvals(); self.assertEqual(a.request("read","x")["status"],"allowed")
        r=a.request("buy","100$"); self.assertEqual(r["status"],"pending")
        self.assertEqual(a.decide(r["id"],True)["status"],"approved")
    def test_sandbox(self):
        self.assertEqual(sandbox.run("print(2+3)")["stdout"].strip(),"5")
        with self.assertRaises(PermissionError): sandbox.run("import os")
    def test_spaces_browser_connectors(self):
        self.assertIn("جبّار",spaces.make_space("لوحة","<p>مرحبا</p>"))
        self.assertIn("playwright",browser_hook.job("https://example.com",["open"])["engine"])
        self.assertIn("gmail",connectors.discover())
    def test_new_routes(self):
        self.assertEqual(classify("اصنع فيديو مدينة"),"video")
        self.assertEqual(route("احجز رحلة")["capability"],"browser")
        self.assertEqual(route("استخرج النص من الصورة")["capability"],"ocr")
if __name__=="__main__": unittest.main()
