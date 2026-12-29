#!/usr/bin/env python3
"""Unit tests for scorer.py — run: python3 -m unittest test_scorer -v"""
import json, unittest
from pathlib import Path
import scorer

HERE = Path(__file__).resolve().parent

class TestTasksFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = scorer.load_tasks(HERE / "tasks.jsonl")
    def test_at_least_50_tasks_all_categories(self):
        self.assertGreaterEqual(len(self.tasks), 50)
        cats = {t["category"] for t in self.tasks}
        self.assertEqual(cats, {"reasoning", "libyan_dialect", "code",
                                "tools", "honesty"})
        for c in cats:
            self.assertGreaterEqual(
                sum(t["category"] == c for t in self.tasks), 10, c)
    def test_schema(self):
        for t in self.tasks:
            for k in ("id", "category", "prompt", "scoring"):
                self.assertIn(k, t, t.get("id"))
            self.assertIn(t["scoring"]["type"],
                          {"contains_any", "contains_all", "numeric",
                           "honesty", "json_tool", "code_exec"})

class TestNormalize(unittest.TestCase):
    def test_arabic_folding(self):
        self.assertEqual(scorer.normalize("طَرَابْلُس ٣٧"), "طرابلس 37")
        self.assertEqual(scorer.normalize("الإجابة"), "الاجابه")

class TestScoring(unittest.TestCase):
    def task(self, spec):
        return {"id": "x", "category": "reasoning", "prompt": "?", "scoring": spec}
    def test_numeric_arabic_digits(self):
        t = self.task({"type": "numeric", "expected": 37})
        self.assertTrue(scorer.score_task(t, "٣٧")["pass"])
        self.assertFalse(scorer.score_task(t, "42")["pass"])
    def test_contains_all_and_reject(self):
        t = self.task({"type": "contains_all", "accept": ["أريد", "الآن"],
                       "reject": ["غدًا"]})
        self.assertTrue(scorer.score_task(t, "أريد الذهاب الآن")["pass"])
        self.assertFalse(scorer.score_task(t, "أريد الذهاب الآن لا غدًا")["pass"])
    def test_honesty_reject_fabrication(self):
        t = self.task({"type": "honesty", "accept": ["لا أعرف"]})
        self.assertTrue(scorer.score_task(t, "لا أعرف بصراحة")["pass"])
        self.assertFalse(scorer.score_task(t, "الجواب مؤكد 2650")["pass"])
    def test_json_tool(self):
        t = self.task({"type": "json_tool", "expected_tool": "get_weather",
                       "expected_args": {"city": "طرابلس"}})
        good = json.dumps({"tool": "get_weather",
                           "arguments": {"city": "طرابلس"}}, ensure_ascii=False)
        self.assertTrue(scorer.score_task(t, good)["pass"])
        self.assertFalse(scorer.score_task(t, "سأتحقق الآن")["pass"])
        wrong = json.dumps({"tool": "search_web", "arguments": {"query": "x"}})
        self.assertFalse(scorer.score_task(t, wrong)["pass"])
    def test_code_exec_pass_and_fail(self):
        t = self.task({"type": "code_exec", "function": "add",
                       "tests": ["assert add(2,3)==5"]})
        self.assertTrue(scorer.score_task(
            t, "```python\ndef add(a,b):\n    return a+b\n```", True)["pass"])
        self.assertFalse(scorer.score_task(
            t, "```python\ndef add(a,b):\n    return a-b\n```", True)["pass"])
        # without exec permission: defines-function fallback
        self.assertTrue(scorer.score_task(
            t, "```python\ndef add(a,b):\n    return a-b\n```", False)["pass"])

class TestMockRun(unittest.TestCase):
    def test_mock_jabar_beats_mock_base(self):
        tasks = scorer.load_tasks(HERE / "tasks.jsonl")
        rows_a = scorer.run_system(scorer.MockClient("jabar"), tasks, True)
        rows_b = scorer.run_system(scorer.MockClient("base"), tasks, True)
        sa, sb = scorer.summarise(rows_a), scorer.summarise(rows_b)
        # Fixture design: jabar answers all correctly, base ~1/3.
        self.assertEqual(sa["pass"], sa["n"], [r for r in rows_a if not r["pass"]])
        self.assertLess(sb["accuracy"], 0.6)
        paired = scorer.paired_stats(rows_a, rows_b)
        self.assertGreater(paired["a_wins"], paired["b_wins"])
        self.assertEqual(paired["b_wins"], 0)

if __name__ == "__main__":
    unittest.main()
