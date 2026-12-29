import json, unittest
from unittest.mock import patch
from jabar.backends import try_own_brain
class T(unittest.TestCase):
    def test_no_url_no_brain(self):
        self.assertEqual(try_own_brain("hi","chat",{}),(None,[]))
    def test_llama_server_brain(self):
        fake={"choices":[{"message":{"content":"أنا جبّار"}}]}
        with patch("jabar.backends._post_json",return_value=fake):
            out,_=try_own_brain("من أنت؟","chat",{"JABAR_BRAIN_URL":"http://127.0.0.1:8080"})
        self.assertEqual(out["mode"],"live"); self.assertIn("جبّار",out["response"])
    def test_hf_space_fallback(self):
        calls=[]
        def post(url,payload,timeout=120):
            calls.append(url)
            if "gradio_api" in url: return {"event_id":"e1"}
            raise RuntimeError("no openai")
        class R:
            def read(self): return b'data: ["\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7"]\n'
            def __enter__(self): return self
            def __exit__(self,*a): pass
        with patch("jabar.backends._post_json",side_effect=post), \
             patch("urllib.request.urlopen",return_value=R()):
            out,_=try_own_brain("سلام","chat",{"JABAR_BRAIN_URL":"https://x-jabar.hf.space"})
        self.assertEqual(out["backend"],"jabar-brain-hf")
if __name__=="__main__": unittest.main()
