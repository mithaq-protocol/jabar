"""JABAR own brain — Qwen3-4B on HF ZeroGPU, no API key."""
import os, spaces, torch, gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("JABAR_MODEL", "Qwen/Qwen3-4B")
SYSTEM = ("أنت جبّار JABAR، ذكاء محمد نبيل الخاص. عقل واحد و118 متخصصاً. "
          "أجب بالعربية أولاً وبلهجة المستخدم، بصدق ووضوح وفائدة عملية. "
          "لا تدّعِ قدرات لا تملكها. /no_think")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)

@spaces.GPU(duration=60)
def chat(message, history):
    msgs = [{"role": "system", "content": SYSTEM}]
    for u, a in (history or [])[-6:]:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": message})
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok([text], return_tensors="pt").to("cuda")
    model.to("cuda")
    out = model.generate(**ids, max_new_tokens=512, temperature=0.7,
                         top_p=0.9, do_sample=True, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

demo = gr.ChatInterface(chat, title="جبّار JABAR — عقلي الخاص",
    description="Qwen3-4B مفتوح المصدر على ZeroGPU. بلا مفتاح API.",
    examples=["من أنت؟", "اكتب كود بايثون", "اشرح الذكاء الاصطناعي ببساطة"])
if __name__ == "__main__":
    demo.launch()
