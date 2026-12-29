# JABAR Architecture — كيف دُمج الثلاثون في واحد

## الحقيقة أولاً
لا يمكن دمج أوزان 30 نموذجاً مختلفاً في شبكة عصبية واحدة؛ الأوزان غير متوافقة الأبعاد والمعنى، والناتج سيكون ضجيجاً. الدمج الصحيح الذي تستخدمه كل الشركات الكبرى هو **عقل منظّم واحد يوجّه كل مهمة للمتخصص الأقوى**، بواجهة واحدة وذاكرة واحدة وهوية واحدة. هذا هو جبّار. أما امتلاك نموذج واحد خاص بنا فهو JABAR-1 في خارطة الطريق (تقطير وتدريب)، لا خلط أوزان.

## الطبقات
```
المستخدم (تيليجرام / ويب / API)
        │
  JABAR Gateway  ── تصنيف مهمة عربي/إنجليزي، اختيار نموذج، فحص صحة، بدائل
        │
 ┌──────┼──────────┬──────────┬──────────┬──────────┐
محادثة   كود/وكلاء    صوت        صور       مستندات
Qwen3    OpenCode     Whisper    ComfyUI    RAGFlow
Jais3    OpenHands    Piper      FLUX       BGE-M3
DeepSeek CrewAI       Kokoro     Diffusers  Qdrant/Chroma
        │
  التقديم: Ollama / llama.cpp / vLLM / SGLang / LocalAI
  الواجهة: Open WebUI + لوحة جبّار + تيليجرام (SuperAI)
```

## المكونات الثلاثون ودور كل واحد
السجل الكامل برمجياً في `registry.json` مع الرخصة وعلامة تحذير للرخص المشروطة
(Llama وGemma وFLUX-dev وOpen WebUI) والنسخ المفتوحة فعلاً (MIT/Apache).
البوابة تقرأ السجل، فإضافة متخصص جديد = سطر في السجل لا إعادة كتابة.

## التوجيه
- عربي عام → Jais 3، عام/كود → Qwen3، استدلال → DeepSeek، هاتف → Gemma، سرعة → Mistral.
- كود → OpenCode/OpenHands/Aider/Cline، فرق وكلاء → LangGraph/CrewAI.
- صوت داخل → whisper.cpp، صوت خارج عربي → Piper Kareem.
- صور → ComfyUI + FLUX.1 schnell (Apache؛ نسخة dev غير تجارية فلا نستخدمها تجارياً).
- مستندات → RAGFlow + BGE-M3 + Qdrant.
- إن لم يعمل أي خلفي، ترجع البوابة وضع `mock` صريحاً مع أمر التشغيل، لا إجابة مزيفة.

## النشر
- نواة: خادم 8GB RAM + Ollama + Qwen3.
- كامل: Docker Compose بملفات تعريف voice/image/rag/full، GPU للصور والنماذج الكبيرة.
- هاتف: llama.cpp + Gemma/Qwen صغير + whisper.cpp.
