"""JABAR tools: sandbox code, data+charts, documents, QR, web search, files.
All stdlib, no API key. Binary outputs returned base64 for the gateway."""
import base64, json, os, re, urllib.parse, urllib.request
from . import sandbox, office, data_tools
from .qr import qr_png

def _b64(b): return base64.b64encode(b).decode()

def run_tool(name, args):
    args = args or {}
    if name == "code":
        return sandbox.run(str(args.get("code", "")), timeout=int(args.get("timeout", 5)))
    if name == "csv_stats":
        return data_tools.csv_stats(str(args.get("csv", "")))
    if name == "chart":
        csv_text = str(args.get("csv", ""))
        cols = csv_text.splitlines()[0].split(",") if csv_text else []
        png = data_tools.chart_from_csv(csv_text,
                                        args.get("label_col") or (cols[0] if cols else None),
                                        args.get("value_col") or (cols[1] if len(cols) > 1 else None))
        return {"png_b64": _b64(png), "bytes": len(png)}
    if name == "docx":
        d = office.make_docx(str(args.get("title", "JABAR")), args.get("paragraphs", []))
        return {"docx_b64": _b64(d), "bytes": len(d), "filename": "jabar.docx"}
    if name == "xlsx":
        d = office.make_xlsx(args.get("rows", []))
        return {"xlsx_b64": _b64(d), "bytes": len(d), "filename": "jabar.xlsx"}
    if name == "pptx":
        slides = [(s.get("title", ""), s.get("bullets", [])) for s in args.get("slides", [])]
        d = office.make_pptx(str(args.get("title", "JABAR")), slides)
        return {"pptx_b64": _b64(d), "bytes": len(d), "filename": "jabar.pptx"}
    if name == "qr":
        d = qr_png(str(args.get("text", ""))[:106])
        return {"png_b64": _b64(d), "bytes": len(d)}
    if name == "web_search":
        return web_search(str(args.get("query", "")))
    if name == "file_analyze":
        return file_analyze(str(args.get("filename", "file.txt")),
                            str(args.get("content", "")))
    raise ValueError(f"unknown tool {name}")

TOOLS = ["code", "csv_stats", "chart", "docx", "xlsx", "pptx", "qr",
         "web_search", "file_analyze"]

def web_search(query, environ=None):
    """SearXNG self-hosted hook (SEARXNG_URL, no key); honest mock otherwise."""
    env = os.environ if environ is None else environ
    base = (env.get("SEARXNG_URL") or "").rstrip("/")
    if not base:
        return {"mode": "mock", "results": [],
                "note": "شغّل SearXNG محلياً وضع SEARXNG_URL — بحث ويب خاص بلا مفتاح."}
    url = base + "/search?" + urllib.parse.urlencode({"q": query, "format": "json"})
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read())
    return {"mode": "live", "results": [
        {"title": x.get("title"), "url": x.get("url"), "snippet": x.get("content")}
        for x in data.get("results", [])[:8]]}

def file_analyze(filename, content):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    out = {"filename": filename, "chars": len(content),
           "lines": content.count("\n") + 1 if content else 0,
           "words": len(content.split())}
    if ext == "csv":
        out["csv"] = data_tools.csv_stats(content)
    elif ext == "json":
        try:
            parsed = json.loads(content)
            out["json_type"] = type(parsed).__name__
            out["json_keys"] = list(parsed)[:20] if isinstance(parsed, dict) else len(parsed)
        except Exception as e:
            out["json_error"] = str(e)
    else:
        out["preview"] = content[:500]
        out["arabic_ratio"] = round(
            sum(1 for c in content if "\u0600" <= c <= "\u06FF") / max(len(content), 1), 3)
    return out


TOOL_META = [
    {"name": "code", "label_ar": "تنفيذ كود معزول", "input": "code",
     "hint_ar": "كود بايثون آمن (بلا import os)", "example": "print(sum(range(101)))"},
    {"name": "csv_stats", "label_ar": "تحليل CSV", "input": "csv",
     "hint_ar": "CSV بسطر عناوين", "example": "city,sales\nTripoli,10\nBenghazi,7\nMisrata,5"},
    {"name": "chart", "label_ar": "رسم بياني من CSV", "input": "csv",
     "hint_ar": "عمود أسماء + عمود أرقام", "example": "city,sales\nTripoli,10\nBenghazi,7\nMisrata,5"},
    {"name": "docx", "label_ar": "مستند Word", "input": "text",
     "hint_ar": "نص المستند", "example": "تقرير جبّار: ملخص تنفيذي للمشروع."},
    {"name": "xlsx", "label_ar": "جدول Excel", "input": "csv",
     "hint_ar": "صفوف CSV تتحول لجدول", "example": "city,sales\nTripoli,10\nBenghazi,7"},
    {"name": "pptx", "label_ar": "عرض PowerPoint", "input": "text",
     "hint_ar": "سطر لكل شريحة: عنوان | نقطة", "example": "جبّار | عقل واحد و118 متخصصاً\nميثاق | ثقة قبل أي صفقة"},
    {"name": "qr", "label_ar": "رمز QR", "input": "text",
     "hint_ar": "نص أو رابط (حتى 106 بايت)", "example": "https://jabar.onrender.com"},
    {"name": "web_search", "label_ar": "بحث ويب (SearXNG)", "input": "query",
     "hint_ar": "يحتاج SEARXNG_URL وإلا وضع تجريبي صريح", "example": "Mithaq trust protocol agents"},
    {"name": "file_analyze", "label_ar": "تحليل ملف نصي/CSV/JSON", "input": "text",
     "hint_ar": "الصق محتوى الملف", "example": "مرحبا بالعالم من جبّار"},
]
