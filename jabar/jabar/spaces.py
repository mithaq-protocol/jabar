"""Spaces/artifacts generator: single-file HTML apps/dashboards."""
import html
def make_space(title, body_html, rtl=True):
    direction="rtl" if rtl else "ltr"; lang="ar" if rtl else "en"
    return f"""<!DOCTYPE html><html lang="{lang}" dir="{direction}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui;background:#0b1220;color:#e8eefc;margin:0;padding:20px}}
.card{{background:#141e33;border:1px solid #26365c;border-radius:16px;padding:16px;margin:12px 0}}
h1{{color:#f5c451}}a{{color:#2dd4bf}}</style></head>
<body><h1>{html.escape(title)}</h1><div class="card">{body_html}</div>
<footer>JABAR جبّار — generated space</footer></body></html>"""
