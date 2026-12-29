"""Browser automation hook (Playwright/browser-use, local model).
Live browsing runs on the operator server with the user's approved
sessions in a secure vault. Confirm before purchase/booking/submit.
This module only builds validated job specs; execution needs Playwright
installed on the server (pip install playwright && playwright install)."""
def job(url, actions, confirm_before=("buy","book","submit","send")):
    if not url.startswith(("https://","http://")):
        raise ValueError("url must be http(s), copied verbatim from source")
    return {"url":url,"actions":actions,"confirm_before":list(confirm_before),
            "engine":"playwright+browser-use (local model, no API key)",
            "credentials":"secure vault only, never chat"}
