"""Mithaq trust integration: risk-check before any agent deal.

Local evidence-bound rules (same hard blocks as Mithaq Verify) run with no
key; if MITHAQ_VERIFY_URL + MITHAQ_API_KEY are set, the live Mithaq Verify
API is consulted and its verdict wins.
"""
import json, os, urllib.request

def risk_check(deal, environ=None):
    """deal: {amount, mandate_cap, category, allowed_categories, counterparty,
    self_deal, trust_score, trust_floor, mandate_expired}"""
    env = os.environ if environ is None else environ
    url = (env.get("MITHAQ_VERIFY_URL") or "").rstrip("/")
    if url:
        try:
            req = urllib.request.Request(
                url + "/v1/risk-check", data=json.dumps(deal).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + env.get("MITHAQ_API_KEY", "")},
                method="POST")
            with urllib.request.urlopen(req, timeout=15) as r:
                out = json.loads(r.read()); out["source"] = "mithaq-verify-live"
                return out
        except Exception as e:
            pass  # fall through to local rules, noted below
    reasons, score = [], 0
    amount = float(deal.get("amount") or 0)
    cap = deal.get("mandate_cap")
    if cap is not None and amount > float(cap):
        reasons.append("تجاوز سقف التفويض"); score += 60
    if deal.get("mandate_expired"):
        reasons.append("التفويض منتهٍ"); score += 60
    allowed = deal.get("allowed_categories")
    if allowed and deal.get("category") not in allowed:
        reasons.append("فئة غير مسموحة في التفويض"); score += 50
    if deal.get("self_deal"):
        reasons.append("تعامل مع النفس ممنوع"); score += 80
    ts, floor = deal.get("trust_score"), deal.get("trust_floor")
    if ts is None:
        reasons.append("لا دليل ثقة للطرف المقابل (Trust Score = null)"); score += 35
    elif floor is not None and float(ts) < float(floor):
        reasons.append("درجة الثقة تحت الحد الأدنى"); score += 50
    if amount >= 1000:
        reasons.append("مبلغ كبير يستحق مراجعة"); score += 15
    verdict = "block" if score >= 50 else ("review" if score >= 25 else "allow")
    return {"verdict": verdict, "risk_score": min(score, 100), "reasons": reasons,
            "source": "mithaq-local-rules",
            "note": "قواعد ميثاق المحلية؛ وصّل MITHAQ_VERIFY_URL للفحص الحي الكامل."}
