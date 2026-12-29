"""Connector framework: discover, verify status, least privilege."""
CONNECTORS={
 "gmail":{"doc":"OAuth Gmail API, read/search/draft/send with approval","scopes":["gmail.readonly","gmail.send"]},
 "google_calendar":{"doc":"Calendar free/busy + events","scopes":["calendar"]},
 "google_drive":{"doc":"Drive files search/download/share","scopes":["drive"]},
 "telegram":{"doc":"Bot API groups/channels/Stars","scopes":["bot"]},
 "github":{"doc":"Repos/issues/PRs via token in vault","scopes":["repo"]},
 "stripe":{"doc":"Billing after company formation","scopes":["billing"]},
 "device":{"doc":"Paired phone contacts/calendar/notifications, user-approved","scopes":["device"]},
 "mithaq":{"doc":"Mithaq Verify risk-check + escrow","scopes":["risk-check"]},
}
def discover(name=None):
    return CONNECTORS.get(name) if name else CONNECTORS
def status(name, configured_env):
    import os
    return {"connector":name,"connected":bool(os.environ.get(configured_env)),
            "note":"never invent connect flow; use provider OAuth/vault"}
