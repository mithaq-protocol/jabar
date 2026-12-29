"""Approval system: external/irreversible actions need exact confirmation."""
EXTERNAL={"send_email","send_message","post","buy","book","delete","spend","deploy_mainnet","share_private"}
class Approvals:
    def __init__(self): self.pending={}; self._id=0
    def request(self, action, detail):
        if action not in EXTERNAL:
            return {"status":"allowed","action":action,"reason":"reversible/internal"}
        self._id+=1
        self.pending[self._id]={"action":action,"detail":detail,"status":"pending"}
        return {"status":"pending","id":self._id,"action":action,"detail":detail,
                "card":f"Approve {action}: {detail}?"}
    def decide(self, aid, approved):
        item=self.pending.pop(aid,None)
        if not item: return {"status":"unknown"}
        item["status"]="approved" if approved else "denied"
        return item
