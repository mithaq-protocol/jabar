"""Proactive scheduler: crons, watchers, briefings (in-process core)."""
import time

class Scheduler:
    def __init__(self):
        self.jobs=[]  # {id,title,interval_s,next_run,scope,approved}
    def add(self, title, interval_s, scope, approved=True):
        if not approved:
            raise PermissionError("scheduling needs user approval of exact scope")
        job={"id":len(self.jobs)+1,"title":title,"interval_s":interval_s,
             "next_run":time.time()+interval_s,"scope":scope}
        self.jobs.append(job); return job
    def due(self, now=None):
        now=now or time.time()
        out=[j for j in self.jobs if j["next_run"]<=now]
        for j in out: j["next_run"]=now+j["interval_s"]
        return out
    def briefing(self, memory, tracking):
        goals=memory.goals(); open_items=memory.open_tracking()
        lines=["صباح الخير 🌅"]
        if goals: lines.append("أهداف نشطة: "+", ".join(g["title"] for g in goals))
        if open_items: lines.append("متابعات مفتوحة: "+", ".join(t["title"] for t in open_items))
        if not goals and not open_items: lines.append("لا جديد يستحق الإزعاج اليوم.")
        return "\n".join(lines)
