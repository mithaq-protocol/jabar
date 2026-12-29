"""Long-term memory, people, goals, tracking (SQLite, stdlib)."""
import sqlite3, time
from pathlib import Path

class Memory:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, kind TEXT, text TEXT, source TEXT, ts REAL);
        CREATE TABLE IF NOT EXISTS people(name TEXT PRIMARY KEY, notes TEXT);
        CREATE TABLE IF NOT EXISTS goals(id INTEGER PRIMARY KEY, title TEXT, status TEXT DEFAULT 'active', next_action TEXT, ts REAL);
        CREATE TABLE IF NOT EXISTS tracking(id INTEGER PRIMARY KEY, title TEXT, status TEXT DEFAULT 'open', detail TEXT, ts REAL);
        """)
    def remember(self, text, kind="fact", source="user"):
        self.db.execute("INSERT INTO memories(kind,text,source,ts) VALUES(?,?,?,?)",(kind,text,source,time.time())); self.db.commit()
    def search(self, query, limit=10):
        words=[w for w in query.split() if len(w)>2] or [query]
        rows=self.db.execute("SELECT kind,text,source FROM memories ORDER BY ts DESC").fetchall()
        scored=[]
        for kind,text,source in rows:
            s=sum(1 for w in words if w.lower() in text.lower())
            if s: scored.append((s,kind,text,source))
        return [{"kind":k,"text":t,"source":s} for _,k,t,s in sorted(scored,reverse=True)[:limit]]
    def recent(self, limit=10):
        return [{"kind":k,"text":t,"source":src} for k,t,src in
                self.db.execute("SELECT kind,text,source FROM memories ORDER BY ts DESC LIMIT ?",(limit,))]
    def counts(self):
        q=lambda sql: self.db.execute(sql).fetchone()[0]
        return {"memories": q("SELECT COUNT(*) FROM memories"),
                "people": q("SELECT COUNT(*) FROM people"),
                "goals": q("SELECT COUNT(*) FROM goals WHERE status='active'"),
                "tracking": q("SELECT COUNT(*) FROM tracking WHERE status='open'")}
    def forget(self, query):
        cur=self.db.execute("DELETE FROM memories WHERE text LIKE ?",("%"+query+"%",)); self.db.commit(); return cur.rowcount
    def person(self, name, notes=None):
        if notes is not None:
            self.db.execute("INSERT OR REPLACE INTO people VALUES(?,?)",(name,notes)); self.db.commit()
        r=self.db.execute("SELECT notes FROM people WHERE name=?",(name,)).fetchone()
        return r[0] if r else None
    def goal(self, title, next_action=""):
        cur=self.db.execute("INSERT INTO goals(title,next_action,ts) VALUES(?,?,?)",(title,next_action,time.time())); self.db.commit(); return cur.lastrowid
    def goals(self):
        return [{"id":i,"title":t,"status":s,"next_action":n} for i,t,s,n in self.db.execute("SELECT id,title,status,next_action FROM goals WHERE status='active'")]
    def track(self, title, detail=""):
        cur=self.db.execute("INSERT INTO tracking(title,detail,ts) VALUES(?,?,?)",(title,detail,time.time())); self.db.commit(); return cur.lastrowid
    def close_track(self, tid):
        self.db.execute("UPDATE tracking SET status='closed' WHERE id=?",(tid,)); self.db.commit()
    def open_tracking(self):
        return [{"id":i,"title":t,"detail":d} for i,t,d in self.db.execute("SELECT id,title,detail FROM tracking WHERE status='open'")]
