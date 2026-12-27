import os
import time
import sqlite3
from pathlib import Path
import core


class History:
    def __init__(self, path=None):
        if path is None:
            folder = Path(os.getenv("LOCALAPPDATA") or Path.home()/".local/share")/"ModelDock"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/"history.db"
        self.db = sqlite3.connect(path,timeout=1)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS samples(t INTEGER, card INTEGER, used INTEGER, total INTEGER,
                                           PRIMARY KEY(t,card));
        CREATE TABLE IF NOT EXISTS runs(t INTEGER,model TEXT,version TEXT,speed REAL,load REAL,elapsed REAL);
        """)
        self.cleaned = 0

    def add(self, cards, t):
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO samples VALUES(?,?,?,?)",
                [(t,i,total-free,total) for i,(total,free) in enumerate(cards)])
            if t-self.cleaned > 3600:
                self.db.execute("DELETE FROM samples WHERE t<?",(t-7*86400,))
                self.cleaned=t

    def stats(self, card, now, period):
        return [self.db.execute("SELECT count(*),avg(used),max(used) FROM samples WHERE card=? AND t>? AND t<=?",
                                (card,end-period,end)).fetchone() for end in (now,now-period)]

    def points(self, card, now, period):
        return list(self.db.execute("SELECT t,used,total FROM samples WHERE card=? AND t>? AND t<=? ORDER BY t",
                                    (card,now-period,now)))

    def save(self, result):
        with self.db:
            self.db.execute("INSERT INTO runs VALUES(?,?,?,?,?,?)",result)

    def runs(self, model):
        return list(self.db.execute("SELECT t,model,version,speed,load,elapsed FROM runs WHERE model=? ORDER BY rowid DESC LIMIT 100",(model,)))

    def models(self):
        return [x[0] for x in self.db.execute("SELECT DISTINCT model FROM runs ORDER BY model")]


def benchmark(model):
    core.local(model)
    version=core.api("version")["version"]
    r=core.api("generate",dict(model=model,stream=False,
        prompt="List the numbers 1 to 100 in English words, separated by commas.",
        options=dict(temperature=0,seed=42,num_predict=128)))
    if not r.get("eval_count") or not r.get("eval_duration"):
        raise ValueError("推理接口未提供有效的生成计时。")
    return (int(time.time()),model,version,r["eval_count"]*1e9/r["eval_duration"],
            r["load_duration"]/1e6,r["total_duration"]/1e9)
