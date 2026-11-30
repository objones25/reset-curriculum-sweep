import json, sqlite3, collections, math
A = "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2"
def conn():
    c = sqlite3.connect(f"file:{A}/db.sqlite?mode=ro", uri=True); c.row_factory = sqlite3.Row; return c
def results():
    return [json.loads(l) for l in open(f"{A}/state/results.jsonl") if l.strip()]
def sched(): return json.load(open(f"{A}/state/scheduler.json"))
def report(): return json.load(open(f"{A}/state/report.json"))
def kwd(rows):
    return {k: (kwd(v) if isinstance(v, list) else v) for k, v in rows}
def armkey(a):
    """order-free arm key from scheduler arm json"""
    return json.dumps([a["task"], kwd(a["task_kw"]), a["method"], kwd(a["method_kw"]), a["score"], kwd(a["score_kw"])], sort_keys=True)
