import sys, json, sqlite3, collections
A = sys.argv[1]; c = sqlite3.connect(f"file:{A}/db.sqlite?mode=ro", uri=True)
def iqm(x):
    x = sorted(x); k = len(x) // 4; y = x[k:len(x) - k]; return sum(y) / len(y)
for g in ("maze_narrow", "pendulum_dense"):
    top = c.execute('select arm, iqm_k from res_leaderboard_r2 where "group"=? and method not in (\'uniform\',\'point\') order by rank limit 1', (g,)).fetchone()
    live = {a for (a,) in c.execute('select arm from res_leaderboard_r2 where "group"=?', (g,))}
    d = collections.defaultdict(list)
    for lab, auc, m in c.execute("select arm_label, auc, method from runs where kind='sweep' and status='ok' and round=2 and task=? and task_kw='{}'", (g,)): d[lab].append(auc)
    five = sorted(((iqm(v), a) for a, v in d.items() if len(v) == 5 and a in live), reverse=True)
    five_nc = [x for x in five if "/uniform" not in x[1] and "/point" not in x[1]]
    print(g, "#1:", top, "own seeds", [round(x, 3) for x in d[top[0]]], "IQM", round(iqm(d[top[0]]), 3), "| rank among live 5-seed arms:", [i + 1 for i, (v, a) in enumerate(five) if a == top[0]], "of", len(five), "| best:", five[0])
