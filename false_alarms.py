"""What the wrong warnings are, and what a threshold of its own does for each dungeon. python false_alarms.py <examples.npz>"""
import sys
import numpy as np
import shared
from sklearn.model_selection import GroupKFold
from risk_model import trees, with_strength

d = np.load(sys.argv[1]); x, y, who, floor, plugin, level = (d[k] for k in ("x", "y", "who", "floor", "plugin", "level"))
monsters, p = shared.lists_of(d, "monsters"), np.zeros(len(y))
for train, test in GroupKFold(5).split(x, y, who):
    xm = with_strength(x, y, monsters, who, train, test)
    p[test] = trees().fit(xm[train], y[train]).predict_proba(xm[test])[:, 1]
np.save(sys.argv[1] + ".unseen.npy", p)
hp, n = x[:, 0], len(y)
new = np.r_[True, floor[1:] != floor[:-1]]
run = np.cumsum(new)
low = hp.copy(); later = np.zeros(n, bool)
for k in range(1, 31):
    same = np.zeros(n, bool); same[:-k] = run[k:] == run[:-k]
    if k <= 10: low[:-k] = np.where(same[:-k], np.minimum(low[:-k], hp[k:]), low[:-k])
    else: later[:-k] |= same[:-k] & y[k:]
alarm = p >= np.quantile(p, .99); wrong = alarm & ~y
print(f"wrong {wrong.sum()} of {alarm.sum()}; HP then {np.median(hp[wrong]):.0%}")
print("danger 10-40 s later", f"{later[wrong].mean():.0%}", " (any second:", f"{later[~y].mean():.1%})")
for a, b in ((.3, .4), (.4, .5), (.5, .6), (.6, 1.1)): print(f"lowest in the next 10 s {a:.0%}-{b:.0%}: {((low[wrong] >= a) & (low[wrong] < b)).mean():.0%}")
drop = hp - low
print("lost 15%+ of HP after the warning", f"{(drop[wrong] >= .15).mean():.0%}")
ev = y & ~np.r_[False, y[:-1] & (run[1:] == run[:-1])]; danger = np.where(y, np.cumsum(ev), 0)
G = {"Palace 1-100": (plugin == "autopalace") & (level <= 100), "Palace 101-200": (plugin == "autopalace") & (level > 100), "Orthos 1-30": (plugin == "autoorthos") & (level <= 30),
     "Orthos 31-100": (plugin == "autoorthos") & (level > 30), "Heaven 1-50": (plugin == "autoheaven") & (level <= 50), "Heaven 51-100": (plugin == "autoheaven") & (level > 50), "Pilgrim": plugin == "autopilgrim"}
rng = np.random.default_rng(0)
for g, m in G.items():
    total, line = len(np.unique(danger[m & y])), []
    for want in (.9, .75, .6, .5):
        ts = np.quantile(p[m], 1 - np.geomspace(.2, .0003, 120))
        best = next((t for t in ts[::-1] if len(np.unique(danger[m & y & (p >= t)])) / total >= want), None)
        line.append(f"{want:.0%}: " + ("-" if best is None else f"right {y[m & (p >= best)].mean():.0%} (HP<40% {(low[m & (p >= best)] < .4).mean():.0%})"))
    # The threshold chosen on half of the players, judged on the other half.
    people, held = np.unique(who[m]), []
    for _ in range(20):
        half = np.isin(who, rng.choice(people, len(people) // 2, replace=False)); a, b = m & half, m & ~half
        ta, tb = len(np.unique(danger[a & y])), len(np.unique(danger[b & y]))
        if ta < 20 or tb < 20: continue
        t = next((t for t in np.quantile(p[a], 1 - np.geomspace(.2, .0003, 120))[::-1] if len(np.unique(danger[a & y & (p >= t)])) / ta >= .78), None)
        if t is not None: held.append((len(np.unique(danger[b & y & (p >= t)])) / tb, y[b & (p >= t)].mean()))
    h = np.array(held)
    print(f"{g:15} {total:4} | " + " | ".join(line) + (f" || other half: seen {h[:, 0].mean():.0%}, right {h[:, 1].mean():.0%} ({np.mean((h[:, 0] >= .75) & (h[:, 1] >= .4)):.0%} pass)" if len(h) else ""))
