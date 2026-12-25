"""Trains EchoAI, the model that sees danger coming in a fight, on every example and writes it for the plugins.

    "E:/Deep Dungeon Data/training/venv/Scripts/python" echo_export.py <examples.npz> <echo-ai.json>

The threshold comes from players each model wasn't trained on: the score that 1% of the seconds of fight reach. So does the table it
prints, by dungeon and role, and adds to history.jsonl next to the model. A dungeon is READY to be trusted with a decision once EchoAI
sees at least 3 dangers in 4 there, 2 warnings in 5 come true, and it's been through 100 dangers of 10 players.
"""
import datetime, json, os, sys
import numpy as np
from sklearn.model_selection import GroupKFold
from risk_model import rates, trees, with_strength

ALARMS = 0.01

d = np.load(sys.argv[1])
x, y, who = d["x"], d["y"], d["who"]
monsters = [m.split() for m in d["monsters"]]
rows = np.arange(len(y))

unseen = np.zeros(len(y))
for train, test in GroupKFold(5).split(x, y, who):
    xm = with_strength(x, y, monsters, who, train, test)
    unseen[test] = trees().fit(xm[train], y[train]).predict_proba(xm[test])[:, 1]
threshold = float(np.quantile(unseen, 1 - ALARMS))

full = with_strength(x, y, monsters, who, rows, rows[:0])
model = trees().fit(full, y)
rate, mean = rates(rows, y, monsters)
out = []
for (tree,) in model._predictors:
    # A leaf is [value]; a split [feature, threshold, left, right], left when the feature isn't above it.
    out.append([[round(float(n["value"]), 6)] if n["is_leaf"] else [int(n["feature_idx"]), float(np.float32(n["num_threshold"])), int(n["left"]), int(n["right"])]
                for n in tree.nodes])
whole = np.flatnonzero(~np.isnan(full).any(axis=1))
probe = np.random.default_rng(0).choice(whole, 20, replace=False)  # the plugin always has every reading
json.dump({"features": [*map(str, d["features"]), "worst_monster", "all_monsters"], "seconds": len(y), "threshold": round(threshold, 5), "base": float(model._baseline_prediction.ravel()[0]),
           "average": round(float(mean), 6), "usual": [round(float(v), 6) for v in np.nanmedian(full, axis=0)], "monsters": {m: round(float(r), 5) for m, r in sorted(rate.items(), key=lambda p: int(p[0]))}, "trees": out,
           "checks": [[[round(float(v), 6) for v in full[i]], round(float(p), 5)] for i, p in zip(probe, model.predict_proba(np.round(full[probe], 6))[:, 1])]},
          open(sys.argv[2], "w"), separators=(",", ":"))
print(f"{len(out)} trees, threshold {threshold:.3f}, right {y[unseen >= threshold].mean():.0%} of the alarmed seconds")

plugin, level, role = d["plugin"], d["level"], x[:, list(d["features"]).index("role")]
start = y & ~np.r_[False, y[:-1] & (d["floor"][1:] == d["floor"][:-1])]
danger, alarm, table = np.where(y, np.cumsum(start), 0), unseen >= threshold, {}
groups = {"Palace 1-100": (plugin == "autopalace") & (level <= 100), "Palace 101-200": (plugin == "autopalace") & (level > 100),
          "Orthos 1-30": (plugin == "autoorthos") & (level <= 30), "Orthos 31-100": (plugin == "autoorthos") & (level > 30),
          "Heaven 1-50": (plugin == "autoheaven") & (level <= 50), "Heaven 51-100": (plugin == "autoheaven") & (level > 50),
          "Pilgrim": plugin == "autopilgrim", **{r: role == i for i, r in enumerate(("tanks", "melee", "ranged", "casters", "healers"))}}
for name, rows_of in groups.items():
    dangers = len(np.unique(danger[rows_of & y]))
    if not dangers: continue
    seen, right, players = len(np.unique(danger[rows_of & y & alarm])) / dangers, float(y[rows_of & alarm].mean()) if (rows_of & alarm).any() else 0.0, len(np.unique(who[rows_of]))
    ready = seen >= .75 and right >= .4 and dangers >= 100 and players >= 10
    table[name] = {"players": players, "dangers": dangers, "seen": round(seen, 3), "right": round(right, 3), "ready": ready}
    print(f"{name:15} players {players:3}  dangers {dangers:5}  seen {seen:4.0%}  warnings right {right:4.0%}{'  READY' if ready else ''}")
with open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "history.jsonl"), "a") as f:
    f.write(json.dumps({"at": f"{datetime.datetime.now():%Y-%m-%d %H:%M}", "seconds": len(y), "groups": table}) + "\n")
