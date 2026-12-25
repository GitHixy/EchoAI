"""Trains EchoAI, the model that sees danger coming in a fight, on every example and writes it for the plugins.

    "E:/Deep Dungeon Data/training/venv/Scripts/python" echo_export.py <examples.npz> <echo-ai.json>

The threshold comes from players each model wasn't trained on: the score that 1% of the seconds of fight reach.
"""
import json, sys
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
