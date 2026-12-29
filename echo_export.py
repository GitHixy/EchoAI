"""Trains EchoAI, the model that sees danger coming in a fight, on every example and writes it for the plugins.

    "E:/Deep Dungeon Data/training/venv/Scripts/python" echo_export.py <examples.npz> <echo-ai.json>

The threshold comes from players each model wasn't trained on: the score that 1% of the seconds of fight reach. So does the table it
prints, by dungeon and role, and adds to history.jsonl next to the model. Each dungeon has a threshold of its own,
chosen on half of its players and judged on the others: one for all warns too much where danger is common and too little where it's rare.

A training is good for a dungeon when 4 dangers in 5 are seen, 3 in 5 of them 3 seconds ahead, 3 warnings in 5 come true, and there were 100
dangers of 10 players. It's READY after 3 good ones in a row: a warning will spend potions and defensives.
"""
import datetime, json, os, sys
import numpy as np
import shared
from sklearn.model_selection import GroupKFold
from risk_model import rates, trees, with_strength

ALARMS = 0.01
SEEN = 0.85  # dangers a dungeon's own threshold must see

d = np.load(sys.argv[1])
x, y, who = d["x"], d["y"], d["who"]
monsters, lowest = shared.lists_of(d, "monsters"), x[:, 0] - d["lost"]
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
danger, table = np.where(y, np.cumsum(start), 0), {}
groups = {"Palace 1-100": (plugin == "autopalace") & (level <= 100), "Palace 101-200": (plugin == "autopalace") & (level > 100),
          "Orthos 1-30": (plugin == "autoorthos") & (level <= 30), "Orthos 31-100": (plugin == "autoorthos") & (level > 30),
          "Heaven 1-50": (plugin == "autoheaven") & (level <= 50), "Heaven 51-100": (plugin == "autoheaven") & (level > 50),
          "Pilgrim": plugin == "autopilgrim", **{r: role == i for i, r in enumerate(("tanks", "melee", "ranged", "casters", "healers"))}}
last = np.zeros(danger.max() + 1, int)
last[danger] = np.arange(len(y))


def judged(rows_of, limit):
    """(dangers, share seen, share seen 3 seconds ahead, share of the alarmed seconds that were right, share where HP went under 40%)"""
    alarmed = rows_of & (unseen >= limit)
    dangers, hits = len(np.unique(danger[rows_of & y])), np.flatnonzero(alarmed & y)
    met, first = np.unique(danger[hits], return_index=True)
    return dangers, len(met) / max(dangers, 1), (last[met] - hits[first] >= 2).sum() / max(dangers, 1), *((float(y[alarmed].mean()), float((lowest[alarmed] < .4).mean())) if alarmed.any() else (0.0, 0.0))


def limit_for(rows_of):
    """The highest threshold that still sees SEEN of the dangers; None when that takes a warning more than a second in five."""
    hits = np.flatnonzero(rows_of & y)
    if not len(hits): return None
    order = hits[np.argsort(unseen[hits])]
    best = np.sort(list(dict(zip(danger[order].tolist(), unseen[order].tolist())).values()))[::-1]  # each danger's highest score
    limit = float(best[int(np.ceil(SEEN * len(best))) - 1])
    return limit if (unseen[rows_of] >= limit).mean() <= .2 else None


past = os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "history.jsonl")
before = [json.loads(line)["groups"] for line in open(past)] if os.path.exists(past) else []
half = np.random.default_rng(0)
for name, rows_of in groups.items():
    dangers = judged(rows_of, 2)[0]
    if not dangers: continue
    players, limit, tries = np.unique(who[rows_of]), limit_for(rows_of), []
    for _ in range(10 if limit else 0):
        some = np.isin(who, half.choice(players, len(players) // 2, replace=False))
        if (at := limit_for(rows_of & some)) is not None and judged(rows_of & ~some, at)[0]: tries.append(judged(rows_of & ~some, at)[1:])
    seen, ahead, right, near = np.mean(tries, axis=0) if tries else (0.0,) * 4
    good = bool(seen >= .8 and ahead >= .6 and right >= .6 and dangers >= 100 and len(players) >= 10)
    ready = good and len(before) >= 2 and all(t.get(name, {}).get("good") for t in before[-2:])
    table[name] = {"players": len(players), "dangers": dangers, "threshold": limit and round(limit, 4), "seen": round(float(seen), 3), "ahead": round(float(ahead), 3), "right": round(float(right), 3), "under_40": round(float(near), 3), "good": good, "ready": ready}
    print(f"{name:15} players {len(players):3}  dangers {dangers:5}  " + (f"threshold {limit:.3f}  seen {seen:4.0%}  3s ahead {ahead:4.0%}  warnings right {right:4.0%}  HP under 40% {near:4.0%}{'  READY' if ready else '  good' if good else ''}" if tries
          else f"sees under {SEEN:.0%} of them, whatever the threshold"))
with open(past, "a") as f:
    f.write(json.dumps({"at": f"{datetime.datetime.now():%Y-%m-%d %H:%M}", "seconds": len(y), "groups": table}) + "\n")
