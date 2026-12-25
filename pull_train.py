"""Can a model tell, as a fight begins, that it will go badly (HP under 30%, or a death)? And would pulling less have helped?

    "E:/Deep Dungeon Data/training/venv/Scripts/python" pull_train.py <pulls.npz>

Every score comes from players the model wasn't trained on.
"""
import sys
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from risk_model import trees, with_strength

d = np.load(sys.argv[1])
x, who, names = d["x"], d["who"], list(d["features"])
monsters = [m.split() for m in d["monsters"]]
y = d["low"] < 0.3
col = {n: i for i, n in enumerate(names)}
PULLED = col["pulled"]
# What the rules decide a pull on today: HP, how deep, which dungeon, which role, how many.
RULES = [col[n] for n in ("hp", "pulled", "floor", "plugin", "role")]
kinds = {"floor, HP, role, size": lambda xs: xs[:, RULES], "and the rest of our state": lambda xs: xs[:, :len(names)], "and which monsters": lambda xs: xs}
score = {k: np.zeros(len(y)) for k in kinds}
alone = np.zeros(len(y))  # the last model's risk had the pull been of one, its monsters the average of those pulled

for train, test in GroupKFold(5).split(x, y, who):
    full = with_strength(x, y, monsters, who, train, test)
    for k, take in kinds.items():
        model = trees().fit(take(full)[train], y[train])
        score[k][test] = model.predict_proba(take(full)[test])[:, 1]
    one = full[test].copy()
    one[:, -1] /= np.maximum(one[:, PULLED], 1)
    one[:, PULLED] = 1
    alone[test] = model.predict_proba(one)[:, 1]

plugin, tank = x[:, col["plugin"]], x[:, col["role"]] == 0
groups = {"all": np.ones(len(y), bool), "Palace": plugin == 0, "Palace 101+": (plugin == 0) & (x[:, col["floor"]] > 100), "Orthos": plugin == 1,
          "Heaven": plugin == 2, "tanks": tank, "others": ~tank}
print(f"{len(y)} fights, {y.sum()} gone badly, {len(np.unique(who))} installations")
print(f"\n{'':14}{'bad':>5}" + "".join(f"{k:>28}" for k in kinds) + "    (AUC, and share of the bad ones among the 10% scored worst)")
for g, m in groups.items():
    if y[m].sum() < 5: continue
    print(f"{g:14}{y[m].sum():5}" + "".join(f"{roc_auc_score(y[m], s[m]):18.3f}  {y[m & (s >= np.quantile(s[m], .9))].sum() / y[m].sum():8.0%}" for s in score.values()))

best = score["and which monsters"]
print("\nsays -> happened:", " | ".join(f"{best[m].mean():.1%} -> {y[m].mean():.1%} ({m.sum()})" for lo, hi in ((0, .005), (.005, .02), (.02, .05), (.05, .1), (.1, 1))
                                        if (m := (best >= lo) & (best < hi)).any()))
# Would pulling one have helped: pulls of two or more against pulls of one that the model thinks as hard, monster for monster.
print("\npulls of 2+ against pulls of 1 with the same risk per monster (tanks):")
size = x[:, PULLED]
edges = np.quantile(alone[tank], [0, .5, .8, .9, .95, 1])
for lo, hi in zip(edges, edges[1:]):
    b = tank & (alone >= lo) & (alone <= hi)
    parts = [(b & (size == 1)), (b & (size == 2)), (b & (size >= 3))]
    print(f"  risk {lo:.1%}-{hi:.1%}: " + "   ".join(f"{n}: {y[p].mean():.1%} of {p.sum()} ({np.median(d['seconds'][p]):.0f} s)" for n, p in zip(("one", "two", "three+"), parts) if p.sum() > 20))
