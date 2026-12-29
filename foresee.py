"""EchoAI's forecast when a fight begins: will it take us under half HP? And what the deaths have in common. Run after decisions.py.

Each player is judged by a model that never saw them; only fights begun above 60% HP count for the scores.
"""
import collections
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from learn_choices import PLUGINS, folds, load, trees


def main():
    fights, x, _, out, _, _, who, _ = load()
    took = np.array([[len(f["took"]), sum(m[1] for m in f["took"]) / f["max_hp"]] for f in fights])
    x, y, died, group = np.column_stack([x, took]), out[:, 1] > 0, out[:, 0] > 0, folds(who)
    v = np.zeros(len(x))
    for g in range(5): v[group == g] = np.mean([trees(HistGradientBoostingClassifier, x[group != g], y[group != g], s).predict_proba(x[group == g])[:, 1] for s in range(3)], axis=0)
    fair = x[:, 3] >= .6
    simple = took[:, 0] * 1000 + x[:, 1]
    job = np.array([f["job"] for f in fights])
    def line(name, s):
        s = s & fair
        if y[s].sum() >= 8: print(f"  {name:8} {roc_auc_score(y[s], v[s]):.3f} (how many, how deep {roc_auc_score(y[s], simple[s]):.3f})  foreseen {v[s].sum():.0f}, happened {y[s].sum()} of {s.sum()}, {len(set(who[s]))} players")
    line("all", fair)
    for d, p in enumerate(PLUGINS): line(p[4:], x[:, 0] == d)
    for j, _ in collections.Counter(job).most_common(): line(j, job == j)
    order = np.argsort(-np.where(fair, v, -1)); n = fair.sum()
    for part in (.01, .05, .1): top = order[:int(n * part)]; print(f"  the {part:.0%} it fears most: {y[top].sum() / y[fair].sum():.0%} of the falls under half, {died[top].sum()} of {died[fair].sum()} deaths")
    print("  foreseen -> happened:", ", ".join(f"{v[s].mean():.1%} -> {y[s].mean():.1%} ({s.sum()})" for a, b in ((0, .01), (.01, .03), (.03, .1), (.1, .3), (.3, 1)) for s in [fair & (v >= a) & (v < b)] if s.sum()))
    later = np.array([f["later"] for f in fights]); count = took[:, 0]; tank = x[:, 2] == 0
    seen = v >= np.quantile(v[fair], .95)
    print(f"the {died.sum()} deaths, next to all fights:")
    for name, s in (("begun under 60% HP", ~fair), ("one taken, nobody joined later", (count == 1) & (later == 0)), ("others joined later", later > 0), ("two or more joined later", later > 1), ("two or more taken at once", count > 1), ("feared by EchoAI", seen), ("others joined, not feared", (later > 0) & ~seen), ("alone, not feared", (count == 1) & (later == 0) & ~seen & fair), ("tank", tank)):
        print(f"  {name:32} deaths {died[s].sum():3d} ({died[s].sum() / died.sum():.0%})   fights {s.mean():.0%}   one death in {s.sum() / max(died[s].sum(), 1):.0f}")
    for d, p in enumerate(PLUGINS):
        s = x[:, 0] == d; c = collections.Counter(f"{int((f - 1) // 10 * 10 + 1)}+" for f in x[s & died, 1])
        print(f"  {p[4:]}: {died[s].sum()} deaths, others joined later in {(died & s & (later > 0)).sum()}, players {len(set(who[s & died]))}; floors {c.most_common(6)}")


if __name__ == "__main__": main()
