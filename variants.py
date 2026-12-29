"""Which readings make the warnings better? Every variant on the same players it wasn't trained on. python variants.py <examples.npz> [variant ...]"""
import sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

d = np.load(sys.argv[1]); x, y, lost, who, floor, plugin, level = (d[k] for k in ("x", "y", "lost", "who", "floor", "plugin", "level"))
names = [str(n) for n in d["features"]]; OLD = names.index("steel") + 1
rng = np.random.default_rng(0)


def learned(column, target, rows, prior=200):
    """For every row the worst and the sum of what its ids usually bring, learned from some rows only."""
    texts, code = [t.split() for t in d[column]], d[column + "_row"]
    count, total = np.bincount(code[rows], minlength=len(texts)), np.bincount(code[rows], target[rows], minlength=len(texts))
    mean, seen, bad = target[rows].mean(), {}, {}
    for t, c, s in zip(texts, count, total):
        for i in set(t): seen[i] = seen.get(i, 0) + c; bad[i] = bad.get(i, 0) + s
    rate = {i: (bad[i] + prior * mean) / (seen[i] + prior) for i in seen}
    value = np.array([[max((rate[i] for i in t), default=mean), sum(rate[i] for i in t)] for t in texts], np.float32)
    return value[code]


def encoded(what, train, test):
    """Learned columns: the training rows' come from the other half of the players."""
    half = np.isin(who[train], np.unique(who[train])[::2]); a, b = train[half], train[~half]; out = []
    for column, target in what:
        v = np.empty((len(y), 2), np.float32); on_a, on_b = learned(column, target, a), learned(column, target, b)
        v[a], v[b] = on_b[a], on_a[b]; v[test] = learned(column, target, train)[test]; out.append(v)
    return np.hstack(out)


yf, lf = y.astype(np.float32), lost.astype(np.float32)
base = [("monsters", yf)]
places = np.stack([plugin == p for p in ("autopalace", "autoheaven", "autopilgrim")], 1).astype(np.float32)
V = {"as now": (list(range(OLD)), base, []), "casts": (list(range(OLD)), base + [("casts", yf), ("casts", lf)], []),
     "damage": (list(range(OLD)), base + [("casts", yf), ("casts", lf), ("monsters", lf)], []),
     "statuses": (list(range(OLD)), base + [("casts", yf), ("casts", lf), ("monsters", lf), ("statuses", yf)], []),
     "all": (list(range(len(names))), base + [("casts", yf), ("casts", lf), ("monsters", lf), ("statuses", yf)], [places, level[:, None].astype(np.float32)])}
run = np.cumsum(np.r_[True, floor[1:] != floor[:-1]]); start = y & ~np.r_[False, y[:-1] & (run[1:] == run[:-1])]
danger = np.where(y, np.cumsum(start), 0); last = np.zeros(danger.max() + 1, int); last[danger] = np.arange(len(y))
G = {"Palace 1-100": (plugin == "autopalace") & (level <= 100), "Palace 101-200": (plugin == "autopalace") & (level > 100), "Orthos 1-30": (plugin == "autoorthos") & (level <= 30),
     "Orthos 31-100": (plugin == "autoorthos") & (level > 30), "Heaven 1-50": (plugin == "autoheaven") & (level <= 50), "Heaven 51-100": (plugin == "autoheaven") & (level > 50), "Pilgrim": plugin == "autopilgrim"}


def score(p):
    for g, m in G.items():
        rows = np.flatnonzero(m); q, yy, dd = p[rows], y[rows], danger[rows]; total, line = len(np.unique(dd[yy])), []
        hit = np.flatnonzero(yy); top = np.zeros(danger.max() + 1); np.maximum.at(top, dd[hit], q[hit]); tops = np.sort(top[np.unique(dd[yy])])[::-1]
        for want in (.85, .75, .6):
            t = tops[int(np.ceil(want * total)) - 1]; al = q >= t; h = np.flatnonzero(al & yy); met, first = np.unique(dd[h], return_index=True)
            line.append(f"{want:.0%}: {yy[al].mean():4.0%} ({(last[met] - rows[h[first]] >= 2).sum() / total:3.0%} early)")
        print(f"  {g:15}{total:4}  " + "  ".join(line), flush=True)


if __name__ == "__main__":
    print(f"{len(y)} seconds, {y.sum()} before danger, {danger.max()} dangers")
    for name in sys.argv[2:] or V:
        cols, what, extra = V[name]; p, at = np.zeros(len(y)), time.time()
        for train, test in GroupKFold(5).split(x, y, who):
            full = np.hstack([x[:, cols], encoded(what, train, test), *extra])
            keep = train[y[train] | (rng.random(len(train)) < .2)]
            model = HistGradientBoostingClassifier(max_iter=250, learning_rate=.06, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5., random_state=0)
            p[test] = model.fit(full[keep], y[keep], np.where(y[keep], 1., 5.)).predict_proba(full[test])[:, 1]
        np.save(f"{sys.argv[1]}.{name.replace(' ', '-')}.npy", p.astype(np.float32))
        print(f"{name} ({time.time() - at:.0f} s)"); score(p)
