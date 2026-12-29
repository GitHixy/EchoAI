"""What the risk and the pull training share."""
import collections
import numpy as np
import shared
from sklearn.ensemble import HistGradientBoostingClassifier


def rates(rows, target, monsters):
    """How often each monster was on someone before danger, and the average of all."""
    seen, bad, mean = collections.Counter(), collections.Counter(), target[rows].mean()
    if isinstance(monsters, shared.Lists):
        times = np.bincount(monsters.row[rows], minlength=len(monsters.each))
        hits = np.bincount(monsters.row[rows], target[rows].astype(float), len(monsters.each))
        for ms, n, h in zip(monsters.each, times.tolist(), hits.tolist()):
            for i in set(ms) if n else ():
                seen[i] += n
                bad[i] += h
        return {i: (bad[i] + 200 * mean) / (seen[i] + 200) for i in seen}, mean
    for i in rows:
        for m in set(monsters[i]):
            seen[m] += 1
            bad[m] += target[i]
    return {m: (bad[m] + 200 * mean) / (seen[m] + 200) for m in seen}, mean


def strength(rows, target, monsters):
    """Two columns, the worst of the monsters on us and their sum; one seldom met counts as average."""
    rate, mean = rates(rows, target, monsters)
    if isinstance(monsters, shared.Lists): return strengths(monsters.each, rate, mean)[monsters.row]
    return strengths(monsters, rate, mean)


def strengths(monsters, rate, mean):
    return np.array([[max((rate.get(m, mean) for m in ms), default=mean), sum(rate.get(m, mean) for m in ms)] for ms in monsters])


def with_strength(x, y, monsters, who, train, test):
    """The features with the monsters' two columns. The training rows' own come from the other half, or the model would trust them too much."""
    half = np.isin(who[train], np.unique(who[train])[::2])
    a, b = train[half], train[~half]
    own = np.zeros((len(y), 2))
    own[a], own[b] = strength(b, y, monsters)[a], strength(a, y, monsters)[b]
    if len(test): own[test] = strength(train, y, monsters)[test]
    return np.hstack([x, own])


def trees():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=5.0, random_state=0)
