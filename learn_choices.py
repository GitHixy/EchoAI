"""Learns how many monsters to take from what came of every fight, and asks whether that beats what was done. Offline RL: no simulator, only recordings.

    python learn_choices.py [cql]        (after decisions.py; cql, with d3rlpy, needs the venv-rl environment)

The cost of a choice is in seconds: the time until the next fight less what those kills usually take, a potion, a fall under half HP, a death; and what comes after it on the floor.
The examination is on players nothing was learned from, by doubly robust estimates: what the models say, corrected with the fights in which the player happened to choose the same.
Only choices players do make in such a spot (at least MADE of the times) are allowed: about the others the recordings know nothing.
"""
import os, pickle, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from reading import DATA, PLUGINS

DEATH, HALF, POTION, LATER, MADE = 7200.0, 60.0, 20.0, .9, .05
CHOICES = ("one", "two", "three or more")
OUTCOMES = ("deaths", "under half", "seconds a kill", "potions")


def load():
    with open(os.path.join(DATA, "decisions.pkl"), "rb") as f: d = pickle.load(f)
    fights, usual = d["fights"], d["usual"]
    hurts = lambda name, tank: usual.get((name, tank), usual.get((name, None), usual[None, tank]))
    x = np.array([[PLUGINS.index(f["plugin"]), f["floor"], f["role"], f["hp"], min(f["since"], 60), f["rampart"], f["big"], f["drunk"], *f["near"], hurts(f["took"][0][0], f["role"] == 0) * 100, f["took"][0][1] / f["max_hp"], f["max_hp"]] for f in fights], float)
    a = np.array([min(len(f["took"]), 3) - 1 for f in fights])
    out = np.array([[f["died"], f["low"] < .5, min(f["until"], 180), f["potions"]] for f in fights], float)
    kills = np.array([f["kills"] for f in fights], float)
    return fights, x, a, out, kills, np.array([f["held"] for f in fights]), np.array([f["who"] for f in fights]), np.array([f["last"] or f["died"] for f in fights])


def pace(x, out, kills, learn):
    """Usual seconds a kill, by dungeon, ten floors and role."""
    key = [tuple(k) for k in np.column_stack([x[:, 0], x[:, 1] // 10, x[:, 2]]).astype(int)]
    all_of, sums = {}, out[learn, 2].sum() / kills[learn].sum()
    for k, s, n, l in zip(key, out[:, 2], kills, learn):
        if l: v = all_of.setdefault(k, [0.0, 0.0]); v[0] += s; v[1] += n
    return np.array([all_of[k][0] / all_of[k][1] if k in all_of and all_of[k][1] >= 30 else sums for k in key])


def trees(kind, x, y, seed=0):
    return kind(max_depth=5, learning_rate=.06, max_iter=150, min_samples_leaf=60, l2_regularization=5, random_state=seed).fit(x, y)


def fitted_q(x, a, cost, over, rounds=6):
    """Fitted Q iteration: the value of each choice, with the best allowed one after it."""
    xa, after = np.column_stack([x, a]), np.minimum(np.arange(len(x)) + 1, len(x) - 1)
    made = trees(HistGradientBoostingClassifier, x, a).predict_proba(x) >= MADE
    target = cost
    for _ in range(rounds):
        q = trees(HistGradientBoostingRegressor, xa, target)
        each = np.column_stack([q.predict(np.column_stack([x, np.full(len(x), c)])) for c in range(3)])
        best = np.where(made, each, np.inf).min(1)
        target = cost + LATER * np.where(over, 0, best[after])
    return lambda s: np.column_stack([q.predict(np.column_stack([s, np.full(len(s), c)])) for c in range(3)])


def cql(x, a, cost, over):
    import d3rlpy, torch
    torch.set_num_threads(2); d3rlpy.seed(0)
    mean, spread = x.mean(0), x.std(0) + 1e-6
    ends = over.copy(); ends[-1] = True
    data = d3rlpy.dataset.MDPDataset(((x - mean) / spread).astype(np.float32), a.astype(np.int64)[:, None], (-cost / 100).astype(np.float32)[:, None], ends.astype(np.float32))
    learner = d3rlpy.algos.DiscreteCQLConfig(batch_size=1024, gamma=LATER, learning_rate=3e-4, alpha=1.0).create(device="cpu:0")
    learner.fit(data, n_steps=8000, n_steps_per_epoch=8000, show_progress=False, logger_adapter=d3rlpy.logging.NoopAdapterFactory())
    s = lambda v: ((v - mean) / spread).astype(np.float32)
    return lambda v: np.column_stack([-learner.predict_value(s(v), np.full((len(v), 1), c)) for c in range(3)])


def judge(x, a, out, kills, learn, test, pick):
    """What would have come of these choices for the players in test: each fight's (deaths, under half, seconds, potions, kills), real and estimated."""
    made = trees(HistGradientBoostingClassifier, x[learn], a[learn]).predict_proba(x[test])
    want, tx, ta, i = np.column_stack([out, kills]), x[test], a[test], np.arange(test.sum())
    xa = np.column_stack([x[learn], a[learn]])
    weight, said = np.minimum((pick == ta) / np.maximum(made[i, ta], MADE), 20), []
    for k in range(5):
        m = trees(HistGradientBoostingRegressor, xa, want[learn, k])
        had = np.column_stack([m.predict(np.column_stack([tx, np.full(len(tx), c)])) for c in range(3)])
        said.append(had[i, pick] + weight * (want[test, k] - had[i, ta]))
    return want[test], np.column_stack(said)


def score(v):
    m = v.mean(0)
    return np.array([m[0] / m[4] * 1000, m[1] / m[4] * 1000, m[2] / m[4], m[3] / m[4] * 1000])


def folds(who, n=5):
    """Players dealt into groups of about as many fights."""
    size, of = np.zeros(n), {}
    for p, c in sorted(zip(*np.unique(who, return_counts=True)), key=lambda v: -v[1]): of[p] = int(size.argmin()); size[of[p]] += c
    return np.array([of[w] for w in who])


def choose(how, x, a, cost, over, learn, test, dice):
    made = trees(HistGradientBoostingClassifier, x[learn], a[learn]).predict_proba(x[test])
    if how == "as they do": return made.argmax(1)
    if how == "one always": return np.zeros(test.sum(), int)
    if how == "two when others do": return np.where(made[:, 1] >= MADE, 1, 0)
    if how == "luck": cost = dice.permutation(cost)
    q = (cql if how == "cql" else fitted_q)(x[learn], a[learn], cost[learn], over[learn])
    return np.where(made >= MADE, q(x[test]), np.inf).argmin(1)


def main():
    _, x, a, out, kills, _, who, over = load()
    group, dice = folds(who), np.random.default_rng(0)
    ways = ["cql", "as they do"] if "cql" in sys.argv else ["learned", "as they do", "one always", "two when others do"] + ["luck"] * 4
    print(f"{len(x)} fights of {len(set(who))} players, each judged by models that never saw that player. For 1000 kills:")
    for n, how in enumerate(ways):
        real, said, pick = np.zeros((len(x), 5)), np.zeros((len(x), 5)), np.zeros(len(x), int)
        for g in range(5):
            learn, test = group != g, group == g
            usual = pace(x, out, kills, learn)
            cost = out[:, 2] - usual * kills + POTION * out[:, 3] + HALF * out[:, 1] + DEATH * out[:, 0]
            kept = os.path.join(DATA, f"cql-{g}.npy")
            if how == "cql" and os.path.exists(kept): pick[test] = np.load(kept)
            else: pick[test] = choose(how, x, a, cost, over, learn, test, dice)
            real[test], said[test] = judge(x, a, out, kills, learn, test, pick[test])
        if n == 0: print("  what happened       : deaths {:.2f}, under half {:.1f}, seconds a kill {:.1f}, potions {:.0f}".format(*score(real)))
        people = {p: np.flatnonzero(who == p) for p in set(who)}; names, draws = sorted(people), []
        for _ in range(200):
            s = np.concatenate([people[p] for p in dice.choice(names, len(names))]); draws.append(score(said[s]) / np.maximum(score(real[s]), 1e-9) - 1)
        lo, hi = np.quantile(draws, [.05, .95], axis=0)
        e = score(said) / score(real) - 1
        print(f"  {how:20}: " + ", ".join(f"{o} {v:+.0%} ({l:+.0%}..{h:+.0%})" for o, v, l, h in zip(OUTCOMES, e, lo, hi)) + f"; different in {(pick != a).mean():.0%}, more than one {np.mean(pick > 0):.0%}")
        if how in ("learned", "cql"):
            for d, p in enumerate(PLUGINS):
                s = x[:, 0] == d; r, v = score(real[s]), score(said[s]); print(f"      {p[4:]:8} deaths {r[0]:.2f} -> {v[0]:.2f}, under half {r[1]:.1f} -> {v[1]:.1f}, seconds {r[2]:.1f} -> {v[2]:.1f}")


def one_group(g):
    """The slow part alone, so that the five groups can run side by side: python learn_choices.py group <0-4>, then cql."""
    _, x, a, out, kills, _, who, over = load()
    group = folds(who); learn, test = group != g, group == g
    cost = out[:, 2] - pace(x, out, kills, learn) * kills + POTION * out[:, 3] + HALF * out[:, 1] + DEATH * out[:, 0]
    np.save(os.path.join(DATA, f"cql-{g}.npy"), choose("cql", x, a, cost, over, learn, test, None))


if __name__ == "__main__": one_group(int(sys.argv[2])) if "group" in sys.argv else main()
