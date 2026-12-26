"""How close the simulator is to the real fights, on players it has never seen. Run from the folder above.

    python sim/how_close.py <fights.pkl> [fights to replay] [quick: without the plain model]

Next to it, what a plain model says of the same fights from the same facts: a simulator that does worse has something wrong in it.
"""
import collections, math, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from fight_sim import Simulator, several

FOLDS, PLAYS, TRUST = 5, 60, 40  # TRUST: steps of a player's earlier fights that weigh as much as "like everybody else"
PLUGINS = ("autopalace", "autoheaven", "autoorthos", "autopilgrim")


def facts(f):
    ms = f["monsters"]
    first = [m for m in ms if m["joined"] < 6]
    return [f["start_hp"], len(first), len(ms), f["floor"], PLUGINS.index(f["plugin"]), f["role"], f["max_hp"], sum(m["max_hp"] * m["hp"] for m in ms),
            max(m["max_hp"] for m in ms), max(m["joined"] for m in ms), f["strength"], f["frailty"]]


def strengths(sim, fights):
    """How each player's earlier fights went against the average, fight by fight: known before it begins."""
    seen = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])
    for f in sorted(fights, key=lambda f: (f["played_at"], f["recording"])):
        s = seen[f["who"], f["job"], f["plugin"]]
        w = s[4] / (s[4] + TRUST)
        f["strength"] = math.exp(w * math.log(max(s[0], 1) / max(s[1], 1))) if s[1] > 0 else 1.0
        f["frailty"] = math.exp(w * math.log(max(s[2], .01) / max(s[3], .01))) if s[3] > 0 else 1.0
        (hurt, usual_hurt), (done, usual_done) = sim.expected(f)
        for i, v in enumerate((done, usual_done, hurt, usual_hurt, len(f["widths"]))): s[i] += v


def fold(args):
    path, k, count, quick = args
    with open(path, "rb") as f: fights = pickle.load(f)
    who = sorted({f["who"] for f in fights})
    np.random.default_rng(1).shuffle(who)
    held = set(who[k::FOLDS])
    train, test = [f for f in fights if f["who"] not in held], [f for f in fights if f["who"] in held and (f["ended"] or f["died"])]
    sim = Simulator(train, k)
    strengths(sim, train); strengths(sim, test)
    pick = np.random.default_rng(k).permutation(len(test))[:count // FOLDS]
    test = [test[i] for i in pick]
    if quick:
        length = low = risk = np.random.default_rng(0).random(len(test))
        return replay(sim, test, length, low, risk)
    x, y = np.array([facts(f) for f in train]), np.array([(f["seconds"], f["low"]) for f in train])
    t = np.array([facts(f) for f in test])
    length = np.exp(HistGradientBoostingRegressor(loss="absolute_error", max_iter=200).fit(x, np.log(y[:, 0])).predict(t))
    low = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200).fit(x, y[:, 1]).predict(t)
    risk = HistGradientBoostingClassifier(max_iter=100, learning_rate=.05).fit(x, y[:, 1] < .5).predict_proba(t)[:, 1]
    return replay(sim, test, length, low, risk)


def replay(sim, test, length, low, risk):
    out = []
    for f, a, b, c in zip(test, length, low, risk):
        seconds, lowest = sim.play(f, PLAYS, f["strength"], f["frailty"])
        out.append((f["seconds"], f["low"], np.median(seconds), np.median(lowest), (lowest < .5).mean(), (lowest < .3).mean(), (lowest <= 0).mean(),
                    (seconds < f["seconds"]).mean(), (lowest < f["low"]).mean() + .5 * (lowest == f["low"]).mean(), a, b, c,
                    several(len(f["monsters"])), f["role"], PLUGINS.index(f["plugin"]), f["floor"], lowest.mean(), seconds.mean(), sim.in_time))
    return out


def main():
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    with ProcessPoolExecutor(FOLDS) as pool:
        r = np.array(sum(pool.map(fold, [(sys.argv[1], k, count, "quick" in sys.argv) for k in range(FOLDS)]), []))
    np.save(sys.argv[1] + ".npy", r)
    real_s, real_low, s, low, under50, under30, dead, rank_s, rank_low, plain_s, plain_low, plain_risk, n, role, plugin, floor, mean_low, mean_s, in_time = r.T
    off = lambda a: np.median(np.abs(a - real_s) / real_s)
    print(f"{len(r)} fights of players it never saw; healing in time {in_time.mean():.2f}")
    print(f"length   off by {off(s):.0%} (plain model {off(plain_s):.0%}); all together {mean_s.sum() / real_s.sum():.2f} of the real time; inside its 80% range {np.mean((rank_s > .1) & (rank_s < .9)):.0%}")
    print(f"lowest   off by {np.mean(np.abs(low - real_low)):.3f} (plain model {np.mean(np.abs(plain_low - real_low)):.3f}); mean {mean_low.mean():.3f}, real {real_low.mean():.3f}; inside its 80% range {np.mean((rank_low >= .1) & (rank_low <= .9)):.0%}")
    print(f"under 50% {under50.mean():.1%}, real {np.mean(real_low < .5):.1%}; tells them apart {roc_auc_score(real_low < .5, under50):.3f} (plain model {roc_auc_score(real_low < .5, plain_risk):.3f})")
    print(f"under 30% {under30.mean():.2%}, real {np.mean(real_low < .3):.2%}; deaths {dead.mean():.2%}, real {np.mean(real_low <= 0):.2%}")
    for title, kind, names in (("monsters", n, {1: "1", 2: "2", 3: "3", 4: "4+"}), ("dungeon", plugin, dict(enumerate(PLUGINS))), ("role", role, dict(enumerate(("tank", "melee", "ranged", "caster", "healer"))))):
        for v, name in names.items():
            m = kind == v
            if m.sum() < 30: continue
            print(f"  {title} {name:12} {m.sum():5} fights: length {mean_s[m].mean():5.1f} s, real {real_s[m].mean():5.1f}; lowest {mean_low[m].mean():.3f}, real {real_low[m].mean():.3f}; "
                  f"under 50% {under50[m].mean():.1%}, real {np.mean(real_low[m] < .5):.1%}; under 30% {under30[m].mean():.2%}, real {np.mean(real_low[m] < .3):.2%}")


if __name__ == "__main__":
    main()
