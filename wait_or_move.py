"""Someone is likely to join if we start here: does it help to wait, or to fight further off?

    python wait_or_move.py [again]

Nobody waited on purpose, so it compares fights that looked just as risky a few seconds before: those begun at once, those begun after
standing there, those begun after walking elsewhere, and those where the monster was drawn away once it was on us.

27/12/2026: not shown to help. Drawn away, half as many were joined, but that was mostly the job: within the same one -19% (-45..+15).
"""
import collections, glob, math, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from reading import DATA, PLUGINS, RECORDINGS, ROLES, recordings
from who_joins import LONGEST, Floor, before, groups, kinds

FILE = os.path.join(DATA, "wait-or-move.pkl")
BACK = (0, 4, 8, 12, 16)  # seconds before the pull
SOON = 6  # seconds into the fight in which the monster is drawn away
KNOWN = [0, 1, 2, 3, 16, 17, 20, 21]  # what a simple rule would look at


def one_file(path):
    plugin, out = PLUGINS.index(os.path.basename(os.path.dirname(path))), []
    for info, _, _, events in recordings(path):
        if info["floor"] % 10 == 0: continue
        floor = Floor(info, events, plugin)
        ended = -99.0
        for f in floor.fights:
            t, us = f["t"], lambda at: before(floor.moves[0], at)
            looks = []
            for back in BACK:
                at = t - .5 - back
                if back and (at <= ended or at < floor.about[f["first"]][0]): break
                seen = floor.look(at, f["first"])
                if seen is None: break
                looks.append((math.dist(us(at)[1:3], us(t - .5)[1:3]), [(floor.about[w][4], not floor.wanted(f, w) and f["came"].get(w, 1e9) - t < LONGEST, x) for w, x in seen.items() if not floor.wanted(f, w)]))
            if looks and f["end"]:
                came = any(not floor.wanted(f, w) and c - t < LONGEST for w, c in f["came"].items())
                low = min((s for at, s in floor.hp[0] if t <= at <= f["end"] + 1), default=1)
                start = next((s for at, s in reversed(floor.hp[0]) if at <= t), 1.0)
                here, later = us(t), us(t + SOON)
                # Away from the monster nearest to us, or just anywhere.
                near = min(floor.look(t - .5, f["first"]).items(), key=lambda kv: kv[1][0], default=(None,))[0]
                at = before(floor.moves[near], t) if near else None
                away = math.dist(later[1:3], at[1:3]) - math.dist(here[1:3], at[1:3]) if at and here and later else np.nan
                first_join = min((c - t for w, c in f["came"].items() if not floor.wanted(f, w)), default=1e9)
                out.append((info["install_id"], info["job"], plugin, info["floor"], f["died"], came, low, start, math.dist(here[1:3], later[1:3]) if here and later and f["end"] > t + SOON else None, looks, away, first_join))
            ended = f["end"] or 1e9
    return out


def main():
    if "again" in sys.argv or not os.path.exists(FILE):
        files = sorted((p for d in PLUGINS for p in glob.glob(os.path.join(RECORDINGS, d, "*.zip"))), key=os.path.getsize, reverse=True)
        with ProcessPoolExecutor(10) as pool: pickle.dump(sum(pool.map(one_file, files), []), open(FILE, "wb"))
    fights = [x for x in pickle.load(open(FILE, "rb")) if (ROLES.get(x[1]) == 0) == ("tanks" in sys.argv)]
    group = groups(np.array([x[0] for x in fights]))
    came, died, low = (np.array([x[i] for x in fights], float) for i in (5, 4, 6))
    flat = [(n, b, *r) for n, x in enumerate(fights) for b, (_, rows) in enumerate(x[9]) for r in rows]
    n, back, y = (np.array([r[i] for r in flat], int) for i in (0, 1, 3))
    _, kind = np.unique([r[2] for r in flat], return_inverse=True)
    x = np.array([r[4] for r in flat], np.float32)
    risk, now = np.full((len(fights), len(BACK)), np.nan), back == 0
    for i, f in enumerate(fights): risk[i, :len(f[9])] = 0
    p = np.zeros(len(y))
    for g in range(5):
        a = (group[n] != g) & now
        rate = np.zeros((len(y), 2))
        for h in range(5):
            inside, at = a & (group[n] != h) if h != g else a, group[n] == h
            for c, r in enumerate(kinds(kind, y.astype(float), (x[:, 6] > 3).astype(float), inside)): rate[at, c] = r[kind[at]]
        full, b = np.column_stack([x, rate])[:, KNOWN], group[n] == g
        p[b] = HistGradientBoostingClassifier(learning_rate=.05, max_iter=120, max_leaf_nodes=12, min_samples_leaf=60, random_state=0).fit(full[a], y[a]).predict_proba(full[b])[:, 1]
    np.subtract.at(risk, (n, back), -np.log(1 - np.clip(p, 0, .999)))
    risk = 1 - np.exp(risk) if (risk[~np.isnan(risk)] <= 0).all() else 1 - np.exp(-risk)
    walked = np.array([[f[9][b][0] if b < len(f[9]) else np.nan for b in range(len(BACK))] for f in fights])
    drawn = np.array([np.nan if f[8] is None else f[8] for f in fights])
    high = np.quantile(risk[:, 0], .9), np.quantile(risk[:, 0], .97)
    print(f"{len(fights)} fights, {came.mean():.1%} joined, {int(died.sum())} deaths; risky from {high[0]:.0%} (one in ten), {high[1]:.0%} (three in a hundred)")

    def line(title, m):
        if m.sum() < 30: return print(f"   {title:52} {m.sum():5d} fights: too few")
        by = " ".join(f"{came[m & (group == g)].mean():4.0%}" if (m & (group == g)).sum() >= 15 else "   -" for g in range(5))
        print(f"   {title:52} {m.sum():5d} fights  joined {came[m].mean():5.1%}  (by group {by})  under half {np.mean(low[m] < .5):4.0%}  died {int(died[m].sum())}")
    for q in high:
        print(f"\nRISKY FROM {q:.0%}")
        for b, s in enumerate(BACK[1:], 1):
            was = risk[:, b] >= q
            still, stood = risk[:, 0] >= q, walked[:, b] < 4
            print(f" risky {s} s before the pull:")
            line("stood there, still risky at the pull", was & stood & still); line("stood there, it had passed", was & stood & ~still)
            line("walked on, still risky at the pull", was & ~stood & still); line("walked on, no longer risky", was & ~stood & ~still)
        print(" risky at the pull, then in the first 6 s:")
        r = risk[:, 0] >= q
        for title, m in (("stayed within 4 y", drawn < 4), ("4 to 10 y", (drawn >= 4) & (drawn < 10)), ("went 10 y or more", drawn >= 10)): line(title, r & m)
        print("   risk at the pull in those three: " + ", ".join(f"{risk[r & m, 0].mean():.1%}" for m in (drawn < 4, (drawn >= 4) & (drawn < 10), drawn >= 10)))
    # The same, cleaner: still alone after those seconds, joined later or not, next to fights of the same job, dungeon and risk.
    away, first = np.array([f[10] for f in fights], float), np.array([f[11] for f in fights])
    dungeon, floors = np.array([f[2] for f in fights]), np.array([f[3] for f in fights])
    later, who = (first > SOON) & (first < LONGEST), np.array([f[0] for f in fights])
    alone = ~np.isnan(drawn) & (first > SOON) & (risk[:, 0] >= high[0])
    _, job = np.unique([f[1] for f in fights], return_inverse=True)  # machinists back off, melee stand: without it, the job passes for the moving
    cell = job * 10000 + dungeon * 1000 + (floors > 50) * 100 + np.digitize(risk[:, 0], [.1, .15, .25])
    def compare(moved, stayed, what, m):
        """How much less often it happens moved than stayed, cell by cell, as Mantel and Haenszel weigh them."""
        top = bottom = 0.0
        for c in np.unique(cell[m]):
            a, b = m & (cell == c) & moved, m & (cell == c) & stayed
            if a.sum() and b.sum(): t = a.sum() + b.sum(); top += what[a].sum() * b.sum() / t; bottom += what[b].sum() * a.sum() / t
        return top / bottom - 1 if bottom else np.nan
    print(f"\nSTILL ALONE AFTER {SOON} s, SAME JOB, DUNGEON, DEPTH AND RISK: {alone.sum()} risky fights, {later[alone].mean():.1%} joined later")
    rng, players = np.random.default_rng(0), np.unique(who[alone])
    where = {p: np.flatnonzero(alone & (who == p)) for p in players}
    for title, moved, stayed in (("10 y or more, anywhere, against under 4", drawn >= 10, drawn < 4), ("8 y further from the nearest, against under 2", away >= 8, np.abs(away) < 2), ("8 y nearer to it, against under 2", away <= -8, np.abs(away) < 2)):
        print(f" {title}: {(alone & moved).sum()} fights against {(alone & stayed).sum()}")
        for name, what in (("joined later", later), ("under half HP", low < .5), ("died", died > 0)):
            draws = []
            for _ in range(300):
                take = np.concatenate([where[p] for p in rng.choice(players, len(players))])
                k = np.bincount(take, minlength=len(fights)).astype(float)
                top = bottom = 0.0
                for c in np.unique(cell[take]):
                    a, b = k * (cell == c) * moved, k * (cell == c) * stayed
                    if a.sum() and b.sum(): t = a.sum() + b.sum(); top += (a * what).sum() * b.sum() / t; bottom += (b * what).sum() * a.sum() / t
                if bottom: draws.append(top / bottom - 1)
            lo, hi = np.percentile(draws, (5, 95)) if draws else (np.nan, np.nan)
            print(f"   {name:14} {what[alone & moved].mean():5.1%} against {what[alone & stayed].mean():5.1%}, evened out {compare(moved, stayed, what, alone):+4.0%} ({lo:+.0%}..{hi:+.0%}); by group " + " ".join(f"{compare(moved, stayed, what, alone & (group == g)):+4.0%}" for g in range(5)))


if __name__ == "__main__":
    main()
