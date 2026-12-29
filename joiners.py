"""Can it be told which sleeping monster is about to join? Run from the folder above.

    python arena/joiners.py

Every 2 s, for each monster nearby that isn't on us: does it come at us within 6 s? Learned on four fifths of the players, tried on the others, next to the distance alone.
"""
import collections, glob, math, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from reading import RECORDINGS, ROLES, held_out, recordings

PLUGINS = ("autoheaven", "autoorthos", "autopilgrim", "autopalace")
EVERY, AHEAD, NEAR = 2.0, 6.0, 30.0
NAMES = ["distance from its edge", "how fast we near it", "nearest it will be", "angle from its nose", "it moves", "on us now", "seconds fighting", "fighting", "floor", "tank", "dungeon", "hitbox", "others near it", "known to come (kind)"]


def one_file(path):
    plugin, out = PLUGINS.index(os.path.basename(os.path.dirname(path))), []
    for info, _, _, events in recordings(path):
        if info["floor"] % 10 == 0: continue
        name, hitbox, pos, on, dead, joined, us, was, fight, nxt, rows = {}, {}, {}, set(), set(), collections.defaultdict(list), None, None, None, 0.0, []
        for e in events:
            t, kind, who = e[0], e[1], e[2]
            while us and t >= nxt:
                speed = ((us[0] - was[0]) / EVERY, (us[1] - was[1]) / EVERY) if was else (0.0, 0.0)
                idle = [w for w in pos if w in name and w not in on and w not in dead and math.dist(pos[w][1:3], us) < NEAR]
                for w in idle:
                    at = pos[w]
                    dx, dz = us[0] - at[1], us[1] - at[2]
                    d = math.hypot(dx, dz)
                    closing = -(dx * speed[0] + dz * speed[1]) / max(d, .1)
                    pace = speed[0] ** 2 + speed[1] ** 2
                    ahead = min(max(-(dx * speed[0] + dz * speed[1]) / pace, 0), 4) if pace > .1 else 0
                    turn = abs((math.atan2(dx, dz) - at[3] / 256 * math.tau + math.pi) % math.tau - math.pi)
                    rows.append((nxt, w, [d - hitbox[w], closing, math.hypot(dx + speed[0] * ahead, dz + speed[1] * ahead) - hitbox[w], turn, nxt - at[0] < 3 and at[4], len(on), nxt - fight if fight is not None else 0,
                                          bool(on), info["floor"], ROLES.get(info["job"]) == 0, plugin, hitbox[w], sum(math.dist(pos[o][1:3], at[1:3]) < 8 for o in idle) - 1]))
                was, nxt = us, max(nxt + EVERY, t - EVERY)
            if kind == "actor" and e[3] == 5: name[who], hitbox[who] = e[4], e[7]; dead.discard(who)
            elif kind == "move":
                if who == 0: us = e[3:5]
                else: pos[who] = (t, *e[3:6], who in pos)
            elif kind == "on_us":
                if e[3]:
                    if not on: fight = t
                    on.add(who); joined[who].append(t)
                else: on.discard(who)
                if not on: fight = None
            elif kind == "dead": dead.add(who); on.discard(who)
        out += [(held_out(info["install_id"]), name[w], x, any(t < j <= t + AHEAD for j in joined[w])) for t, w, x in rows]
    return out


def main():
    files = [p for d in PLUGINS for p in glob.glob(os.path.join(RECORDINGS, d, "*.zip"))]
    with ProcessPoolExecutor(6) as pool: rows = sum(pool.map(one_file, files), [])
    held, kind, y = np.array([r[0] for r in rows]), [r[1] for r in rows], np.array([r[3] for r in rows])
    x = np.array([r[2] for r in rows], dtype=np.float32)
    seen = collections.defaultdict(lambda: [0, 0])  # how often each kind comes when we're near, on the training players
    for k, h, near, came in zip(kind, held, x[:, 0] < 12, y):
        if near and not h: seen[k][0] += came; seen[k][1] += 1
    usual = sum(v[0] for v in seen.values()) / sum(v[1] for v in seen.values())
    x = np.column_stack([x, [(seen[k][0] + 20 * usual) / (seen[k][1] + 20) if k in seen else usual for k in kind]])
    print(f"{len(y)} looks at a sleeping monster, {y.mean():.1%} came within {AHEAD:.0f} s; {held.sum()} of players never learned from")
    for title, only in (("walking", x[:, 7] == 0), ("in a fight", x[:, 7] == 1)):
        a, b = only & ~held, only & held
        if a.sum() > 900_000: a[np.flatnonzero(a)[np.random.default_rng(0).random(a.sum()) > 900_000 / a.sum()]] = False
        far = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(x[a][:, :1], y[a]).predict_proba(x[b][:, :1])[:, 1]
        model = HistGradientBoostingClassifier(max_iter=250, learning_rate=.08, max_leaf_nodes=40, random_state=0).fit(x[a], y[a])
        got = model.predict_proba(x[b])[:, 1]
        print(f"{title}: {b.sum()} looks, {y[b].mean():.2%} came")
        for what, p in (("distance alone", far), ("EchoAI", got)):
            top = np.argsort(-p)[:max(int(y[b].sum()), 1)]
            print(f"  {what:<15} tells them apart {roc_auc_score(y[b], p):.3f}  precision {average_precision_score(y[b], p):.2f}  of as many warnings as came, right {y[b][top].mean():.0%}")
        for q in (.05, .1, .2, .4, .6):
            s = (got > q - q / 3) & (got < q + q / 3)
            if s.sum() > 200: print(f"    says about {got[s].mean():.0%}: happened {y[b][s].mean():.0%} ({s.sum()} times)")


if __name__ == "__main__":
    main()
