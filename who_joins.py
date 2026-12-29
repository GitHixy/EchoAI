"""If we start the fight here, who else comes? Asked just before the first monster is on us.

    python who_joins.py [again]

For each monster nearby that isn't on us: does it come later than 3 s into the fight, without us hitting it or choosing it? Learned on
four groups of players and asked about the fifth, five times over, next to a simple rule: its distance, and whether it's walking.
"again" reads the recordings anew.
"""
import collections, glob, math, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from reading import DATA, PLUGINS, RECORDINGS, ROLES, recordings

ROWS = os.path.join(DATA, "who-joins.pkl")
NEAR, LONGEST = 45.0, 60.0
SIMPLE = 2  # the first columns are all the simple rule sees
NAMES = ["distance from its edge", "walking now", "nearest it gets in 5 s", "nearest it gets in 15 s", "speed", "angle from its nose", "how far it has wandered", "seconds since it moved",
         "seconds we've seen it", "distance from the one we fight", "our speed", "others near it", "others near us", "its hitbox", "its HP", "HP of the one we fight", "floor", "dungeon", "tank", "melee", "its kind comes", "its kind wanders"]


def before(track, t):
    """The last spot at or before t."""
    lo, hi = 0, len(track)
    while lo < hi:
        mid = (lo + hi) // 2
        if track[mid][0] <= t: lo = mid + 1
        else: hi = mid
    return track[lo - 1] if lo else None


def nearest(dx, dz, vx, vz, seconds):
    pace = vx * vx + vz * vz
    ahead = min(max(-(dx * vx + dz * vz) / pace, 0), seconds) if pace > .1 else 0
    return math.hypot(dx + vx * ahead, dz + vz * ahead)


class Floor:
    """One recording, to be looked at as it was at any moment."""
    def __init__(self, info, events, plugin):
        self.info, self.plugin, self.role = info, plugin, ROLES.get(info["job"])
        self.moves, self.hp, self.about, self.chosen, self.gone = collections.defaultdict(list), collections.defaultdict(list), {}, [], {}
        for e in events:
            if e[1] == "move": self.moves[e[2]].append((e[0], *e[3:6]))
            elif e[1] == "hp": self.hp[e[2]].append((e[0], e[3]))
            elif e[1] == "choice" and e[3] in ("pull", "pull_in"): self.chosen.append(e[0])
            elif e[1] == "actor" and e[3] == 5: self.about[e[2]] = e
            elif e[1] == "dead": self.gone[e[2]] = e[0]
        on, self.fights = set(), []
        for e in events:
            t, kind, who = e[0], e[1], e[2]
            if kind == "on_us" and e[3] and who in self.about:
                if not on: self.fights.append({"t": t, "first": who, "came": {}, "died": False, "end": None})
                if who not in on and who != self.fights[-1]["first"]: self.fights[-1]["came"].setdefault(who, t)
                on.add(who)
            elif kind in ("on_us", "dead") and who in on:
                on.discard(who)
                if not on: self.fights[-1]["end"] = t
            elif kind == "end" and self.fights:
                if e[3] and (on or t - (self.fights[-1]["end"] or t) < 5): self.fights[-1]["died"] = True
                self.fights[-1]["end"] = self.fights[-1]["end"] or t

    def look(self, t, first):
        """{monster: what's known about it at t}, for a fight with first; None when we or it can't be placed."""
        us, us0, target = before(self.moves[0], t), before(self.moves[0], t - 2), before(self.moves[first], t)
        if not us or not target: return None
        here = {w: before(self.moves[w], t) for w, a in self.about.items() if w != first and not self.gone.get(w, 1e9) <= t and a[0] <= t}
        here = {w: m for w, m in here.items() if m and math.dist(m[1:3], us[1:3]) < NEAR}
        seen = {}
        for w, m in here.items():
            past = [q for q in self.moves[w] if q[0] <= t]
            m0 = before(past, t - 3) or past[0]
            lapse = max(t - m0[0], .5) if m0 is not m else 3
            vx, vz = (m[1] - m0[1]) / min(lapse, 3.5), (m[2] - m0[2]) / min(lapse, 3.5)
            dx, dz, box = m[1] - us[1], m[2] - us[2], self.about[w][7]
            turn = abs((math.atan2(-dx, -dz) - m[3] / 256 * math.tau + math.pi) % math.tau - math.pi)
            stirred = [q[0] for p, q in zip(past, past[1:]) if math.dist(p[1:3], q[1:3]) > .3]
            seen[w] = [math.hypot(dx, dz) - box, math.hypot(vx, vz) > .5, nearest(dx, dz, vx, vz, 5) - box, nearest(dx, dz, vx, vz, 15) - box, math.hypot(vx, vz), turn,
                       max(math.dist(past[0][1:3], q[1:3]) for q in past), t - stirred[-1] if stirred else 99, t - past[0][0], math.dist(m[1:3], target[1:3]),
                       math.dist(us[1:3], us0[1:3]) / 2 if us0 else 0, sum(math.dist(o[1:3], m[1:3]) < 8 for o in here.values()) - 1, sum(math.dist(o[1:3], us[1:3]) < 15 for o in here.values()),
                       box, self.about[w][6], self.about[first][6], self.info["floor"], self.plugin, self.role == 0, self.role == 1]
        return seen

    def wanted(self, fight, w):
        """It came with the first ones, or because we hit it or chose it."""
        came = fight["came"].get(w)
        if came is None: return False
        was = next((s for at, s in reversed(self.hp[w]) if at <= came - 1.5), 1.0)
        hit = min((s for at, s in self.hp[w] if came - 1.5 < at <= came + 1), default=was) < was - .001
        return came - fight["t"] <= 3 or hit or any(came - 8 <= c <= came + .5 for c in self.chosen)


def one_file(path):
    plugin, out = PLUGINS.index(os.path.basename(os.path.dirname(path))), []
    for info, _, _, events in recordings(path):
        if info["floor"] % 10 == 0: continue
        floor = Floor(info, events, plugin)
        for f in floor.fights:
            seen = floor.look(f["t"] - .5, f["first"])
            if seen is None: continue
            rows = [(floor.about[w][4], f["came"].get(w, 1e9) - f["t"] < LONGEST, x) for w, x in seen.items() if not floor.wanted(f, w)]
            out.append((info["install_id"], info["job"], plugin, info["floor"], f["died"], rows))
    return out


def groups(who):
    """Five groups of whole players, as even as they come."""
    names, many = np.unique(who, return_counts=True)
    load, group = np.zeros(5), {}
    for i in np.argsort(-many): g = int(load.argmin()); group[names[i]] = g; load[g] += many[i]
    return np.array([group[w] for w in who])


def kinds(kind, came, wandered, learn):
    """How often each kind comes and wanders, among the players learned from, pulled to the usual when seldom seen."""
    usual = came[learn].mean(), wandered[learn].mean()
    n = np.bincount(kind[learn], minlength=kind.max() + 1)
    return [((np.bincount(kind[learn], v[learn], minlength=len(n)) + 30 * u) / (n + 30)) for v, u in zip((came, wandered), usual)]


def main():
    if "again" in sys.argv or not os.path.exists(ROWS):
        files = sorted((p for d in PLUGINS for p in glob.glob(os.path.join(RECORDINGS, d, "*.zip"))), key=os.path.getsize, reverse=True)
        with ProcessPoolExecutor(10) as pool: fights = sum(pool.map(one_file, files), [])
        pickle.dump(fights, open(ROWS, "wb"))
    fights = pickle.load(open(ROWS, "rb"))
    f = np.repeat(np.arange(len(fights)), [len(x[5]) for x in fights])
    rows = [r for x in fights for r in x[5]]
    _, kind = np.unique([r[0] for r in rows], return_inverse=True)
    y, x = np.array([r[1] for r in rows], float), np.array([r[2] for r in rows], np.float32)
    who, died = np.array([a[0] for a in fights]), np.array([a[4] for a in fights])
    tank, dungeon = np.array([ROLES.get(a[1]) == 0 for a in fights]), np.array([a[2] for a in fights])
    names, group = np.unique(who), groups(who)
    print(f"{len(fights)} fights of {len(names)} players, {len(y)} monsters nearby, {y.mean():.1%} came")
    simple, echo = np.zeros(len(y)), np.zeros(len(y))
    for g in range(5):
        a, b = group[f] != g, group[f] == g
        # The rates of a row's own kind mustn't have its own answer in them: they come from the other learning groups.
        rate = np.zeros((len(y), 2))
        for h in range(5):
            inside = a & (group[f] != h) if h != g else a
            at = group[f] == h
            for c, r in enumerate(kinds(kind, y, (x[:, 6] > 3).astype(float), inside)): rate[at, c] = r[kind[at]]
        full = np.column_stack([x, rate])
        new = lambda **k: HistGradientBoostingClassifier(learning_rate=.06, random_state=0, **k)
        simple[b] = new(max_iter=100, max_leaf_nodes=8).fit(x[a][:, :SIMPLE], y[a]).predict_proba(x[b][:, :SIMPLE])[:, 1]
        echo[b] = new(max_iter=250, max_leaf_nodes=24, min_samples_leaf=80).fit(full[a], y[a]).predict_proba(full[b])[:, 1]
    any_ = lambda p: 1 - np.exp(np.bincount(f, np.log(1 - np.clip(p, 0, .999)), minlength=len(fights)))
    came = np.bincount(f, y, minlength=len(fights)) > 0
    ps, pe = any_(simple), any_(echo)
    print(f"fights with someone coming: {came.mean():.1%}, {died[came].sum()} of the {died.sum()} deaths in them\n")

    def show(title, m, share=.1):
        if came[m].sum() < 20: return print(f"{title:14} too few")
        cut = lambda p: p >= np.sort(p[m])[-max(int(m.sum() * share), 1)]
        s, e = cut(ps) & m, cut(pe) & m
        print(f"{title:14} fights {m.sum():6d} came {came[m].mean():5.1%} | AUC {roc_auc_score(came[m], ps[m]):.3f} -> {roc_auc_score(came[m], pe[m]):.3f} | precision {average_precision_score(came[m], ps[m]):.3f} -> {average_precision_score(came[m], pe[m]):.3f}"
              f" | the {share:.0%} most feared: {came[s].sum() / came[m].sum():.0%} -> {came[e].sum() / came[m].sum():.0%} of them, right {came[s].mean():.0%} -> {came[e].mean():.0%}, deaths {died[s].sum()} -> {died[e].sum()} of {died[m].sum()}")
    everyone = np.ones(len(fights), bool)
    show("all", everyone); show("all, 3%", everyone, .03)
    for g in range(5): show(f"group {g + 1}", group == g)
    show("tanks", tank); show("others", ~tank)
    for i, p in enumerate(PLUGINS): show(p, dungeon == i)
    jobs = np.array([a[1] for a in fights])
    for j, n in collections.Counter(jobs).most_common(): show(j, jobs == j)
    for q in (.05, .1, .2, .3, .5):
        s = (pe > q * .8) & (pe < q * 1.2)
        if s.sum() > 100: print(f"says about {pe[s].mean():.0%}: happened {came[s].mean():.0%} ({s.sum()} fights)")


if __name__ == "__main__":
    main()
