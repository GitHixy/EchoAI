"""Where will that walking monster be in a few seconds? Its route learned from other players' floors.

    python patrol_routes.py [again]

A monster that walks before any fight is asked about every 3 seconds: where is it 8 seconds later, and does it come within reach
of the player, who is taken to stand still? Four ways to answer: straight on; its own round on this floor, once seen; the rounds
others saw at that spot of that zone, walking that way; its own round first, then the others'. Learned on four groups of players
and asked about the fifth, five times over. "again" reads the recordings anew.
"""
import collections, glob, hashlib, math, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from reading import DATA, PLUGINS, RECORDINGS, recordings

ROWS = os.path.join(DATA, "patrol-routes.pkl")
STEPS = (2, 4, 6, 8, 10)
AT = STEPS.index(8)
CELL, OWN_NEAR, REACH, AHEAD = 2.0, 2.5, 10.5, 8
FEWEST, MOST = 4, 40


def group(player):
    return int(hashlib.sha256(str(player).encode()).hexdigest(), 16) % 5


def walkers(rows):
    """Without the kinds that run: one of them, always on the same line, made half of Pilgrim's Traverse and all of its good figures."""
    pace, kind = np.hypot(rows[:, 5], rows[:, 6]) / 2, rows[:, 2]
    runs = [k for k in np.unique(kind) if np.median(pace[kind == k]) > 3.2]
    return rows[~np.isin(kind, runs)]


def by_second(track, first, last):
    spots, i = [], 0
    for s in range(first, last + 1):
        while i + 1 < len(track) and track[i + 1][0] <= s: i += 1
        spots.append(track[i][1:])
    return np.array(spots, np.float32)


def rounds(path):
    """One row for each time a walking monster is asked about."""
    rows = []
    for info, territory, _, events in recordings(path):
        if info["floor"] % 10 == 0: continue
        kinds, tracks, over = {}, collections.defaultdict(list), {}
        for e in events:
            if e[1] == "actor": kinds[e[2]] = (e[3], e[5], e[7])
            elif e[1] == "move": tracks[e[2]].append((e[0], e[3], e[4]))
            elif e[1] == "dead" or (e[1] == "on_us" and e[3]): over.setdefault(e[2], e[0])
        end = events[-1][0]
        if not tracks[0]: continue
        who = group(info["install_id"])
        for w, track in tracks.items():
            if w == 0 or kinds.get(w, (0,))[0] != 5: continue
            track = [m for m in track if m[0] < over.get(w, end) - .5]
            if len(track) < 2: continue
            first, last = math.ceil(track[0][0]), int(min(over.get(w, end) - 1, track[-1][0] + 5))
            if last - first < 14: continue
            spots = by_second(track, first, last)
            us = by_second(tracks[0], first, last)
            if np.hypot(*(spots - spots[0]).T).max() < 3: continue
            for k in range(2, len(spots) - STEPS[-1], 3):
                way = spots[k] - spots[k - 2]
                if np.hypot(*way) < 1: continue
                own = None
                if k > 12:
                    past = np.arange(2, k - STEPS[-1])
                    ways = spots[past] - spots[past - 2]
                    far = np.hypot(*(spots[past] - spots[k]).T)
                    same = (ways @ way > .7 * np.hypot(*ways.T) * np.hypot(*way)) & (far < OWN_NEAR) & (np.hypot(*ways.T) >= 1)
                    if same.any(): own = past[same][far[same].argmin()]
                rows.append((who, territory, kinds[w][1], *spots[k], *way, *us[k], kinds[w][2],
                             *np.concatenate([spots[k + s] for s in STEPS]),
                             *(np.concatenate([spots[own + s] for s in STEPS]) if own is not None else [np.nan] * 2 * len(STEPS)),
                             first + k))
    return np.array(rows, np.float32)


def key(territory, x, z, turn):
    return int(territory) * 64 + turn, int(x // CELL), int(z // CELL)


def turn_of(wx, wz):
    return int((math.atan2(wx, wz) / math.tau * 8 + .5) // 1) % 8


def learn(rows, rng):
    seen = collections.defaultdict(list)
    for i in rng.permutation(len(rows)):
        r = rows[i]
        spot = seen[key(r[1], r[3], r[4], turn_of(r[5], r[6]))]
        if len(spot) < MOST: spot.append(i)
    return {k: rows[v][:, 10:10 + 2 * len(STEPS)] - np.tile(rows[v][:, 3:5], len(STEPS)) for k, v in seen.items()}


def others(seen, r):
    """The ways others saw monsters go from here."""
    turn, found = turn_of(r[5], r[6]), []
    for dx in (0, -1, 1):
        for dz in (0, -1, 1):
            t, x, z = key(r[1], r[3], r[4], turn)
            if (hit := seen.get((t, x + dx, z + dz))) is not None: found.append(hit)
        if dx == 0 and sum(map(len, found)) >= MOST: break
    return np.concatenate(found) if found and sum(map(len, found)) >= FEWEST else None


def nearest(us, here, ways):
    """How close each of the ways comes in the seconds asked about."""
    ways = ways.reshape(len(ways), len(STEPS), 2)[:, :AT + 1] + here
    points = np.concatenate([np.broadcast_to(here, (len(ways), 1, 2)), ways], 1)
    between = np.concatenate([points[:, :-1] * (1 - f) + points[:, 1:] * f for f in (0, .5, 1)], 1)
    return np.hypot(between[..., 0] - us[0], between[..., 1] - us[1]).min(1)


def ask(args):
    rows, fold = args
    rng = np.random.default_rng(fold)
    seen = learn(rows[rows[:, 0] != fold], rng)
    test = rows[rows[:, 0] == fold]
    test = test[rng.permutation(len(test))[:60000]]
    out = []
    n = 2 * len(STEPS)
    for r in test:
        here, us, reach = r[3:5], r[7:9], REACH + r[9]
        true = (r[10:10 + n] - np.tile(here, len(STEPS)))[None]
        straight = np.concatenate([r[5:7] / 2 * s for s in STEPS])[None]
        own = None if np.isnan(r[10 + n]) else (r[10 + n:10 + 2 * n] - np.tile(here, len(STEPS)))[None]
        crowd = others(seen, r)
        def off(ways):
            if ways is None: return np.nan
            ends = ways[:, 2 * AT:2 * AT + 2]
            # The one with most others near it.
            best = ends[(np.hypot(*(ends[:, None] - ends[None]).transpose(2, 0, 1)) < 3).sum(1).argmax()]
            return float(np.hypot(*(best - true[0, 2 * AT:2 * AT + 2])))
        def comes(ways): return np.nan if ways is None else float((nearest(us, here, ways) < reach).mean())
        now = float(np.hypot(*(here - us))) - r[9]
        out.append((r[1], now, off(straight), off(own), off(crowd), comes(true), comes(straight), comes(own), comes(crowd), 0 if crowd is None else len(crowd)))
    return np.array(out)


def dungeon(territory):
    t = int(territory)
    return "Palace" if 561 <= t <= 607 else "Heaven" if 770 <= t <= 785 else "Orthos" if 1099 <= t <= 1108 else "Pilgrim"


def main():
    if "again" in sys.argv or not os.path.exists(ROWS):
        paths = [p for plugin in PLUGINS for p in glob.glob(f"{RECORDINGS}/{plugin}/*.zip")]
        with ProcessPoolExecutor(12) as pool: rows = walkers(np.concatenate([r for r in pool.map(rounds, paths) if len(r)]))
        with open(ROWS, "wb") as f: pickle.dump(rows, f, 4)
    else:
        with open(ROWS, "rb") as f: rows = pickle.load(f)
    print(f"{len(rows)} moments of walking monsters; by group {np.bincount(rows[:, 0].astype(int)).tolist()}")
    with ProcessPoolExecutor(5) as pool: folds = list(pool.map(ask, [(rows, f) for f in range(5)]))
    every = np.concatenate(folds)
    names = [dungeon(t) for t in every[:, 0]]
    names = np.array(names)
    print("\n8 seconds ahead, off by (median) and right within 4 y")
    for name in ("Palace", "Heaven", "Orthos", "Pilgrim", "all"):
        r = every if name == "all" else every[names == name]
        if not len(r): continue
        own, crowd = r[:, 3], r[:, 4]
        both = np.where(np.isnan(own), crowd, own)
        both = np.where(np.isnan(both), r[:, 2], both)
        text = [f"straight {np.median(r[:, 2]):.1f} y {np.mean(r[:, 2] < 4):.0%}"]
        for label, x in (("own round", own), ("others' rounds", crowd)):
            k = ~np.isnan(x)
            text.append(f"{label} known {k.mean():.0%}: {np.median(x[k]):.1f} y {np.mean(x[k] < 4):.0%}")
        text.append(f"all together {np.median(both):.1f} y {np.mean(both < 4):.0%}")
        print(f"{name:8}{len(r):7}  " + " | ".join(text))
    print("\nComes within reach in 8 s, from outside it, us standing still")
    out = every[every[:, 1] > REACH]
    came = out[:, 5] > 0
    print(f"{len(out)} asked, {came.mean():.0%} come")
    own, crowd = out[:, 7], out[:, 8]
    both = np.where(np.isnan(own), crowd, np.where(np.isnan(crowd), own, (own + crowd) / 2))
    both = np.where(np.isnan(both), out[:, 6], both)
    for label, x in (("straight on", out[:, 6]), ("others' rounds", np.where(np.isnan(crowd), out[:, 6], crowd)), ("all together", both)):
        for least in ((.5,) if label == "straight on" else (.2, .35, .5, .7)):
            said = x >= least
            print(f"  {label:15} from {least:.2f}: right {came[said].mean():.0%}, catches {said[came].mean():.0%}")
    known = ~np.isnan(crowd) & (out[:, 1] < 30)
    print(f"where others' rounds are known, within 30 y ({known.sum()}, {known.sum() / (out[:, 1] < 30).sum():.0%}):")
    for label, said in (("straight on", out[:, 6] >= .5), ("others' rounds from 0.20", crowd >= .2), ("from 0.35", crowd >= .35)):
        print(f"  {label:25} right {came[known & said].mean():.0%}, catches {said[known & came].mean():.0%}")


if __name__ == "__main__":
    main()
