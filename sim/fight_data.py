"""The real fights, cut into what the simulator needs. Run from the folder above.

    python sim/fight_data.py <fights.pkl>

One dictionary per fight outside boss floors: who joined, when and with how much HP, how long each lived, how our HP went. And
its pieces of STEP seconds: the damage each monster did to us, what we did to them, what healed us. Damage to us is a share of our max HP.
"""
import collections, glob, json, os, pickle, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import shared
import fight_recording
from archive_common import RECORDINGS
from risk_data import ROLES

STEP = 3.0
# Status: (which button, how much of a hit it lets through). Measured hit by hit on the recordings: the same monster's same attack with
# only that status more. The buttons are what a tank decides with: Rampart, the big one, the short one.
RAMPART, BIG, SHORT = 0, 1, 2
DEFENSIVES = {1191: (RAMPART, .8), 89: (BIG, .7), 3832: (BIG, .6), 74: (BIG, .7), 3829: (BIG, .6), 747: (BIG, .7), 3835: (BIG, .6), 1834: (BIG, .7),
              3838: (BIG, .6), 735: (SHORT, .9), 2678: (SHORT, .9), 1856: (SHORT, .85), 2674: (SHORT, .85)}
COOLDOWN = (90, 120, 25)
BOSS_EVERY = 10


def series(events, who):
    points = [(e[0], e[3]) for e in events if e[1] == "hp" and e[2] == who]
    return np.array([t for t, _ in points]), np.array([v for _, v in points])


def at(line, t, before):
    """The value a series had at each time."""
    times, values = line
    if not len(times):
        return np.full(np.shape(t), before)
    i = np.searchsorted(times, t, side="right") - 1
    return np.where(i >= 0, values[np.maximum(i, 0)], before)


def defensives(events):
    """[(button, from, to, what gets through)] in the order they were pressed."""
    out, up = [], {}
    for e in events:
        if e[1] == "status_on" and e[2] == 0 and e[3] in DEFENSIVES and e[3] not in up: up[e[3]] = e[0]
        elif (e[1] == "status_off" and e[2] == 0 and e[3] in up) or e[1] == "end":
            for s in [e[3]] if e[1] != "end" else list(up): out.append((DEFENSIVES[s][0], up.pop(s), e[0], DEFENSIVES[s][1]))
    return sorted(out, key=lambda d: d[1])


def fights(events, info, max_hp):
    size = {e[2]: (e[4], e[6]) for e in events if e[1] == "actor"}
    ours = series(events, 0)
    died = {e[2]: e[0] for e in events if e[1] == "dead"}
    on, after_us = {}, collections.defaultdict(list)
    for e in events:
        if e[1] == "on_us":
            if e[3]: on.setdefault(e[2], e[0])
            elif e[2] in on: after_us[e[2]].append((on.pop(e[2]), e[0]))
    for who, t in on.items(): after_us[who].append((t, float("inf")))
    hits = [(e[0], e[2], e[4] / max_hp) for e in events if e[1] == "hit"]
    drinks = [e[0] for e in events if e[1] == "act" and e[3] == 2]
    guards = defensives(events)
    lines, began = {}, None
    for e in events:
        if e[1] not in ("combat", "end"): continue
        if e[1] == "combat" and e[3]:
            began = e[0] if began is None else began
            continue
        if began is None: continue
        start, end, began = began, e[0], None
        in_it = {w: [(max(a, start), min(b, end)) for a, b in spans if a < end and b > start - 1] for w, spans in after_us.items()}
        in_it = {w: s for w, s in in_it.items() if s and size.get(w, (0, 0))[1] > 0}
        if not in_it or end - start < 3: continue
        for w in in_it:
            if w not in lines: lines[w] = series(events, w)
        edges = np.append(np.arange(start, end - .1, STEP), end)
        hp = at(ours, edges, 1.0)
        taken = {w: np.zeros(len(edges) - 1) for w in (0, *in_it)}
        bare = {w: np.zeros(len(edges) - 1) for w in taken}  # what it would have been with no defensive up
        for t, w, share in hits:
            i = np.searchsorted(edges, t, side="right") - 1
            if not 0 <= i < len(edges) - 1: continue
            w = w if w in taken else 0
            taken[w][i] += share
            bare[w][i] += share / np.prod([p for _, a, b, p in guards if a <= t <= b])
        # How much of the step it was on us, or of the part of it that it lived.
        there = {w: np.array([sum(max(0, min(b, y) - max(a, x)) for a, b in spans) / max(min(y, died.get(w, y)) - x, .1) for x, y in zip(edges[:-1], edges[1:])])
                 for w, spans in in_it.items()}
        done = {w: np.maximum(0, -np.diff(at(lines[w], edges, 1.0))) * size[w][1] for w in in_it}
        total = sum(taken.values())
        inside = (ours[0] > start) & (ours[0] <= end) if len(ours[0]) else []
        low = min([float(v) for v in ours[1][inside]] + [float(hp[0])]) if len(ours[0]) else 1.0
        lowest = np.array([min([a, b, *(ours[1][(ours[0] > x) & (ours[0] <= y)])]) for a, b, x, y in zip(hp[:-1], hp[1:], edges[:-1], edges[1:])]) if len(ours[0]) else hp[1:]
        dead = 0 in died and start < died[0] <= end + 1
        yield {
            "plugin": info["plugin"], "floor": info["floor"], "job": info["job"], "role": ROLES.get(info["job"], 4), "who": info["install_id"],
            "recording": info["id"], "played_at": info["played_at"], "max_hp": max_hp, "seconds": end - start, "start_hp": float(hp[0]),
            "low": 0.0 if dead else low, "died": dead, "ended": e[1] != "end",
            "monsters": [{"name": size[w][0], "max_hp": size[w][1], "joined": max(0.0, spans[0][0] - start), "hp": float(at(lines[w], spans[0][0], 1.0)),
                          "killed": died[w] - start if w in died and died[w] <= end + 1 else None, "taken": taken[w], "bare": bare[w], "there": there[w], "done": done[w]}
                         for w, spans in in_it.items()],
            "other": taken[0], "healed": np.diff(hp) + total, "hp": hp, "lowest": lowest, "widths": np.diff(edges), "drank": np.histogram(drinks, edges)[0],
            "last_drink": max([t - start for t in drinks if t < start], default=-600.0),
            "guards": [(b, x - start, y - start, p) for b, x, y, p in guards if y > start - max(COOLDOWN) and x < end],
        }


def one_file(path):
    out = []
    with zipfile.ZipFile(path) as z:
        for line in z.read("index.jsonl").splitlines():
            info = json.loads(line)
            if info["floor"] % BOSS_EVERY == 0 or (info["plugin"] == "autoorthos" and info["floor"] == 99): continue
            data = z.read(f"{info['id']}.ddf")
            if data[3] < 2: continue  # no hits in those
            try:
                _, max_hp, events = fight_recording.read(data)
                out += fights(events, info, max_hp)
            except (ValueError, IndexError, KeyError):
                continue
    return out


def main():
    with ProcessPoolExecutor(6) as pool:
        rows = sum(pool.map(one_file, glob.glob(os.path.join(RECORDINGS, "*", "*.zip"))), [])
    with open(sys.argv[1], "wb") as f:
        pickle.dump(rows, f)
    print(f"{len(rows)} fights, {len({r['who'] for r in rows})} installations, {np.mean([r['died'] for r in rows]):.2%} deaths, "
          f"HP under 30% in {np.mean([r['low'] < .3 for r in rows]):.1%}, median {np.median([r['seconds'] for r in rows]):.0f} s, "
          f"{np.mean([len(r['monsters']) for r in rows]):.1f} monsters")
    killed = [m['killed'] is not None for r in rows for m in r['monsters']]
    done = sum(m['done'].sum() for r in rows for m in r['monsters']) / sum(m['max_hp'] * m['hp'] for r in rows for m in r['monsters'])
    print(f"monsters killed {np.mean(killed):.0%}, their HP accounted for {done:.0%}; hits from a monster in the fight "
          f"{1 - sum(r['other'].sum() for r in rows) / sum(r['other'].sum() + sum(m['taken'].sum() for m in r['monsters']) for r in rows):.0%}")


if __name__ == "__main__":
    main()
