"""A walking monster is about to come within reach in a fight: does moving off keep it out of it?

    python patrol_moves.py

One or two monsters on us, a third walking and 8 s or less from our reach if it goes straight on. Compared: those who were 6 y or more
farther from its line 6 s later, and those who hadn't moved 3 y. Did it join within 20 s? By role, and by how far it was.
"""
import collections, glob, math
from concurrent.futures import ProcessPoolExecutor
from reading import PLUGINS, RECORDINGS, ROLES, recordings

REACH = 10.5


def at(track, t):
    lo, hi = 0, len(track)
    while lo < hi:
        mid = (lo + hi) // 2
        if track[mid][0] <= t: lo = mid + 1
        else: hi = mid
    return track[lo - 1][1:] if lo else None


def off_line(p, a, v, seconds):
    pace = v[0] ** 2 + v[1] ** 2
    f = min(max(((p[0] - a[0]) * v[0] + (p[1] - a[1]) * v[1]) / pace, 0), seconds)
    return math.hypot(p[0] - a[0] - v[0] * f, p[1] - a[1] - v[1] * f)


def asked(path):
    out = collections.Counter()
    for info, _, _, events in recordings(path):
        if info["floor"] % 10 == 0: continue
        role = ROLES.get(info["job"], "?") if isinstance(ROLES, dict) else info["job"]
        tracks, kinds, first, dead, changes = collections.defaultdict(list), {}, {}, {}, []
        for e in events:
            if e[1] == "actor": kinds[e[2]] = (e[3], e[7])
            elif e[1] == "move": tracks[e[2]].append((e[0], e[3], e[4]))
            elif e[1] == "on_us":
                if e[3]: first.setdefault(e[2], e[0])
                changes.append((e[0], e[2], e[3]))
            elif e[1] == "dead":
                dead.setdefault(e[2], e[0]); changes.append((e[0], e[2], False))
        changes.sort(key=lambda c: c[0])
        end, told, on, i = events[-1][0], set(), set(), 0
        for t in range(3, int(end) - 20):
            while i < len(changes) and changes[i][0] <= t:
                (on.add if changes[i][2] else on.discard)(changes[i][1]); i += 1
            if not 1 <= len(on) <= 2: continue
            us = at(tracks[0], t)
            if not us: continue
            for w, (kind, box) in kinds.items():
                if kind != 5 or w in told or w in on or first.get(w, 1e9) <= t or dead.get(w, 1e9) <= t: continue
                a, b = at(tracks[w], t - 2), at(tracks[w], t)
                if not a or not b: continue
                v = ((b[0] - a[0]) / 2, (b[1] - a[1]) / 2)
                if not .5 <= math.hypot(*v) <= 3.2: continue
                now = math.dist(b, us) - box
                if now <= REACH or off_line(us, b, v, 8) - box > REACH: continue
                told.add(w)
                later = at(tracks[0], t + 6)
                gained = off_line(later, b, v, 14) - off_line(us, b, v, 14)
                moved = math.dist(later, us)
                what = "went off" if gained >= 6 else "stayed" if moved < 3 else "went nearer" if gained <= -3 else "other"
                joined = first.get(w, 1e9) <= t + 20
                out[role, "under 16 y" if now < 16 else "16 y or more", what, "asked"] += 1
                out[role, "under 16 y" if now < 16 else "16 y or more", what, "joined"] += joined
    return out


def main():
    total = collections.Counter()
    with ProcessPoolExecutor(12) as pool:
        for c in pool.map(asked, [p for plugin in PLUGINS for p in glob.glob(f"{RECORDINGS}/{plugin}/*.zip")]): total.update(c)
    for role in sorted({k[0] for k in total}, key=str):
        for far in ("under 16 y", "16 y or more"):
            print(f"{role!s:8}{far:14}", " | ".join(
                f"{what}: {total[role, far, what, 'joined'] / n:.0%} of {n}" for what in ("went off", "other", "stayed", "went nearer") if (n := total[role, far, what, "asked"])))


if __name__ == "__main__":
    main()
