"""When a warning is right, was there still something to do? python room_to_act.py <examples.npz>

Scores half of the players with a model trained on the other half, then looks at what each danger's first warning found: seconds left,
potion regen running, an item used lately.
"""
import collections, glob, json, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shared, fight_recording
from archive_common import RECORDINGS
from risk_model import rates, trees, with_strength

ITEM_RECAST, REGEN = 60, 30
d = np.load(sys.argv[1]); x, y, who, floor = d["x"], d["y"], d["who"], d["floor"]


def actions(args):
    path, wanted = args
    out = {}
    with zipfile.ZipFile(path) as z:
        for line in z.read("index.jsonl").splitlines():
            i = json.loads(line)
            if i["id"] not in wanted: continue
            data = z.read(f"{i['id']}.ddf")
            if data[3] == 1: continue
            ev = fight_recording.read(data)[2]
            out[i["id"]] = (i["plugin"], i["job"], i["floor"], [e[0] for e in ev if e[1] == "act" and e[3] == 2],
                            [(e[0], e[3]) for e in ev if e[1] == "hp" and e[2] == 0], [(e[0], e[3]) for e in ev if e[1] == "combat"], [e[0] for e in ev if e[1] == "dead" and e[2] == 0])
    return out


def main():
    half = np.isin(who, np.unique(who)[::2]); monsters = [m.split() for m in d["monsters"]]
    p = np.zeros(len(y))
    for tr, te in ((np.flatnonzero(half), np.flatnonzero(~half)), (np.flatnonzero(~half), np.flatnonzero(half))):
        xm = with_strength(x, y, monsters, who, tr, te); p[te] = trees().fit(xm[tr], y[tr]).predict_proba(xm[te])[:, 1]
    line = np.quantile(p, .99)
    # Seconds of each example: rebuilt from the time in the fight and the fights' starts.
    danger_floors = set(np.unique(floor[y | (p >= line)]).tolist())
    with ProcessPoolExecutor(6) as pool:
        acts = {k: v for part in pool.map(actions, [(f, danger_floors) for f in glob.glob(os.path.join(RECORDINGS, "*", "*.zip"))]) for k, v in part.items()}
    kinds, wrong, lead_all = collections.Counter(), collections.Counter(), []
    deaths, warned_deaths = 0, 0
    for f in np.unique(floor[y | (p >= line)]):
        if int(f) not in acts: continue
        plugin, job, n, items, hp, combat, dead = acts[int(f)]
        rows = order[np.arange(np.searchsorted(order_f, f), np.searchsorted(order_f, f, side="right"))]
        starts = [t for t, on in combat if on]
        fight = np.cumsum(np.r_[True, np.diff(x[rows, 5]) <= 0]) - 1
        if fight.max(initial=0) >= len(starts): continue
        sec = np.array([starts[k] for k in fight]) + x[rows, 5]
        a, yy = p[rows] >= line, y[rows]
        until = -99.0
        for s, r, al, bad in zip(sec, rows, a, yy):
            if not al or s < until: continue
            until = s + 10
            low = next((t for t, v in hp if t > s and t <= s + 10 and v < .3), None)
            last = max((t for t in items if t <= s), default=-999)
            used_after = any(s < t <= (low or s + 10) for t in items)
            state = "item used in the last 30 s" if s - last < REGEN else "item on its recast" if s - last < ITEM_RECAST else "one used right after" if used_after else "free, nothing used"
            if low is None: wrong[state] += 1
            else: kinds[state] += 1; lead_all.append(low - s)
        for t in dead:
            deaths += 1; warned_deaths += bool(((sec > t - 15) & (sec <= t) & a).any())
    total = sum(kinds.values()); lead = np.array(lead_all)
    print(f"{total} warnings that came true, {sum(wrong.values())} that didn't; seconds left: half have {np.median(lead):.1f} or more, {np.mean(lead >= 2):.0%} at least 2")
    for k in ("free, nothing used", "one used right after", "item used in the last 30 s", "item on its recast"): print(f"  {k:28} right {kinds[k]:4} ({kinds[k]/total:.0%})   wrong {wrong[k]:5}")
    print(f"deaths {deaths}, warned in the last 15 s {warned_deaths}")


order = np.argsort(floor, kind="stable"); order_f = floor[order]
if __name__ == "__main__": main()
