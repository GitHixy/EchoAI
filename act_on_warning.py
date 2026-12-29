"""When EchoAI warns, is something ready that isn't being used, and do those who press it then fall less? python act_on_warning.py <examples.npz>

Every player judged by a model that never saw them. The first warning of each ten seconds counts. Pressed: within 2 s of it. Compared at the same risk, since what's pressed more is pressed when it's worse.
"""
import collections, glob, json, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shared, fight_recording
from learn_choices import folds
from reading import BIG, DEFENSIVES, RAMPART, RECORDINGS, SHORT
from risk_model import trees, with_strength

WAIT = {RAMPART: 90, BIG: 120, SHORT: 25}


def presses(args):
    path, wanted = args
    out = {}
    with zipfile.ZipFile(path) as z:
        for line in z.read("index.jsonl").splitlines():
            i = json.loads(line)
            if i["id"] not in wanted: continue
            data = z.read(f"{i['id']}.ddf")
            if data[3] == 1: continue
            ev = fight_recording.read(data)[2]
            up = collections.defaultdict(list)
            for e in ev:
                if e[1] == "status_on" and e[2] == 0 and e[3] in DEFENSIVES: up[DEFENSIVES[e[3]][0]].append(e[0])
                elif e[1] == "act" and e[3] == 2: up["item"].append(e[0])
            out[i["id"]] = (i["plugin"], dict(up), [e[0] for e in ev if e[1] == "combat" and e[3]], [(e[0], e[3]) for e in ev if e[1] == "hp" and e[2] == 0], [e[0] for e in ev if e[1] == "dead" and e[2] == 0])
    return out


def main():
    d = np.load(sys.argv[1]); x, y, who, floor = d["x"], d["y"], d["who"], d["floor"]
    monsters, group, p = shared.lists_of(d, "monsters"), folds(who), np.zeros(len(y))
    for g in range(3):  # three of the five groups: enough, and the slow part
        tr, te = np.flatnonzero(group != g), np.flatnonzero(group == g)
        xm = with_strength(x, y, monsters, who, tr, te); p[te] = trees().fit(xm[tr], y[tr]).predict_proba(xm[te])[:, 1]
    judged = group < 3; line = np.quantile(p[judged], .99); floors = set(np.unique(floor[judged & (p >= line)]).tolist())
    with ProcessPoolExecutor(4) as pool: acts = {k: v for part in pool.map(presses, [(f, floors) for f in glob.glob(os.path.join(RECORDINGS, "*", "*.zip"))]) for k, v in part.items()}
    order = np.argsort(floor, kind="stable"); of = floor[order]; warnings = []
    for f in floors:
        if int(f) not in acts: continue
        plugin, up, starts, hp, dead = acts[int(f)]
        rows = order[np.searchsorted(of, f):np.searchsorted(of, f, side="right")]
        fight = np.cumsum(np.r_[True, np.diff(x[rows, 5]) <= 0]) - 1
        if fight.max(initial=0) >= len(starts): continue
        until = -99.0
        for k, r in zip(fight, rows):
            s = starts[k] + x[r, 5]
            if p[r] < line or s < until: continue
            until = s + 10
            low = next((t for t, v in hp if s < t <= s + 10 and v < .3), None)
            row = {"plugin": plugin, "risk": p[r], "hp": x[r, 0], "role": int(x[r, 10]), "fell": low is not None, "lead": (low or s) - s, "died": any(s < t <= s + 15 for t in dead)}
            for b, wait in {**WAIT, "item": 60}.items():
                t = np.array(up.get(b, []) or [-999.0]); before = t[t <= s]
                row[b] = "on or spent" if len(before) and s - before.max() < wait else "pressed" if ((t > s) & (t <= s + 2)).any() else "left"
            warnings.append(row)
    print(f"{len(warnings)} warnings from {line:.1%} on, {np.mean([w['fell'] for w in warnings]):.0%} right; {len({w for w in who[judged]})} players")
    names = {RAMPART: "Rampart", BIG: "the big one", SHORT: "the short one", "item": "a potion"}
    for b, name in names.items():
        some = [w for w in warnings if (b == "item" or w["role"] == 0)]
        c = collections.Counter(w[b] for w in some); print(f"{name}: of {len(some)}, {dict(c)}")
        ready = [w for w in some if w[b] != "on or spent"]
        if len(ready) < 40: continue
        edges = np.quantile([w["risk"] for w in ready], [0, .25, .5, .75, 1]); gain = []
        for lo, hi in zip(edges, edges[1:]):
            s = [w for w in ready if lo <= w["risk"] <= hi]; a, z = ([w["fell"] for w in s if w[b] == k] for k in ("pressed", "left"))
            if len(a) >= 5 and len(z) >= 5: gain.append((np.mean(a), np.mean(z), len(s)))
            print(f"    risk {lo:.0%}-{hi:.0%}: pressed {np.mean(a) if a else float('nan'):.0%} fell ({len(a)}), left {np.mean(z) if z else float('nan'):.0%} ({len(z)})")
        if gain: n = sum(g[2] for g in gain); print(f"    at the same risk: pressed {sum(g[0] * g[2] for g in gain) / n:.0%} fell, left {sum(g[1] * g[2] for g in gain) / n:.0%}")
        print(f"    deaths within 15 s with it ready and left: {sum(w['died'] for w in ready if w[b] == 'left')} of {sum(w['died'] for w in some)}")
    print("seconds from the warning to the fall:", np.round(np.quantile([w["lead"] for w in warnings if w["fell"]], [.25, .5, .75]), 1), "; HP then:", np.round(np.quantile([w["hp"] for w in warnings], [.25, .5, .75]), 2))


if __name__ == "__main__": main()
