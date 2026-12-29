"""Every fight as a decision: what was known when it began, how many monsters were taken, and what came of it until the next one.

    python decisions.py          (writes E:/Deep Dungeon Data/training/decisions.pkl)

One dictionary per fight, boss floors left out, in order within each floor. Each kind's usual damage comes from the training players only.
"""
import collections, glob, os, pickle
from concurrent.futures import ProcessPoolExecutor
from reading import BIG, DATA, DEFENSIVES, PLUGINS, RAMPART, RECORDINGS, ROLES, held_out, recordings

TOGETHER = 3.0  # seconds in which monsters still count as taken together
WAIT = {RAMPART: 90, BIG: 120}


def one_file(args):
    plugin, path = args
    out, much = [], collections.defaultdict(lambda: [0.0, 0.0])
    for info, _, max_hp, events in recordings(path):
        if info["floor"] % 10 == 0: continue
        held, tank = held_out(info["install_id"]), ROLES.get(info["job"]) == 0
        kind, most, share, pos, on = {}, {}, {}, {}, {}
        us, hp, now, ended, pressed, drunk, floor = None, 1.0, None, 0.0, {}, -999.0, []
        potions = 0
        for e in events:
            t, what, who = e[0], e[1], e[2]
            if what == "actor" and e[3] == 5: kind[who], most[who] = str(e[4]), e[6]; share.setdefault(who, 1.0)
            elif what == "move":
                if who == 0: us = e[3:5]
                else: pos[who] = e[3:5]
            elif what == "hp":
                if who == 0:
                    hp = e[3]
                    if now: now["low"] = min(now["low"], hp)
                elif who in share: share[who] = e[3]
            elif what == "status_on" and who == 0 and e[3] in DEFENSIVES: pressed[DEFENSIVES[e[3]][0]] = t
            elif what == "act" and e[3] == 2:
                drunk = t; potions += 1
                if floor: floor[-1]["potions"] += 1
            elif what == "hit" and who in kind and not held:
                for key in ((kind[who], tank), (kind[who], None), (None, tank)): much[key][0] += e[4] / max_hp
            elif what == "on_us" and e[3] and who in kind and who not in on:
                if now is None:
                    near = sorted(((pos[m][0] - us[0]) ** 2 + (pos[m][1] - us[1]) ** 2) ** .5 for m in kind if m != who and m in pos and share[m] > 0) if us else []
                    now = {"plugin": plugin, "who": info["install_id"], "held": held, "job": info["job"], "role": ROLES.get(info["job"], 9), "floor": info["floor"], "run": info["id"], "t": t, "hp": hp, "low": hp, "died": False,
                           "since": t - ended, "rampart": max(0, WAIT[RAMPART] - t + pressed.get(RAMPART, -999)), "big": max(0, WAIT[BIG] - t + pressed.get(BIG, -999)), "drunk": min(t - drunk, 120),
                           "near": [sum(d < r for d in near) for r in (8, 15, 25)], "took": [], "later": 0, "kills": 0, "potions": 0, "max_hp": max_hp}
                    floor.append(now)
                (now["took"].append((kind[who], most[who])) if t - now["t"] <= TOGETHER else now.__setitem__("later", now["later"] + 1))
                on[who] = t
            elif what in ("on_us", "dead") and who in on:
                if what == "dead": now["kills"] += 1; share[who] = 0
                if not held:
                    for key in ((kind[who], tank), (kind[who], None), (None, tank)): much[key][1] += t - on[who]
                on.pop(who)
                if not on: now["secs"] = t - now["t"]; ended, last, now = t, now, None
            elif what == "dead" and who in share: share[who] = 0
            elif what == "end":
                if floor and e[3] and (now or t - ended < 5): floor[-1]["died"], floor[-1]["low"] = True, 0.0
                if now: now["secs"] = t - now["t"]
                on.clear(); now = None
            last_t = t
        for f, after in zip(floor, floor[1:] + [None]):
            f["until"] = (after["t"] if after else last_t) - f["t"]  # rest and road to the next one included
            f["last"] = after is None
            f.setdefault("secs", f["until"])
        out += floor
    return out, {k: v for k, v in much.items()}


def main():
    jobs = [(p, f) for p in PLUGINS for f in glob.glob(os.path.join(RECORDINGS, p, "*.zip"))]
    fights, much = [], collections.defaultdict(lambda: [0.0, 0.0])
    with ProcessPoolExecutor(4) as pool:
        for some, m in pool.map(one_file, jobs):
            fights += some
            for k, (d, s) in m.items(): much[k][0] += d; much[k][1] += s
    usual = {k: d / s for k, (d, s) in much.items() if s > 60}
    with open(os.path.join(DATA, "decisions.pkl"), "wb") as f: pickle.dump({"fights": fights, "usual": usual}, f)
    for p in PLUGINS:
        some = [f for f in fights if f["plugin"] == p]
        print(f"{p}: {len(some)} fights, {len({f['who'] for f in some})} players, {sum(f['died'] for f in some)} deaths, {sum(f['low'] < .5 for f in some)} under half HP; taken together {sorted(collections.Counter(min(len(f['took']), 4) for f in some).items())}")


if __name__ == "__main__": main()
