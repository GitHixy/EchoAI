"""Turns the fight recordings into one line per fight: how it began, and how low HP went.

    python pull_data.py <out.npz>

Boss floors are left out: there's nothing to choose there.
"""
import collections, glob, json, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shared
import fight_recording
from archive_common import RECORDINGS
from risk_data import ROLES

BEGINS = 6.0  # seconds in which monsters still count as pulled together
STATUSES = {"steel": 1100, "strength": 687, "amnesia": 1092, "item_penalty": 1094}
PLUGINS = ("autopalace", "autoorthos", "autoheaven")
FEATURES = ["hp", "pulled", "floor", "plugin", "role", "max_hp", "since_last_fight", "seconds_on_floor", "potion_regen", *STATUSES]


def fights(events, info, max_hp):
    names = {e[2]: e[5] for e in events if e[1] == "actor"}
    hp = [(0.0, 1.0)] + [(e[0], e[3]) for e in events if e[1] == "hp" and e[2] == 0]
    died = next((e[0] for e in events if e[1] == "dead" and e[2] == 0), None)
    held, spans = {}, collections.defaultdict(list)
    for e in events:
        if e[1] == "status_on" and e[2] == 0: held.setdefault(e[3], e[0])
        elif e[1] == "status_off" and e[2] == 0 and e[3] in held: spans[e[3]].append((held.pop(e[3]), e[0]))
    for s, t in held.items(): spans[s].append((t, float("inf")))
    on = lambda s, t: any(a <= t < b for a, b in spans[s])
    began, last, out = None, 0.0, []
    for e in events:
        if e[1] != "combat" and e[1] != "end": continue
        if e[1] == "combat" and e[3]:
            began = began if began is not None else e[0]
            continue
        if began is None: continue
        t, end = began, e[0]
        began = None
        first = {x[2] for x in events if x[1] == "on_us" and x[3] and t - 1 <= x[0] <= t + BEGINS}
        ever = {x[2] for x in events if x[1] == "on_us" and x[3] and t - 1 <= x[0] <= end}
        if first and end - t >= 3:
            low = min([v for s, v in hp if t < s <= end] or [1.0])
            if died is not None and t < died <= end + 1: low = 0.0
            start = [v for s, v in hp if s <= t][-1]
            out.append(([start, len(first), info["floor"], PLUGINS.index(info["plugin"]), ROLES.get(info["job"], 4), max_hp / 1e4,
                         min(t - last, 120), t, on(648, t), *(on(s, t + BEGINS) for s in STATUSES.values())],
                        " ".join(str(names.get(w, 0)) for w in first), low, end - t, len(ever)))
        last = end
    return out


def one_file(path):
    out = []
    with zipfile.ZipFile(path) as z:
        for line in z.read("index.jsonl").splitlines():
            info = json.loads(line)
            if info["floor"] % 10 == 0 or (info["plugin"] == "autoorthos" and info["floor"] == 99): continue
            try:
                _, max_hp, events = fight_recording.read(z.read(f"{info['id']}.ddf"))
                out += [(*f, info["install_id"], info["id"]) for f in fights(events, info, max_hp)]
            except (ValueError, IndexError, KeyError):
                continue
    return out


def main():
    with ProcessPoolExecutor(4) as pool:
        rows = sum(pool.map(one_file, glob.glob(os.path.join(RECORDINGS, "*", "*.zip"))), [])
    x, monsters, low, seconds, ever, who, floor = zip(*rows)
    np.savez_compressed(sys.argv[1], x=np.array(x, dtype=np.float32), monsters=np.array(monsters), low=np.array(low), seconds=np.array(seconds),
                        ever=np.array(ever), who=np.array(who), recording=np.array(floor), features=np.array(FEATURES))
    print(f"{len(rows)} fights from {len(set(floor))} floors and {len(set(who))} installations; HP under 30% in {np.mean(np.array(low) < .3):.1%}, "
          f"deaths {sum(v == 0 for v in low)}")


if __name__ == "__main__":
    main()
