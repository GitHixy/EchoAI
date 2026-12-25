"""Turns the fight recordings into examples for the risk model: a line per second of fight, what it looked like and what came next.

    python risk_data.py <out.npz>
"""
import collections, glob, json, math, os, pickle, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shared
import fight_recording
from archive_common import RECORDINGS

AHEAD = 10.0  # seconds looked ahead
LOW = 0.3     # HP that counts as danger
STEEL = 1100
ROLES = {**dict.fromkeys(("PLD", "WAR", "DRK", "GNB", "GLA", "MRD"), 0), **dict.fromkeys(("MNK", "DRG", "NIN", "SAM", "RPR", "VPR", "PGL", "LNC", "ROG"), 1),
         **dict.fromkeys(("BRD", "MCH", "DNC", "ARC"), 2), **dict.fromkeys(("BLM", "SMN", "RDM", "PCT", "THM", "ACN"), 3)}  # healers: 4
FEATURES = ["hp", "lost_3s", "lost_8s", "on_us", "their_hp", "seconds_in_fight", "casts_near", "idle_near", "floor_share", "orthos", "role", "max_hp",
            "statuses", "boss",
            "hit_3s", "hit_8s", "biggest_hit", "lowest", "lost_20s", "their_size", "killing", "next_cast", "close", "steel"]

HITS = slice(FEATURES.index("hit_3s"), FEATURES.index("biggest_hit") + 1)


def examples(events, floor, plugin, job, max_hp):
    """(features, monsters on us, actions being cast near us, our statuses, danger ahead) for each second we fight with more than LOW HP;
    then what each monster and each action did to us: {name id: [seconds on us, damage]}, {action: [hits, damage]}, damage as a share of max HP."""
    ours = [(e[0], e[3]) for e in events if e[1] == "hp" and e[2] == 0]
    if any(e[1] == "dead" and e[2] == 0 for e in events) and ours[-1][1] > 0:
        ours.append((next(e[0] for e in events if e[1] == "dead" and e[2] == 0), 0.0))
    times, values = np.array([t for t, _ in ours]), np.array([v for _, v in ours])
    names, size, where, hp = {}, {}, {}, collections.defaultdict(lambda: 1.0)
    on_us, casting, dead, statuses, enemies, hits = set(), {}, set(), set(), set(), collections.deque()
    fighting, since, at, out, lowest, biggest, their_past = False, 0.0, 0, [], 1.0, 0.0, {}
    by_monster, by_action = collections.defaultdict(lambda: [0, 0.0]), collections.defaultdict(lambda: [0, 0.0])

    def ours_at(t):
        i = np.searchsorted(times, t, side="right") - 1
        return values[i] if i >= 0 else 1.0

    second = 1.0
    end = events[-1][0]
    while second < end:
        while at < len(events) and events[at][0] <= second:
            e = events[at]
            at += 1
            kind, who = e[1], e[2]
            if kind == "move": where[who] = e[3:5]
            elif kind == "actor":
                names[who], size[who] = e[4], e[6] / max_hp
                if e[3] == 5: enemies.add(who)
            elif kind == "hp": hp[who] = e[3]
            elif kind == "on_us": (on_us.add if e[3] else on_us.discard)(who)
            elif kind == "cast" and who: casting[who] = (e[3], e[0] + e[4])
            elif kind == "cast_end": casting.pop(who, None)
            elif kind == "dead": dead.add(who); on_us.discard(who); casting.pop(who, None)
            elif kind == "status_on": statuses.add(e[3])
            elif kind == "status_off": statuses.discard(e[3])
            elif kind == "hit":
                share = min(e[4] / max_hp, 2.0)
                hits.append((e[0], share))
                biggest = max(biggest, share)
                if who in names:
                    by_monster[names[who]][1] += share
                    a = by_action[e[3]]
                    a[0] += 1
                    a[1] += share
            elif kind == "combat":
                if e[3] and not fighting: lowest, biggest, their_past = 1.0, 0.0, {}
                fighting = e[3]
                since = e[0]
        now = ours_at(second)
        while hits and hits[0][0] <= second - 8: hits.popleft()
        if fighting:
            lowest = min(lowest, now)
            for w in on_us:
                if w in names: by_monster[names[w]][0] += 1
            their_past[second] = {w: hp[w] * size.get(w, 0) for w in on_us}
        if fighting and now > LOW and 0 in where:
            near = [w for w in enemies - dead if w in where and math.dist(where[w], where[0]) < 20]
            ahead = values[(times > second) & (times <= second + AHEAD)]
            casts = [casting[w] for w in near if w in casting]
            theirs = sum(hp[w] * size.get(w, 0) for w in on_us)
            before = their_past.get(second - 8, {})
            killing = sum(max(0.0, v - (0 if w in dead else hp[w] * size.get(w, 0))) for w, v in before.items())
            out.append(([now, ours_at(second - 3) - now, ours_at(second - 8) - now, len(on_us), sum(hp[w] for w in on_us), second - since,
                         len(casts), sum(w not in on_us for w in near), floor / (100 if plugin == "autoorthos" else 200),
                         plugin == "autoorthos", ROLES.get(job, 4), max_hp / 1e5, len(statuses), floor % 10 == 0 or (plugin == "autoorthos" and floor == 99),
                         sum(s for t, s in hits if t > second - 3), sum(s for _, s in hits), biggest, lowest, ours_at(second - 20) - now, theirs, killing,
                         min((max(0.0, t - second) for _, t in casts), default=10.0), sum(math.dist(where[w], where[0]) < 8 for w in near),
                         STEEL in statuses],
                        tuple(names[w] for w in on_us if w in names), tuple(a for a, _ in casts), tuple(statuses), bool(len(ahead) and ahead.min() < LOW)))
        second += 1.0
    return out, dict(by_monster), dict(by_action)


def one_file(path):
    rows, lists, danger, who, floors, done, bad = [], [[], [], []], [], [], [], [], 0
    with zipfile.ZipFile(path) as z:
        for line in z.read("index.jsonl").splitlines():
            info = json.loads(line)
            try:
                data = z.read(f"{info['id']}.ddf")
                _, max_hp, events = fight_recording.read(data)
                found, by_monster, by_action = examples(events, info["floor"], info["plugin"], info["job"], max_hp)
            except (ValueError, IndexError, KeyError, StopIteration):
                bad += 1
                continue
            if data[3] == 1:  # the first format has no hits: unknown, not none
                for row in found: row[0][HITS] = [float("nan")] * 3
            else:
                done.append((info["install_id"], by_monster, by_action))
            for x, monsters, casts, statuses, y in found:
                rows.append(x); danger.append(y); who.append(info["install_id"]); floors.append((info["id"], info["plugin"], info["floor"]))
                for to, ids in zip(lists, (monsters, casts, statuses)): to.append(" ".join(map(str, ids)))
    return np.array(rows, dtype=np.float32).reshape(-1, len(FEATURES)), lists, danger, who, floors, done, bad


def main():
    files = sorted(glob.glob(os.path.join(RECORDINGS, "*", "*.zip")), key=os.path.getsize, reverse=True)
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(one_file, files))
    danger, who, floors = (sum((p[i] for p in parts), []) for i in (2, 3, 4))
    monsters, casts, statuses = (np.array(sum((p[1][i] for p in parts), [])) for i in range(3))
    np.savez_compressed(sys.argv[1], x=np.concatenate([p[0] for p in parts]), monsters=monsters, casts=casts, statuses=statuses, y=np.array(danger),
                        who=np.array(who), floor=np.array([f[0] for f in floors]), plugin=np.array([f[1] for f in floors]), level=np.array([f[2] for f in floors]), features=np.array(FEATURES))
    with open(sys.argv[1] + ".damage.pkl", "wb") as f:
        pickle.dump([d for p in parts for d in p[5]], f)
    print(f"{len(who)} seconds of fight from {len(set(floors))} floors and {len(set(who))} installations, {sum(danger)} before danger "
          f"({np.mean(danger):.1%}); {sum(p[6] for p in parts)} recordings unreadable")


if __name__ == "__main__":
    main()
