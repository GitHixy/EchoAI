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
BLASTS = {6275, 6284}  # Landmine and Detonator, the coffer that blows up: a fixed share of our HP, nothing in the fight tells of them
ROLES = {**dict.fromkeys(("PLD", "WAR", "DRK", "GNB", "GLA", "MRD"), 0), **dict.fromkeys(("MNK", "DRG", "NIN", "SAM", "RPR", "VPR", "PGL", "LNC", "ROG"), 1),
         **dict.fromkeys(("BRD", "MCH", "DNC", "ARC"), 2), **dict.fromkeys(("BLM", "SMN", "RDM", "PCT", "THM", "ACN"), 3)}  # healers: 4
FEATURES = ["hp", "lost_3s", "lost_8s", "on_us", "their_hp", "seconds_in_fight", "casts_near", "idle_near", "floor_share", "orthos", "role", "max_hp",
            "statuses", "boss",
            "hit_3s", "hit_8s", "biggest_hit", "lowest", "lost_20s", "their_size", "killing", "next_cast", "close", "steel"]

HITS = slice(FEATURES.index("hit_3s"), FEATURES.index("biggest_hit") + 1)


def blasts(events, times, values, max_hp):
    """When we fell under LOW to a blast, or to something that big with no hit recorded: no danger a fight could show."""
    hits, out = [(e[0], e[3], e[4] / max_hp) for e in events if e[1] == "hit"], set()
    for i in range(1, len(times)):
        if not values[i] < LOW <= values[i - 1]: continue
        near = [h for h in hits if times[i] - 1.5 <= h[0] <= times[i] + 1]
        if max(near, key=lambda h: h[2])[1] in BLASTS if near else values[i - 1] - values[i] >= .55: out.add(times[i])
    return out


def examples(events, floor, plugin, job, max_hp):
    """(features, monsters on us, actions being cast near us, our statuses, HP about to be lost) for each second we fight with more than LOW HP;
    A danger is told by how much we lose in the next AHEAD seconds; the seconds before a trap are left out.
    Then what each monster and each action did to us: {name id: [seconds on us, damage]}, {action: [hits, damage]}, damage as a share of max HP."""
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

    blown = blasts(events, times, values, max_hp)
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
            elif kind == "status_on" and not who: statuses.add(e[3])
            elif kind == "status_off" and not who: statuses.discard(e[3])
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
            window = (times > second) & (times <= second + AHEAD)
            ahead = values[window]
            under = times[window][ahead < LOW]
            if len(under) and under[0] in blown:
                second += 1.0
                continue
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
                        tuple(names[w] for w in on_us if w in names), tuple(a for a, _ in casts), tuple(statuses), now - min(ahead.min() if len(ahead) else now, now)))
        second += 1.0
    return out, dict(by_monster), dict(by_action)


def coded(values):
    """(each different value once, which one each row has): the rows repeat a few texts millions of times."""
    seen = {}
    rows = np.fromiter((seen.setdefault(v, len(seen)) for v in values), np.int32)
    return list(seen), rows


def merged(parts, as_list=False):
    """The files' coded columns as one."""
    seen, rows = {}, []
    for values, codes in parts:
        to = np.array([seen.setdefault(v, len(seen)) for v in values], np.int32)
        rows.append(to[codes] if len(codes) else codes)
    return list(seen) if as_list else np.array(list(seen)), np.concatenate(rows)


def one_file(path):
    rows, lists, danger, who, floors, done, bad = [np.empty((0, len(FEATURES)), np.float32)], [[], [], []], [], [], [], [], 0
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
            if found: rows.append(np.array([f[0] for f in found], np.float32))
            for _, monsters, casts, statuses, fall in found:
                danger.append(fall); who.append(info["install_id"]); floors.append((info["id"], info["plugin"], info["floor"]))
                for to, ids in zip(lists, (monsters, casts, statuses)): to.append(" ".join(map(str, ids)))
    return np.concatenate(rows), [coded(c) for c in lists], np.array(danger, np.float32), coded(who), coded(floors), done, bad


def main():
    files = sorted(glob.glob(os.path.join(RECORDINGS, "*", "*.zip")), key=os.path.getsize, reverse=True)
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(one_file, files))
    danger, (players, who), (floors, floor) = np.concatenate([p[2] for p in parts]), merged([p[3] for p in parts]), merged([p[4] for p in parts], as_list=True)
    x, texts = np.concatenate([p[0] for p in parts]), {}
    for i, name in enumerate(("monsters", "casts", "statuses")):
        texts[name], texts[name + "_row"] = merged([p[1][i] for p in parts])
    np.savez_compressed(sys.argv[1], x=x, **texts, lost=danger, y=x[:, 0] - danger < LOW, who=players[who], floor=np.array([f[0] for f in floors])[floor],
                        plugin=np.array([f[1] for f in floors])[floor], level=np.array([f[2] for f in floors])[floor], features=np.array(FEATURES))
    with open(sys.argv[1] + ".damage.pkl", "wb") as f:
        pickle.dump([d for p in parts for d in p[5]], f)
    print(f"{len(who)} seconds of fight from {len(floors)} floors and {len(players)} installations, {(x[:, 0] - danger < LOW).sum()} before danger "
          f"({np.mean(x[:, 0] - danger < LOW):.1%}); {sum(p[6] for p in parts)} recordings unreadable")


if __name__ == "__main__":
    main()
