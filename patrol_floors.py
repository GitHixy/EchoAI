"""How often a fight with one or two on us sees a patrol arriving, per floor and role: how much the watch will have to do.

    python patrol_floors.py
"""
import collections, glob
from concurrent.futures import ProcessPoolExecutor
from reading import PLUGINS, RECORDINGS, ROLES, recordings
from patrol_moves import asked


def floors(path):
    return collections.Counter(ROLES.get(i["job"], "?") for i, _, _, _ in recordings(path) if i["floor"] % 10)


def main():
    paths = [p for plugin in PLUGINS for p in glob.glob(f"{RECORDINGS}/{plugin}/*.zip")]
    many, seen = collections.Counter(), collections.Counter()
    with ProcessPoolExecutor(12) as pool:
        for c in pool.map(floors, paths): many.update(c)
        for c in pool.map(asked, paths):
            for (role, _, _, what), n in c.items():
                if what == "asked": seen[role] += n
    for role, n in many.items(): print(role, n, "floors,", f"{seen[role] / n:.2f} arriving a floor")


if __name__ == "__main__":
    main()
