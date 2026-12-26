"""Plays a fight again from its first second: which monsters, when each joins, our HP, and dice made of real pieces of other fights.

Every STEP seconds the simulator draws, from what was recorded in the same circumstances: how much each monster takes from us, how much
damage we do and to whom, how much we get back. Nothing is drawn from a formula, so rare big hits come as often as they really do.
Our damage is counted in shares of our own max HP, which grows with the level as the damage does.
What it doesn't know yet: positions, which skills are ready, potions apart from the rest of the healing.
"""
import collections
import numpy as np
from fight_data import STEP

ENOUGH = 60      # pieces of a kind before it's trusted over the wider one
CAP = 4000       # pieces kept of each kind
HP_BANDS = (.35, .6, .85)
AGES = (1, 2, 3, 5, 8, 14)  # steps into the fight


def several(n): return min(int(n), 4)
def bracket(f): return f["floor"] // 10


class Pool:
    """Pieces by circumstances, narrow to wide. A draw takes the narrow ones as far as there are enough of them."""
    def __init__(self): self.kinds = collections.defaultdict(list)

    def add(self, keys, piece):
        for k in keys: self.kinds[k].append(piece)

    def close(self, rng):
        self.kinds = {k: np.array(v if len(v) <= CAP else [v[i] for i in rng.choice(len(v), CAP, replace=False)], dtype=np.float32) for k, v in self.kinds.items()}

    def draw(self, keys, n, rng):
        out = None
        for k in reversed(keys):
            have = self.kinds.get(k)
            if have is None: continue
            got = have[rng.integers(len(have), size=n)]
            if out is None: out = got
            else:
                mine = rng.random(n) < len(have) / (len(have) + ENOUGH)
                out = np.where(mine[:, None], got, out)
        return out

    def mean(self, keys):
        value = None
        for k in reversed(keys):
            have = self.kinds.get(k)
            if have is None: continue
            m, w = float(have[:, 0].mean()), len(have) / (len(have) + ENOUGH)
            value = m if value is None else w * m + (1 - w) * value
        return value or 0.0


def hit_keys(f, name, age):
    tank, age = f["role"] == 0, min(age, 2)
    return [("m", name, tank, age, f["plugin"], bracket(f)), ("b", f["plugin"], bracket(f), tank, age), ("p", f["plugin"], tank, age), ("a", age)]


def kill_keys(f, n, step):
    """How long the fight has lasted counts: a strong player's are over by then, and what's left is the slower ones."""
    n, age = several(n), int(np.searchsorted(AGES, step, side="right"))
    return [("j", f["plugin"], bracket(f), f["job"], n, age), ("r", f["plugin"], bracket(f), f["role"], n, age), ("p", f["plugin"], f["role"], n, age), ("a", n, age), ("w",)]


def heal_keys(f, hp, n):
    band, n = int(np.searchsorted(HP_BANDS, hp)), several(n)
    return [("j", f["plugin"], bracket(f), f["job"], band, n), ("r", f["plugin"], f["role"], band, n), ("a", f["role"], band, n), ("w", band)]


def blows(f):
    """(monster, step, how many steps it has been on us) where it was on us, alive, for a whole step."""
    for i in np.flatnonzero(f["widths"] > STEP - .05):
        for m in f["monsters"]:
            if m["there"][i] > .95 and (m["killed"] is None or m["killed"] >= (i + 1) * STEP):
                yield m, i, i - int(m["joined"] // STEP)


def efforts(f):
    """(step, monsters, seconds, damage done, share of it on one) for each step with all of them on us, up to the last death: the steps that
    kill hold the hardest blows, without them every fight would last longer than it does."""
    for i, width in enumerate(f["widths"]):
        here = [m for m in f["monsters"] if m["there"][i] > .95 and (m["killed"] is None or m["killed"] > i * STEP)]
        if not here or len(here) != sum(m["there"][i] > 0 or m["done"][i] > 0 for m in f["monsters"]): continue
        lasted = min(width, max(width if m["killed"] is None else m["killed"] - i * STEP for m in here))
        if lasted < 1: continue
        done = [m["done"][i] for m in here]
        yield i, len(here), lasted, sum(done), max(done) / sum(done) if sum(done) > 0 else 1.0


class Simulator:
    def __init__(self, fights, seed=0):
        self.rng = np.random.default_rng(seed)
        self.hit, self.kill, self.heal = Pool(), Pool(), Pool()
        low = []
        for f in fights:
            for m, i, age in blows(f): self.hit.add(hit_keys(f, m["name"], age), (m["taken"][i],))
            for i, n, lasted, done, first in efforts(f): self.kill.add(kill_keys(f, n, i), (done * STEP / lasted / f["max_hp"], first))
            for i in np.flatnonzero(f["widths"] > STEP - .05):
                if f["hp"][i] >= .97: continue  # at full HP what we'd have got back can't be seen
                healed = max(0.0, f["healed"][i])
                self.heal.add(heal_keys(f, f["hp"][i], max(1, sum(m["there"][i] > .95 for m in f["monsters"]))), (healed,))
                hurt = f["hp"][i] - f["hp"][i + 1] + f["healed"][i]
                if hurt > 0: low.append((hurt, healed, f["hp"][i] - f["lowest"][i]))
        for p in (self.hit, self.kill, self.heal): p.close(self.rng)
        # How much of the healing of a step comes in time to soften its lowest point.
        hurt, healed, dip = np.array(low).T
        grid = np.linspace(0, 1, 21)
        self.in_time = grid[np.argmin([abs(np.mean(np.maximum(0, hurt - c * healed) - dip)) for c in grid])]

    def expected(self, f):
        """(damage taken, on average), (damage done, on average) in this fight's own steps: the player's strength is read from them."""
        hits, work = list(blows(f)), list(efforts(f))
        return (sum(m["taken"][i] for m, i, _ in hits), sum(self.hit.mean(hit_keys(f, m["name"], age)) for m, i, age in hits)), \
               (sum(w[3] for w in work), sum(self.kill.mean(kill_keys(f, n, i)) * lasted / STEP * f["max_hp"] for i, n, lasted, _, _ in work))

    def play(self, f, times=60, strength=1.0, frailty=1.0, limit=600):
        """(seconds, lowest HP) of that many fights. Zero HP is a death, and ends it."""
        rng, ms = self.rng, f["monsters"]
        left = np.array([[m["max_hp"] * m["hp"]] * times for m in ms], dtype=np.float64)
        joins = np.array([m["joined"] for m in ms])
        hp, low, took = np.full(times, f["start_hp"]), np.full(times, f["start_hp"]), np.zeros(times)
        going, age, step = np.ones(times, bool), np.zeros(len(ms), int), 0
        while going.any() and step * STEP < limit:
            now = step * STEP
            here = (joins < now + STEP / 2)[:, None] & (left > 0)
            count = here.sum(0)
            hurt = np.zeros(times)
            for i, m in enumerate(ms):
                if here[i].any():
                    hurt += np.where(here[i], self.hit.draw(hit_keys(f, m["name"], age[i]), times, rng)[:, 0], 0) * frailty
                    age[i] += 1
            done, first = np.zeros(times), np.ones(times)
            healed = np.zeros(times)
            band = np.searchsorted(HP_BANDS, hp)
            for n in np.unique(count[going]):
                if n:
                    who = np.flatnonzero(count == n)
                    got = self.kill.draw(kill_keys(f, n, step), len(who), rng)
                    done[who], first[who] = got[:, 0] * strength * f["max_hp"], got[:, 1]
                for b in np.unique(band[(count == n) & going]):
                    who = np.flatnonzero((count == n) & (band == b))
                    healed[who] = self.heal.draw(heal_keys(f, hp[who[0]], max(n, 1)), len(who), rng)[:, 0]
            # The one with the least HP gets the lion's share, the others split the rest; what a dying one can't take goes to the next.
            order = np.argsort(np.where(here, left, np.inf), axis=0)
            spare, share = np.zeros(times), done * (1 - first) / np.maximum(count - 1, 1)
            for place in range(len(ms)):
                i = order[place]
                able = here[i, np.arange(times)]
                blow = np.where(able, (done * first if place == 0 else share) + spare, 0)
                before = left[i, np.arange(times)]
                spare = np.where(able, np.maximum(0, blow - before), spare)
                left[i, np.arange(times)] = np.where(able, np.maximum(0, before - blow), before)
            over = ~((left > 0).any(0)) & going
            part = np.where(over, 1 - np.clip(spare / np.maximum(done, 1), 0, 1), 1)
            hurt, healed = hurt * part, healed * part
            low = np.where(going, np.minimum(low, hp - np.maximum(0, hurt - self.in_time * healed)), low)
            hp = np.where(going, np.minimum(1, hp - hurt + healed), hp)
            took = np.where(going, now + part * STEP, took)
            going &= ~over & (low > 0) & (hp > 0)
            step += 1
        return took, np.clip(low, 0, 1)
