"""Plays a fight again from its first second: which monsters, when each joins, our HP, and dice made of real pieces of other fights.

Every STEP seconds the simulator draws, from what was recorded in the same circumstances: how much each monster takes from us, how much
damage we do and to whom, how much we get back. Nothing is drawn from a formula, so rare big hits come as often as they really do.
Our damage is counted in shares of our own max HP, which grows with the level as the damage does.
A tank's defensives and the potions are choices: pressed as often as players press them in the same spot, or by the rule under test.
What it doesn't know yet: positions, the other skills.
"""
import collections
import numpy as np
from fight_data import COOLDOWN, STEP

ENOUGH = 60      # pieces of a kind before it's trusted over the wider one
CAP = 4000       # pieces kept of each kind
HP_BANDS = (.35, .6, .85)
AGES = (1, 2, 3, 5, 8, 14)  # steps into the fight
SINCE_DRINK = (1, 3, 6, 10, 20)  # steps
BUTTONS = range(len(COOLDOWN))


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


def heal_keys(f, hp, n, drank):
    """A potion works for a while after it's drunk: how long ago that was counts."""
    band, n, ago = int(np.searchsorted(HP_BANDS, hp)), several(n), min(int(np.searchsorted(SINCE_DRINK, drank, side="right")), 3)
    return [("j", f["plugin"], bracket(f), f["job"], band, n, ago), ("r", f["plugin"], f["role"], band, n, ago), ("a", f["role"], band, n, ago), ("w", band, ago)]


def drink_keys(f, hp, n, drank):
    band, n, ago = int(np.searchsorted(HP_BANDS, hp)), several(n), int(np.searchsorted(SINCE_DRINK, drank, side="right"))
    return [("j", f["plugin"], bracket(f), f["role"], band, n, ago), ("r", f["plugin"], f["role"], band, ago), ("a", band, ago)]


def press_keys(f, button, hp, n, step):
    band, n, age = int(np.searchsorted(HP_BANDS, hp)), several(n), int(np.searchsorted(AGES, step, side="right"))
    return [("j", f["plugin"], bracket(f), f["job"], button, band, n, age), ("r", f["plugin"], f["job"], button, band, n, min(age, 2)), ("p", f["job"], button, band, n), ("a", button, n)]


def drank_ago(f):
    """Steps since the last potion, at each step."""
    out, last = [], int(f["last_drink"] // STEP)
    for i, n in enumerate(f["drank"]):
        out.append(i - last)
        if n: last = i
    return out


def ready_at(f):
    """When each button is ready again, in seconds from the fight's start, for what was pressed before it."""
    return [max([a + COOLDOWN[b] for d, a, _, _ in f["guards"] if d == b and a < 0], default=0.0) for b in BUTTONS]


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
        self.hit, self.kill, self.heal, self.drink, self.press, self.guard = Pool(), Pool(), Pool(), Pool(), Pool(), Pool()
        low = []
        for f in fights:
            for m, i, age in blows(f): self.hit.add(hit_keys(f, m["name"], age), (m["bare"][i],))
            for i, n, lasted, done, first in efforts(f): self.kill.add(kill_keys(f, n, i), (done * STEP / lasted / f["max_hp"], first))
            ago = drank_ago(f)
            if f["role"] == 0: self.learn_buttons(f)
            for i in np.flatnonzero(f["widths"] > STEP - .05):
                if f["hp"][i] >= .97: continue  # at full HP what we'd have got back can't be seen
                healed = max(0.0, f["healed"][i])
                n = max(1, sum(m["there"][i] > .95 for m in f["monsters"]))
                self.heal.add(heal_keys(f, f["hp"][i], n, 0 if f["drank"][i] else ago[i]), (healed,))
                self.drink.add(drink_keys(f, f["hp"][i], n, ago[i]), (f["drank"][i] > 0,))
                hurt = f["hp"][i] - f["hp"][i + 1] + f["healed"][i]
                if hurt > 0: low.append((hurt, healed, f["hp"][i] - f["lowest"][i]))
        for p in (self.hit, self.kill, self.heal, self.drink, self.press, self.guard): p.close(self.rng)
        # How much of the healing of a step comes in time to soften its lowest point.
        hurt, healed, dip = np.array(low).T
        grid = np.linspace(0, 1, 21)
        self.in_time = grid[np.argmin([abs(np.mean(np.maximum(0, hurt - c * healed) - dip)) for c in grid])]

    def learn_buttons(self, f):
        for b in BUTTONS:
            pressed = [(a, end, p) for d, a, end, p in f["guards"] if d == b]
            for a, end, p in pressed:
                if 0 <= a and end < f["seconds"]: self.guard.add([(f["plugin"], f["job"], bracket(f), b), (f["job"], b)], (end - a, p))
            free = max([a + COOLDOWN[b] for a, _, _ in pressed if a < 0], default=0.0)
            for i in np.flatnonzero(f["widths"] > STEP - .05):
                now = [a for a, _, _ in pressed if i * STEP <= a < (i + 1) * STEP]
                if now or free <= i * STEP:
                    n = max(1, sum(m["there"][i] > .95 for m in f["monsters"]))
                    self.press.add(press_keys(f, b, f["hp"][i], n, i), (len(now) > 0,))
                if now: free = now[0] + COOLDOWN[b]

    def expected(self, f):
        """(damage taken, on average), (damage done, on average) in this fight's own steps: the player's strength is read from them."""
        hits, work = list(blows(f)), list(efforts(f))
        return (sum(m["bare"][i] for m, i, _ in hits), sum(self.hit.mean(hit_keys(f, m["name"], age)) for m, i, age in hits)), \
               (sum(w[3] for w in work), sum(self.kill.mean(kill_keys(f, n, i)) * lasted / STEP * f["max_hp"] for i, n, lasted, _, _ in work))

    def guards(self, f, now, step, hp, count, band, until, through, free):
        """Presses what gets pressed in this step, and says how much of the damage gets through."""
        lets = np.ones(len(hp))
        for b in BUTTONS:
            start = np.full(len(hp), float(now))
            for n, h in {(int(x), int(y)) for x, y in zip(count, band)}:
                who = np.flatnonzero((count == n) & (band == h) & (free[b] <= now))
                if not len(who): continue
                who = who[self.rng.random(len(who)) < self.press.mean(press_keys(f, b, hp[who[0]], n, step))]
                got = self.guard.draw([(f["plugin"], f["job"], bracket(f), b), (f["job"], b)], len(who), self.rng) if len(who) else None
                if got is None: continue
                start[who] = now + self.rng.random(len(who)) * STEP
                until[b, who], through[b, who], free[b, who] = start[who] + got[:, 0], got[:, 1], start[who] + COOLDOWN[b]
            lets *= 1 - (1 - through[b]) * np.clip((until[b] - start) / STEP, 0, (now + STEP - start) / STEP)
        return lets

    def play(self, f, times=60, strength=1.0, frailty=1.0, limit=600):
        """(seconds, lowest HP) of that many fights. Zero HP is a death, and ends it."""
        rng, ms = self.rng, f["monsters"]
        left = np.array([[m["max_hp"] * m["hp"]] * times for m in ms], dtype=np.float64)
        joins = np.array([m["joined"] for m in ms])
        hp, low, took = np.full(times, f["start_hp"]), np.full(times, f["start_hp"]), np.zeros(times)
        until, through, free = np.zeros((len(COOLDOWN), times)), np.ones((len(COOLDOWN), times)), np.array(ready_at(f))[:, None].repeat(times, 1)
        for b, a, end, p in f["guards"]:
            if a < 0 < end: until[b], through[b] = end, p
        drank = np.full(times, int(f["last_drink"] // STEP))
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
            ago = np.searchsorted(SINCE_DRINK, step - drank, side="right")
            for n, b, a in {(int(x), int(y), int(z)) for x, y, z in zip(count[going], band[going], ago[going])}:
                who = np.flatnonzero((count == n) & (band == b) & (ago == a) & going)
                n = max(n, 1)
                sips = rng.random(len(who)) < self.drink.mean(drink_keys(f, hp[who[0]], n, step - drank[who[0]]))
                drank[who[sips]] = step
                for some in (who[sips], who[~sips]):
                    if len(some): healed[some] = self.heal.draw(heal_keys(f, hp[some[0]], n, step - drank[some[0]]), len(some), rng)[:, 0]
            self.alive = going
            if f["role"] == 0: hurt *= self.guards(f, now, step, hp, np.maximum(count, 1), band, until, through, free)
            for n in np.unique(count[going]):
                if n:
                    who = np.flatnonzero(count == n)
                    got = self.kill.draw(kill_keys(f, n, step), len(who), rng)
                    done[who], first[who] = got[:, 0] * strength * f["max_hp"], got[:, 1]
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
