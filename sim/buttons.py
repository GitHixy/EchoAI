"""Does the simulator press defensives and drink as the players do, and what happens without them? Run from the folder above.

    python sim/buttons.py <fights.pkl> [fights]
"""
import pickle, sys
import numpy as np
from fight_data import STEP
from fight_sim import BUTTONS, Simulator


class Watched(Simulator):
    """Counts what's pressed; the buttons in `without` never are."""
    def __init__(self, *args):
        super().__init__(*args)
        self.without, self.let, self.steps = set(), 0.0, 0

    def guards(self, f, now, step, hp, count, band, until, through, free):
        for b in self.without: until[b], free[b] = 0, np.inf
        lets = super().guards(f, now, step, hp, count, band, until, through, free)
        self.let += lets[self.alive].sum(); self.steps += self.alive.sum()
        return lets


def main():
    with open(sys.argv[1], "rb") as f: fights = pickle.load(f)
    who = sorted({f["who"] for f in fights})
    np.random.default_rng(1).shuffle(who)
    held = set(who[::5])
    test = [f for f in fights if f["who"] in held and f["role"] == 0 and f["ended"] and len(f["monsters"]) >= 2]
    test = [test[i] for i in np.random.default_rng(0).permutation(len(test))[:int(sys.argv[2]) if len(sys.argv) > 2 else 300]]
    sim = Watched([f for f in fights if f["who"] not in held])
    lets = [np.prod([1 - (1 - p) * max(0, min(b, t + STEP) - max(a, t)) / STEP for _, a, b, p in f["guards"]]) for f in test for t in np.arange(0, f["seconds"], STEP)]
    print(f"{len(test)} tank fights with two monsters or more; real: {np.mean(lets):.3f} gets through, step by step")
    for title, without in (("as players do", ()), ("no Rampart", (0,)), ("no big one", (1,)), ("none", BUTTONS)):
        sim.without, sim.let, sim.steps, sim.rng = set(without), 0.0, 0, np.random.default_rng(0)
        low = np.concatenate([sim.play(f, 30)[1] for f in test])
        print(f"  {title:14} {sim.let / sim.steps:.3f} gets through; lowest {low.mean():.3f}, under 50% {np.mean(low < .5):.1%}, under 30% {np.mean(low < .3):.1%}, deaths {np.mean(low <= 0):.2%}")
    low = np.array([f["low"] for f in test])
    print(f"  {'real':14} {'':5}             lowest {low.mean():.3f}, under 50% {np.mean(low < .5):.1%}, under 30% {np.mean(low < .3):.1%}, deaths {np.mean(low <= 0):.2%}")


if __name__ == "__main__":
    main()
