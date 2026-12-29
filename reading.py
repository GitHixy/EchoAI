"""Reads the players' fight recordings, and keeps apart the players nothing is learned from."""
import hashlib, json, zipfile
import shared
import fight_recording
from archive_common import RECORDINGS
from risk_data import ROLES

DATA = "E:/Deep Dungeon Data/training"
RAMPART, BIG, SHORT = 0, 1, 2
# Status: (which button, how much of a hit it lets through), measured hit by hit on the recordings.
DEFENSIVES = {1191: (RAMPART, .8), 89: (BIG, .7), 3832: (BIG, .6), 74: (BIG, .7), 3829: (BIG, .6), 747: (BIG, .7), 3835: (BIG, .6), 1834: (BIG, .7),
              3838: (BIG, .6), 735: (SHORT, .9), 2678: (SHORT, .9), 1856: (SHORT, .85), 2674: (SHORT, .85)}
PLUGINS = ("autopalace", "autoheaven", "autoorthos", "autopilgrim")


def held_out(player):
    """A fifth of the players: only ever asked about."""
    return int(hashlib.sha256(str(player).encode()).hexdigest(), 16) % 5 == 0


def recordings(path):
    """(info, territory, max HP, events) of the recordings with hits in them."""
    with zipfile.ZipFile(path) as z:
        for line in z.read("index.jsonl").splitlines():
            info = json.loads(line)
            data = z.read(f"{info['id']}.ddf")
            if data[3] < 2: continue
            try: yield info, *fight_recording.read(data)
            except (ValueError, IndexError, KeyError): continue
