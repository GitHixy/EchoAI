# EchoAI

The model behind EchoAI, which sees danger coming in GitHixy's deep dungeon plugins. Private: see `LICENSE`.

Run everything with `"E:/Deep Dungeon Data/training/venv/Scripts/python"`, from this folder, with the `AutoPalace` repository next to it.

| Script | What it does |
| --- | --- |
| `risk_data.py <examples.npz>` | One line per second of fight, from the players' recordings |
| `risk_train.py <examples.npz>` | How good it is, on players it wasn't trained on |
| `echo_export.py <examples.npz> echo-ai.json` | Trains on everything and writes the model the plugins carry |
| `train.py` | Both of the above every day at 18:15 (Windows task "EchoAI training"), to `E:\Deep Dungeon Data\training\echo`: model, REPORT.txt, history.jsonl |
| `room_to_act.py <examples.npz>` | Whether a warning leaves time and a potion to act with |
| `pull_data.py`, `pull_train.py` | The same question about a whole pull (no better than simple rules so far) |

The plugins' release workflows take `echo-ai.json` from the main branch here with a read-only key (`ECHOAI_DEPLOY_KEY`).
The features are computed twice, in `risk_data.py` and in the core's `EchoAI.cs`: change them together.

## A new model for the plugins

Copy `training\echo\echo-ai.json` here once its report beats the last one, build the plugins and run their tests (one compares the plugin's
numbers with the training's), then push. The next releases take it.

## How good it is

Scored on players it wasn't trained on, with alarms for 1% of the fighting time (25 December 2026, 1.1 million seconds of fight, 68 installations):

| Model | Dangers warned of | Warnings that came true |
| --- | --- | --- |
| The first, 14 readings and the monsters | 52% | 29% |
| With hits, kill speed, next cast, lowest HP, monsters' size, Steel | 63% | 33% |
| The same on 26 December, 1.8 million seconds, 96 installations, Heaven and Pilgrim included | 67% | 31% |

41% of the dangers get their warning 5 s ahead or more. Tried and left out, as they saw no more dangers: which actions are being cast, which effects
we have, each monster's known damage, up to 800 trees. A warning the bot already answered with a potion or a pomander counts as wrong, so the real figure is better.

## The simulator

It plays a fight again from its first second: the same monsters, when each joined, our HP, and dice made of real pieces of other fights. Nothing uses it yet.

| Script | What it does |
| --- | --- |
| `sim/fight_data.py <fights.pkl>` | Cuts the recordings into fights, and those into pieces of 3 seconds |
| `sim/fight_sim.py` | The simulator |
| `sim/buttons.py <fights.pkl> [how many]` | Whether it presses a tank's defensives as often as players do (0.917 of the damage gets through, real 0.914), and what happens without them |
| `sim/how_close.py <fights.pkl> [how many] [quick]` | How close it is to real fights of players it never saw, next to a plain model given the same facts |

On 26 December 2026 (47,000 fights, 82 installations, 4,000 replayed):

| | Simulator | Real | Plain model |
| --- | --- | --- | --- |
| Length, typical error | 16% | | 16% |
| Total length | 1.08 | 1 | |
| Lowest HP, mean | 88.4% | 87.5% | |
| Lowest HP, mean error | 5.9 points | | 6.5 points |
| Fights under 30% HP | 1.05% | 1.12% | |
| Deaths | 0.41% | 0.27% | |
| Tells the fights under 50% apart (1 is perfect) | 0.844 | | 0.907 |

What it gets wrong: fights last 8% too long, Eureka Orthos and Pilgrim's Traverse come out too gentle (Pilgrim has four players), and it can't tell the dangerous fights as
well as a plain model does. It knows no positions, no cooldowns, and takes potions as part of the healing. Until those are in and measured, no decision is to be trained on it.
