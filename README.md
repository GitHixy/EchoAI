# EchoAI

The model behind EchoAI, which sees danger coming in GitHixy's deep dungeon plugins for Final Fantasy XIV: ten times a second it says how
likely the player's HP is to fall under 30% in the next ten seconds. The plugins run it on the player's PC, through
[DeepDungeonCore](https://github.com/GitHixy/DeepDungeonCore) (`src/Learning/EchoAI.cs`).

Here are the trained model (`echo-ai.json`) and the code that trains and judges it. The recordings it learns from are what players share
through the plugins: they aren't here, so the training can't be run again without recordings of your own. The paths below are those of the
PC it's trained on.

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

## Learning from what players did

No simulator any more (removed on 27 December 2026): it foresaw danger no better than plain statistics, and what was trained in it saved nobody.

| Script | What it does |
| --- | --- |
| `reading.py` | Reads the recordings, and keeps a fifth of the players apart |
| `decisions.py` | Every fight as a decision: what was known, how many monsters were taken, what came of it |
| `learn_choices.py [cql]` | Learns how many to take from that (offline RL), and judges it on players it never saw, next to choices learned from shuffled results |
| `foresee.py` | The forecast when a fight begins, on every player in turn, and what the deaths have in common |
| `joiners.py` | Which idle monster will join a fight |

On 61,052 fights of 90 players, learned choices were no better than the most usual ones: 91% of the pulls start with one monster, 151 fights end in a death.
A first look at one fifth of the players had said -27% deaths; dealing the players out five ways made it vanish. Always judge on all five.

d3rlpy's DiscreteCQL, same exam: deaths +2% (90% sure between -14% and +24%), under half HP -4%, seconds a kill +1%. Closed: more algorithms on the same fights won't help, the players hardly ever choose otherwise.

The forecast (will this fight take us under half HP?), 27 December 2026: 0.899 on 90 players never seen, above 0.80 in every dungeon and for every job with 8 falls or more; 85 of 149 deaths are in
the 5% of fights it fears most. Of the 151 deaths, 100 came in the 13% of fights others joined later than 3 s in (wanted pulls included).

## Walking monsters (28/12/2026, `patrol_routes.py`)

Where is a walking monster 8 seconds later, learned from other players' floors? 23,450 floors, four days of recordings, players never seen in learning, boss floors out.

- Within 30 y, straight on already tells most of those that come within reach: right 58%, catches 79%.
- Rounds do repeat from floor to floor. Where others' rounds are known (9% of the time): right 69%, catches 74%. The gain is fewer false warnings.
- With half the floors only 2% was known. Wider spots know 30-43% but are right 61-65%.
- One kind that runs along the same line (17930, Pilgrim's Traverse) made half of that dungeon's rows and gave 91% caught: it's left out.
- To do: ask again with 60,000 floors or more. The bot isn't touched before that.

`patrol_moves.py`: with one or two on us and a walking monster about to come within reach, how often it joined within 20 s (from 16 y / under 16 y):
those who went 6 y or more off its line 46% / 45% (ranged), 38% / 61% (melee), 58% / 49% (casters); those who stayed 73% / 75%, 69% / 75%, 63% / 86%.
Seen, not tried: who moves off may differ in other ways, and some of these groups are small. `patrol_floors.py`: 0.7 to 1.2 of them a floor.
The plugins act on it since Palace 0.3.174 (core `PatrolWatch`): compare joins by moving monsters before and after, by job.

## Licence

GPL-3.0, code and trained model alike, as the plugins. See [LICENSE](LICENSE).
