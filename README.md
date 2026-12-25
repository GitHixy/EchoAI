# EchoAI

The model behind EchoAI, which sees danger coming in GitHixy's deep dungeon plugins. Private: see `LICENSE`.

Run everything with `"E:/Deep Dungeon Data/training/venv/Scripts/python"`, from this folder, with the `AutoPalace` repository next to it.

| Script | What it does |
| --- | --- |
| `risk_data.py <examples.npz>` | One line per second of fight, from the players' recordings |
| `risk_train.py <examples.npz>` | How good it is, on players it wasn't trained on |
| `echo_export.py <examples.npz> echo-ai.json` | Trains on everything and writes the model the plugins carry |
| `pull_data.py`, `pull_train.py` | The same question about a whole pull (no better than simple rules so far) |

The plugins' release workflows take `echo-ai.json` from the main branch here with a read-only key (`ECHOAI_DEPLOY_KEY`).
The features are computed twice, in `risk_data.py` and in the core's `EchoAI.cs`: change them together.

## How good it is

Scored on players it wasn't trained on, with alarms for 1% of the fighting time (25 December 2026, 1.1 million seconds of fight, 68 installations):

| Model | Dangers warned of | Warnings that came true |
| --- | --- | --- |
| The first, 14 readings and the monsters | 52% | 29% |
| With hits, kill speed, next cast, lowest HP, monsters' size, Steel | 63% | 33% |

41% of the dangers get their warning 5 s ahead or more. Tried and left out, as they saw no more dangers: which actions are being cast, which effects
we have, each monster's known damage, up to 800 trees. A warning the bot already answered with a potion or a pomander counts as wrong, so the real figure is better.
