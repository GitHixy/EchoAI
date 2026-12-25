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
