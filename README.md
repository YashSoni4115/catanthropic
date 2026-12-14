# Catanthropic

Reinforcement learning for Settlers of Catan, plus a browser "holo table" where you can play against the result.

The final agent, **L2**, is a small PPO policy (per-action scorer, about 116k parameters) trained from a behaviour-cloning warm start with self-play and an alpha_beta league, on top of a deterministic fork of [catanatron](https://github.com/bcollazo/catanatron). It plays from its own per-viewer observation only: it never sees opponents' hands, dev cards or the deck.

## Results

L2 in one seat vs 3 copies of the opponent. Seeds were fresh (never used for training or checkpoint selection). Each seed is played 4 times with the seats rotated (paired dice, board and deck), and the 95% CIs are seed-clustered bootstrap. Chance is 0.25.

| Opponents (x3) | Seeds | L2 win rate | 95% CI |
|---|---|---|---|
| alpha_beta (catanatron's search bot, sees hidden info) | 250 | 0.533 | [0.501, 0.565] |
| value_function (sees hidden info) | 250 | 0.597 | [0.564, 0.630] |
| weighted_random | 125 | 0.998 | [0.994, 1.000] |

Full history, gates and every number: [docs/baselines.md](docs/baselines.md).

## Play

```bash
scripts/play.sh
```

This builds the frontend if it is missing or stale (needs Node.js/npm the first time), starts the server at http://127.0.0.1:8765/ and opens your browser. Requirements: the Python 3.12 venv `.venv-rl` with the engine fork installed (`pip install -e ~/Desktop/catanatron-fork` and `pip install -r requirements-web.txt`), and the L2 weights at `checkpoints/ppo_FINAL.pt` (git-ignored; every UI opponent is L2, so the UI needs them). Options: `--port N`, `--no-open`.

Pick your seat (turn order). All three opponents are L2, our best agent (the JSON API still accepts value_function, alpha_beta and weighted_random). Games are saved in `runs/web_games/`, so refreshing the page or restarting the server resumes them. UI games use random seeds and are not evaluations.

### Controls

- **Board**: left-drag to orbit, wheel/pinch to zoom (limited). Only legal spots are shown; they glow on hover and act on click. The camera drifts slowly when idle and stops as soon as you touch it.
- **Dashboard** (bottom): your resource and development cards, then Roll, Build (filter the board to road/settlement/city spots), Buy dev, Play dev (knight, road building, year of plenty, monopoly; year of plenty and monopoly open a picker: click the cards you want, then Take), Trade, End turn. On a 7 you discard one card at a time from the bar; the robber is moved by clicking a glowing tile and, if needed, choosing whom to steal from.
- **Trading** (colonist.io layout): after rolling, click your cards to offer them (or press Trade). The trade window shows the bank's cards on top (click to ask for one), then the offer: what you get from players and what you give. On the right, the bank button is ticked when the offer is a valid bank or port trade (4:1, 3:1, 2:1, several at once is fine), the players button sends it to everyone; click a card in the offer to take it back. Each player's answer shows up live; pick who to trade with or cancel. Bots also offer you trades: Accept or Decline (it declines by itself after 15 s). L2 bots judge a trade by their value head (does it help me, and does it help that player more?); the other bots use a simple need rule. Nobody trades with a player at 8+ points if the trade could finish a build for them.
- **Esc** closes any menu, dialog or tooltip and clears the build filter. Clicking outside a menu closes it.
- **Side panel**: your hand and dev cards, every player's public VP and card counts, the bank, and the game log.

Not implemented: accounts, human-vs-human.

## Docker

```bash
scripts/vendor_engine.sh        # copies the engine fork at commit 4732786 into docker/vendor/ (git archive, read-only)
docker compose up --build       # http://localhost:8765
```

Multi-stage build: Node builds the frontend, then a slim Python image installs CPU torch, Flask and the pinned engine. `./checkpoints` is mounted read-only at runtime (the weights are not in the image or the repo); saved games live in a named volume.

## Development

- Python tests: `.venv-rl/bin/python -m pytest -q catan_rl/tests`
- Browser tests: `cd web && npm install && npx playwright install chromium && npm run build && npx playwright test` (screenshots go to `/tmp/catan_pw_*.png`)
- Frontend dev server with hot reload: run `.venv-rl/bin/python -m catan_rl.web.app` and `cd web && npm run dev`.
- Layout: `catan_rl/` (env, belief tracker, eval harness, win-probability model, BC policy, PPO, web app), `web/` (Vite + TypeScript + Three.js), `docs/` (decisions, baselines, handoff). `v1/` is an archived earlier attempt.

Information policy of the web API: the browser only ever receives the human seat's per-viewer observation, the public board, the human's own legal actions and a log built from the human's own view of events. `catan_rl/tests/test_web.py` redeals the opponents' hidden hands, dev cards and deck and checks that the payload does not change.

## Credits and licence

- Game engine: [catanatron](https://github.com/bcollazo/catanatron) by Bryan Collazo (GPL-3.0), used via a fork with separate RNG streams and deterministic iteration.
- Board visuals are original and procedural (Three.js); no third-party art.
- Catanthropic is a non-commercial passion project by Yash Soni, licensed under GPL-3.0 (see [LICENSE](LICENSE)). "Catan" is a trademark of its owners; this project is not affiliated with them.
