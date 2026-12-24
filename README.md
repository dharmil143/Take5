# Take 5 solver

**[Play it in your browser](https://dharmil143.github.io/Take5/)**

Play the card game Take 5 (also sold as 6 nimmt! and Beat the Heat) against a
solver, or ask it what to play in a real game. It looks for the card that costs
you the fewest points over the rest of the round, not only this turn.

![The game table with the solver's advice beside it](docs/screenshot.png)

## What you can do

- **Play** against 1 to 9 opponents at three levels. *Hard* is the solver
  itself. *Ask the solver* shows the best card and what each option is likely to
  cost.
- **Get advice** in a real game. Enter the four rows and your hand, then the
  cards everyone reveals each turn. The advisor works out the rows and learns
  from what the others play.

On the website everything runs on your own device. Games are kept in that
browser, and moves are not sent anywhere. The font loads from Fontshare.

The solver follows the base rules for 2 to 10 players. The advanced variant and
special cards are not supported.

## How good is it?

The first version won 65% of 4-player games against a mix of simple scripted
opponents, where an average player wins 25% (600 games). The current version
scores better still: about 0.8 fewer points per round against two kinds of
opponent it was not told about.

**Nobody has yet measured it against people.** To help, tick *Save finished
games*, play on *Hard* without hints, and keep the file the download button gives
you. A reliable answer needs hundreds of rounds.

## How it decides

1. Guess each opponent's hand and playing style, favouring guesses that explain
   the cards they have already played.
2. Try every card in your hand in the same imagined deals, and play each one out
   to the end of the round. Your own later moves never use the guessed hands.
3. Drop cards that are clearly worse and spend the remaining effort on the close
   ones.

Known limits:

- It assumes opponents play somewhat like its own models (10% random, 20%
  greedy, 20% careful, 50% strategic). Real people may not.
- It assumes its own later moves follow a quick rule. That causes a small error
  that more computing time does not remove.
- It minimises points, not the chance of winning from a given score.

## Run it on your computer

You need Python 3.10 or newer.

```bash
git clone https://github.com/dharmil143/Take5.git
cd Take5
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m take5.web.server
```

This opens http://127.0.0.1:8765, which only your computer can reach. The first
start takes longer because it compiles the solver. Here the Python engine does
the work: saved games go to `data/human_games.jsonl`, and a game in progress is
lost when the server stops. If the port is taken, add `--port 8766`.

To ask about one position in the terminal:

```bash
.venv/bin/python -m take5.advise --players 4 \
  --rows "12 14 15 / 37 / 43 44 / 58 61" --hand "3 9 45 62 68 80 99"
```

Add `--gone "..."` with cards collected earlier in the round. `--budget` is
`quick`, `standard` or `deep`. This command sees a single position, so unlike the
web advisor it cannot learn from past plays.

## For developers

| Folder | Responsibility |
|---|---|
| `take5/game` | Rules, true state, and the `Observation` that agents receive |
| `take5/opponents` | Simple policies, plus `strategic`, fitted to the solver's own evaluations |
| `take5/belief` | Sampling of opponents' hidden hands, weighted by their past plays |
| `take5/solver` | Rollout solver and explanations |
| `take5/evaluation` | Tournaments on identical deals, and statistics |
| `take5/web` | Local server, and the website in `static/` with its JavaScript engine |

### Two engines

Python is the reference. `take5/web/static/engine.js` is a port that lets the
website run without a server. Change them together: `tests/test_port.py` checks
that both give the same decisions and numbers.

To preview the website exactly as published:

```bash
.venv/bin/python -m http.server 8790 --bind 127.0.0.1 --directory take5/web/static
```

### Tests and publishing

```bash
.venv/bin/python -m pytest
```

The port tests need Node.js and are skipped without it. The suite also covers
both rulebooks' worked examples and compares the solver with an independent exact
one on small decks.

Every push to `main` runs the tests on GitHub and publishes the website if they
pass (`.github/workflows/pages.yml`).

### Compare strategies

```bash
.venv/bin/python -m take5.evaluation.tournament \
  --strategies greedy careful rollout-quick --fields mixed --players 4 --seeds 150
```

Each strategy plays the same games from every seat. The first one listed is the
reference for paired differences. `rollout-2000` sets a custom budget.

Points per round compared with the first solver (500 rollouts), in 4-player games
against opponents the solver does not model. Lower is better; 480 games per
strategy, with 95% intervals:

| Solver | vs first solver | vs planner | ms per decision |
|---|---|---|---|
| First solver, 1500 rollouts | -0.38 ± 0.29 | -0.67 ± 0.36 | 11 |
| Adds the strategic policy | -0.59 ± 0.32 | -0.53 ± 0.38 | 6 |
| Adds past plays too (current default) | -0.84 ± 0.28 | -0.80 ± 0.37 | 14–18 |

Given similar computing time, the current default's lead over the first solver is
not statistically established against these two opponents.

Files in `results/` were made when the first solver's settings were the default.
To reproduce a plain `rollout-N` entry, use
`rollout-N+mix=basic+base=careful+guesses=0`; for entries that name some
settings, add the missing ones the same way.

### Refit the strategic policy

```bash
.venv/bin/python -m take5.opponents.fit
```

This updates the weights for both engines.

Numba does not notice changes in *imported* compiled functions. After editing
`kernel.py`, `rng.py`, `policies.py` or `sampler.py`, clear its cache:

```bash
find take5 -name __pycache__ -exec rm -r {} +
```
