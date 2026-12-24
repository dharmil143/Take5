# Take 5 solver

Recommends a card for Take 5 (6 nimmt! / Beat the Heat) by minimising expected
penalty points over the rest of the round. Base rules, 2–10 players.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Play in the browser

```bash
.venv/bin/python -m take5.web.server
```

This opens http://127.0.0.1:8765, which only this computer can reach. The first
start compiles the solver and takes longer.

- **Play:** 2 to 10 players, three opponent levels, and an *Ask the solver*
  button. Ticking *Save finished games* appends each one to
  `data/human_games.jsonl`, marking the turns where you asked for a hint.
- **Advisor:** enter a real game's rows and your hand, then the cards revealed
  each turn. It works out the rows and learns from what the others play.

Games in progress are lost when the server stops. The font loads from
Fontshare; offline, the page falls back to a system font.

### Without Python: GitHub Pages

`take5/web/static` is also a complete static site. There the engine runs in the
visitor's browser (`engine.js`), and games are saved in that browser. Every push
to `main` tests and publishes it through `.github/workflows/pages.yml`, once
**Settings > Pages > Source** is set to **GitHub Actions**.

`engine.js` is a port; Python is the reference. `tests/test_port.py` (needs
Node.js) checks that both give the same decisions and numbers.

## Ask about a position in the terminal

```bash
.venv/bin/python -m take5.advise --players 4 \
  --rows "12 14 15 / 37 / 43 44 / 58 61" --hand "3 9 45 62 68 80 99"
```

Add `--gone "..."` with cards collected earlier in the round, since they can no
longer be in anyone's hand. `--budget` is `quick`, `standard` or `deep`.

## Compare strategies

```bash
.venv/bin/python -m take5.evaluation.tournament \
  --strategies greedy careful rollout-quick --fields mixed --players 4 --seeds 150
```

Each strategy plays the same seeded games in every seat. The first one listed is
the reference for paired differences. `rollout-2000` sets a custom budget.

## Tests

```bash
.venv/bin/python -m pytest
```

These include both rulebooks' worked examples and a comparison with an
independent exact solver on small decks.

## Layout

| Package | Responsibility |
|---|---|
| `take5/game` | Rules, true state, and the `Observation` agents receive |
| `take5/opponents` | Simple policies, plus `strategic`, fitted to the solver's own evaluations |
| `take5/belief` | Sampling of opponents' hidden hands, weighted by their past plays |
| `take5/solver` | Rollout solver and explanations |
| `take5/evaluation` | Duplicate-deal tournaments and statistics |
| `take5/web` | Local server, the browser app and its JavaScript engine |

## How the solver decides

1. Sample a hand and a policy for each opponent, favouring guesses that explain
   the cards they have already played.
2. Try every candidate card in the same sampled worlds and play out the round.
   Our own later moves use the `strategic` policy, which never sees sampled hands.
3. Drop candidates more than 3 paired standard errors behind; spend the rest of
   the budget on the others.

## Known limits

- Results are conditional on the assumed opponents (10% random, 20% greedy,
  20% careful, 50% strategic). No human data has been used.
- Past plays help a lot against opponents who resemble that mix, and much less
  against others (see below).
- `take5.advise` takes a single position, so it cannot use past plays. The web
  advisor can.
- The playout policy introduces a bias that a larger budget does not remove.
- It minimises points, not the probability of winning from a given score.

## Results so far

4 players, 480 games per strategy, against opponents the solver does **not**
model. Points per round relative to the first solver (`rollout-500` with the old
settings); negative is better, with 95% intervals.

| Solver | vs first solver | vs planner | ms per decision |
|---|---|---|---|
| Old settings, 1500 rollouts | -0.38 ± 0.29 | -0.67 ± 0.36 | 11 |
| Strategic policy | -0.59 ± 0.32 | -0.53 ± 0.38 | 6 |
| Strategic policy and past plays (default) | -0.84 ± 0.28 | -0.80 ± 0.37 | 14-18 |

At similar computing time the default's edge over the old settings is not
statistically established against these two opponents.

All files in `results/` were made with the old settings as the default. To
reproduce a plain `rollout-N` entry from them, use
`rollout-N+mix=basic+base=careful+guesses=0`. Entries that name settings need
the ones they omit filled in the same way.

To refit the strategic policy: `python -m take5.opponents.fit`.

Numba does not notice changes in *imported* compiled functions. After editing
`kernel.py`, `rng.py`, `policies.py` or `sampler.py`, delete `__pycache__`:
`find take5 -name __pycache__ -exec rm -r {} +`
