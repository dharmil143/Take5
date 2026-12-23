# Take 5 solver

Recommends a card for Take 5 (6 nimmt! / Beat the Heat) by minimising expected
penalty points over the rest of the round. Base rules, 2–10 players.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Ask about a position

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
| `take5/opponents` | Random, lowest, highest, greedy, careful, planner policies |
| `take5/belief` | Sampling of opponents' hidden hands |
| `take5/solver` | Rollout solver and explanations |
| `take5/evaluation` | Duplicate-deal tournaments and statistics |

## How the solver decides

1. Sample opponents' hands uniformly from unseen cards, and a policy for each.
2. Try every candidate card in the same sampled worlds and play out the round.
   Our own later moves use the `careful` policy, which never sees sampled hands.
3. Drop candidates more than 3 paired standard errors behind; spend the rest of
   the budget on the others.

## Known limits

- Results are conditional on the assumed opponents (20% random, 30% greedy,
  50% careful). No human data has been used.
- Hands are sampled uniformly; opponents' past plays are not used as evidence.
- The playout policy introduces a bias that a larger budget does not remove.
- It minimises points, not the probability of winning from a given score.

Numba does not notice changes in *imported* compiled functions. After editing
`kernel.py`, `rng.py`, `policies.py` or `sampler.py`, delete `__pycache__`:
`find take5 -name __pycache__ -exec rm -r {} +`
