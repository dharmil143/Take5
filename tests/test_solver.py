import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pytest

from take5.game.engine import Observation, play_round
from take5.solver.explain import explain
from take5.solver.rollout import Budget, RolloutSolver

from exact import bulls, make_solver


def tiny(rnd, players, hand, deck):
    cards = rnd.sample(range(1, deck + 1), deck)
    rows, k = [], 0
    for length in (5, 4, rnd.randint(1, 5), 1):
        rows.append(tuple(sorted(cards[k:k + length])))
        k += length
    mine = tuple(sorted(cards[k:k + hand]))
    obs = Observation(tuple(rows), mine, frozenset(cards[:k]), players, deck=deck)
    key = tuple(sorted((r[-1], len(r), sum(map(bulls, r))) for r in rows))
    return obs, key, tuple(sorted(cards[k + hand:]))


@pytest.mark.parametrize("players,deck", [(2, 28), (3, 28)])
def test_last_two_turns_match_exact_values(players, deck):
    """With two cards left the only approximation is our final row choice,
    so estimates may exceed the exact optimum but never fall below it."""
    rnd = random.Random(players)
    _, q = make_solver(players - 1)
    solver = RolloutSolver(Budget(40_000, stages=1), mix={"random": 1})
    for _ in range(12):
        obs, key, unseen = tiny(rnd, players, 2, deck)
        for c in solver.decide_card(obs).candidates:
            exact = q(key, obs.hand, unseen, c.action)
            assert exact - 0.15 <= c.expected <= exact + 0.6


def _regret(args):
    """(solver regret, random-play regret) in one position, by exact values."""
    players, hand, deck, seed = args
    _, q = make_solver(players - 1)
    obs, key, unseen = tiny(random.Random(seed), players, hand, deck)
    qs = {c: q(key, obs.hand, unseen, c) for c in obs.hand}
    choice = RolloutSolver(Budget(10_000), mix={"random": 1}).decide_card(obs).action
    return qs[choice] - min(qs.values()), np.mean(list(qs.values())) - min(qs.values())


@pytest.mark.parametrize("players,hand,deck", [(2, 4, 26), (3, 3, 26)])
def test_near_optimal_on_tiny_games(players, hand, deck):
    """Some regret is expected: playouts use a heuristic for our later moves,
    a bias that more rollouts do not remove. 20% of random play's regret is a
    regression guard, not a theoretical bound."""
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        result = list(pool.map(_regret, [(players, hand, deck, s) for s in range(25)]))
    regret, random_regret = np.array(result).T
    print(f"mean regret {regret.mean():.3f}, max {regret.max():.3f}, random {random_regret.mean():.3f}")
    assert regret.min() >= 0
    assert regret.mean() < 0.2 * random_regret.mean()


def test_row_choice_takes_obviously_cheap_row():
    rows = ((20, 21, 22, 33, 44), (30, 40, 50, 55, 60), (61,), (66, 70, 77, 80, 88))
    seen = frozenset(c for r in rows for c in r) | {3}
    d = RolloutSolver("standard").decide_row(Observation(rows, (90, 95), seen, 4), 3, ())
    assert d.action == 2


def test_deterministic_and_explained():
    obs = Observation(((12,), (37,), (43,), (58,)), (3, 45, 62, 99), frozenset({12, 37, 43, 58}), 4)
    a, b = RolloutSolver("quick"), RolloutSolver("quick")
    assert a.decide_card(obs) == b.decide_card(obs)
    d = a.decide_card(obs)
    assert {c.action for c in d.candidates} == set(obs.hand)
    assert f"card {d.action}" in explain(d)


def test_solver_plays_full_rounds_at_every_size():
    for players in (2, 10):
        agents = [RolloutSolver(Budget(100)) for _ in range(players)]
        assert play_round(agents, 1) == play_round(agents, 1)
