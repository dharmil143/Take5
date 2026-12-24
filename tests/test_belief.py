from itertools import combinations

import numpy as np

from take5.belief.sampler import sample_hands_weighted
from take5.game.engine import rows_table
from take5.game.kernel import DECK
from take5.game.rng import stream
from take5.opponents.policies import CAREFUL, GREEDY, RANDOM, public_counts, select

ROWS = ((10, 11, 12, 13, 14), (30,), (50, 51), (70, 71, 72, 73))
POOL = [3, 16, 20, 33, 54, 75, 90]
PLAY = 35
SLIP = 0.3


def setup():
    seen = np.ones(DECK + 1, dtype=bool)
    seen[POOL + [PLAY, 40, 41]] = False  # 40 and 41 are ours
    return rows_table(ROWS)[None], public_counts(seen)[None]


def exact_posterior(kinds, tables, publics):
    post = {}
    for kind in kinds:
        for h in combinations(POOL, 2):
            hand = np.array([*h, PLAY], dtype=np.int64)
            if kind == RANDOM:
                w = 1 / 3
            else:
                hit = select(kind, tables[0], hand, 3, publics[0], 1, stream(0)) == 2
                w = (1 - SLIP) * hit + SLIP / 3
            post[h] = post.get(h, 0) + w
    total = sum(post.values())
    return {h: w / total for h, w in post.items()}


def test_weighted_sampling_matches_exact_posterior():
    tables, publics = setup()
    kinds = np.array([RANDOM, GREEDY, CAREFUL])
    exact = exact_posterior(kinds, tables, publics)
    assert max(exact.values()) > 1.5 * min(exact.values())  # the play is informative
    rng, count = stream(1), dict.fromkeys(exact, 0)
    draws = 40_000
    for _ in range(draws):
        pool = np.array(POOL, dtype=np.int64)
        hands, types = np.zeros((2, 2), dtype=np.int64), np.zeros(2, dtype=np.int64)
        sample_hands_weighted(pool, len(pool), hands, types, 1, 2, kinds, np.array([1, 2, 3]) / 3,
                              np.array([[0, PLAY]]), tables, publics, 64, SLIP, rng)
        count[tuple(sorted(int(c) for c in hands[1]))] += 1
        assert sorted(pool) == POOL
    for h, p in exact.items():
        assert abs(count[h] / draws - p) < 0.01


def test_opponents_never_share_cards():
    tables, publics = setup()
    rng = stream(2)
    for _ in range(500):
        pool = np.array(POOL + [91, 92], dtype=np.int64)
        hands, types = np.zeros((4, 2), dtype=np.int64), np.zeros(4, dtype=np.int64)
        sample_hands_weighted(pool, len(pool), hands, types, 3, 2, np.array([CAREFUL]), np.array([1.0]),
                              np.array([[0, PLAY, 80, 81]]), tables, publics, 8, SLIP, rng)
        assert len(set(hands[1:].ravel())) == 6
