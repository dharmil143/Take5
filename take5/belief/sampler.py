"""Beliefs about opponents' hidden hands.

`sample_hands` is uniform: the exact posterior if opponents play at random.
`sample_hands_weighted` also uses past plays: it draws several (policy, hand)
guesses per opponent and keeps one with probability proportional to how well it
explains that opponent's plays. As `guesses` grows this approaches the Bayesian
posterior for one opponent; dealing opponents in turn is an approximation.
"""
import numpy as np
from numba import njit

from ..game.rng import rand_below, rand_unit
from ..opponents.policies import RANDOM, select


@njit(cache=True)
def sample_type(mix_ids, mix_cum, rng):
    u = rand_unit(rng)
    k = 0
    while k < len(mix_ids) - 1 and u >= mix_cum[k]:
        k += 1
    return mix_ids[k]


@njit(cache=True)
def _draw(pool, start, size, n, rng):
    for i in range(start, start + n):
        r = i + rand_below(rng, size - i)
        pool[i], pool[r] = pool[r], pool[i]


@njit(cache=True)
def sample_hands(pool, pool_size, hands, opponents, n, rng):
    """Deal n cards to hands[1..opponents] by partial Fisher-Yates on pool."""
    for s in range(1, opponents + 1):
        start = (s - 1) * n
        _draw(pool, start, pool_size, n, rng)
        hands[s, :n] = pool[start : start + n]


@njit(cache=True)
def play_likelihood(policy, cards, n, plays, tables, publics, opponents, slip, rng):
    """P(plays | policy, current hand cards[:n]), oldest play first.

    With probability `slip` a player is assumed to pick at random, so a play
    the policy would not make is unlikely rather than impossible.
    """
    turns = len(plays)
    hand = np.empty(n + turns, dtype=np.int64)
    hand[:n] = cards[:n]
    like = 1.0
    for back in range(turns):
        t = turns - 1 - back
        size = n + back + 1
        hand[size - 1] = plays[t]
        if policy == RANDOM:
            like /= size
        else:
            hit = select(policy, tables[t], hand, size, publics[t], opponents, rng) == size - 1
            like *= (1.0 - slip if hit else 0.0) + slip / size
    return like


@njit(cache=True)
def sample_hands_weighted(pool, pool_size, hands, types, opponents, n, mix_ids, mix_cum,
                          plays, tables, publics, guesses, slip, rng):
    order = np.arange(1, opponents + 1)
    for i in range(opponents - 1, 0, -1):
        r = rand_below(rng, i + 1)
        order[i], order[r] = order[r], order[i]
    start = 0
    for s in order:
        total = 0.0
        for _ in range(guesses):
            kind = sample_type(mix_ids, mix_cum, rng)
            _draw(pool, start, pool_size, n, rng)
            w = play_likelihood(kind, pool[start : start + n], n, plays[:, s], tables, publics,
                                opponents, slip, rng)
            total += w
            if rand_unit(rng) * total < w:
                types[s] = kind
                hands[s, :n] = pool[start : start + n]
        for i in range(n):  # move the kept hand out of the remaining pool
            k = start + i
            while pool[k] != hands[s, i]:
                k += 1
            pool[start + i], pool[k] = pool[k], pool[start + i]
        start += n
