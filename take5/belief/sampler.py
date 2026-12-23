"""Uniform belief over opponents' hands.

This is the exact posterior when opponents play at random and an approximation
otherwise. Weighting by play history belongs here when it is added.
"""
from numba import njit

from ..game.rng import rand_below


@njit(cache=True)
def sample_hands(pool, pool_size, hands, opponents, n, rng):
    """Deal n cards to hands[1..opponents] by partial Fisher-Yates on pool."""
    k = 0
    for s in range(1, opponents + 1):
        for i in range(n):
            r = k + rand_below(rng, pool_size - k)
            pool[k], pool[r] = pool[r], pool[k]
            hands[s, i] = pool[k]
            k += 1
