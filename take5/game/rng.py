"""Small explicit random streams (splitmix64), usable from compiled code.

A stream is a uint64 array of length 1. Explicit streams keep the deal, each
opponent and the solver independent, and make every result reproducible.
"""
import numpy as np
from numba import njit

_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S32 = (np.uint64(x) for x in (30, 27, 31, 32))


@njit(cache=True)
def next_u64(state):
    state[0] += _GAMMA
    z = state[0]
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True)
def rand_below(state, n):
    return np.int64(((next_u64(state) >> _S32) * np.uint64(n)) >> _S32)


@njit(cache=True)
def rand_unit(state):
    return np.float64(next_u64(state) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


def derive_seed(*keys: int) -> int:
    """Hash integers into one well-mixed 64-bit seed."""
    mask = (1 << 64) - 1
    h = 0x243F6A8885A308D3
    for k in keys:
        h = (h ^ (int(k) & mask)) * 0xBF58476D1CE4E5B9 & mask
        h ^= h >> 31
        h = h * 0x94D049BB133111EB & mask
        h ^= h >> 29
    return h


def stream(*keys: int) -> np.ndarray:
    return np.array([derive_seed(*keys)], dtype=np.uint64)
