"""Cheap policies. Each uses only the table, its own hand and public cards.

`public[c]` is the number of cards <= c that have not been publicly seen.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit

from ..game.kernel import BULLS, DECK, END, LEN, PEN, ROW_CAP, cheapest_row, place, target_row
from ..game.rng import rand_below

RANDOM, LOWEST, HIGHEST, GREEDY, CAREFUL, PLANNER, STRATEGIC = range(7)
POLICIES = {
    "random": RANDOM, "lowest": LOWEST, "highest": HIGHEST,
    "greedy": GREEDY, "careful": CAREFUL, "planner": PLANNER,
    "strategic": STRATEGIC,
}
MEAN_BULLS = BULLS.sum() / DECK
PLANNER_WEIGHT = 0.3

# Fitted by take5.opponents.fit to the rollout solver's own card evaluations:
# one row of weights per number of cards in hand. Lower score = better card.
FEATURES = 16
WEIGHTS_FILE = Path(__file__).with_name("strategic_weights.txt")
WEIGHTS = np.loadtxt(WEIGHTS_FILE) if WEIGHTS_FILE.exists() else np.zeros((11, FEATURES))


@njit(cache=True)
def public_counts(seen):
    out = np.zeros(DECK + 1, dtype=np.int64)
    for c in range(1, DECK + 1):
        out[c] = out[c - 1] + (0 if seen[c] else 1)
    return out


@njit(cache=True)
def _binom_pmf(m, k, p):
    if k < 0 or k > m:
        return 0.0
    coef = 1.0
    for i in range(k):
        coef *= (m - i) / (i + 1)
    return coef * p**k * (1.0 - p) ** (m - k)


@njit(cache=True)
def one_turn_risk(table, card, hand, n, public, opponents):
    """Approximate expected penalty this turn if opponents play random cards.

    We collect row j when exactly 5 - length opponents land between its end and
    our card: one fewer leaves room, one more makes an opponent collect first.
    Ignores rows being captured by an even lower card.
    """
    total = max(1, public[DECK] - n)
    j = target_row(table, card)
    low = table[j, END] if j >= 0 else 0
    gap = public[card - 1] - public[low]
    for i in range(n):
        if low < hand[i] < card:
            gap -= 1
    p = min(1.0, max(0.0, gap / total))
    if j < 0:
        return _binom_pmf(opponents, 0, p) * table[cheapest_row(table), PEN]
    need = ROW_CAP - table[j, LEN]
    return _binom_pmf(opponents, need, p) * (table[j, PEN] + need * MEAN_BULLS)


@njit(cache=True)
def card_features(table, i, hand, n, public, opponents, out):
    c = hand[i]
    j = target_row(table, c)
    low = table[j, END] if j >= 0 else 0
    gap = public[c - 1] - public[low]
    below = 0
    for k in range(n):
        if hand[k] < c:
            below += 1
            if hand[k] > low:
                gap -= 1
    rivals = opponents * gap / max(1, public[DECK] - n)  # expected cards landing before ours
    x = c / DECK
    crowd = opponents / 9.0
    out[:] = 0.0
    out[0] = one_turn_risk(table, c, hand, n, public, opponents)
    out[1] = x
    out[2] = x * x
    out[3] = x * crowd
    out[4] = x * x * crowd
    out[5] = below / max(1, n - 1)
    out[6] = BULLS[c]
    if j < 0:
        out[7] = 1.0
        out[8] = table[cheapest_row(table), PEN]
        out[9] = min(rivals, 3.0)
    else:
        room = ROW_CAP - table[j, LEN]
        out[10] = room
        out[11] = 1.0 if room == 0 else 0.0
        out[12] = min(rivals, 6.0)
        out[13] = min(rivals, 6.0) * room
        out[14] = table[j, PEN]
        out[15] = table[j, PEN] if room == 0 else 0.0


@njit(cache=True)
def select(policy, table, hand, n, public, opponents, rng):
    """Index into hand[:n] of the card this policy plays."""
    if n == 1:
        return 0
    if policy == RANDOM:
        return rand_below(rng, n)
    best, best_cost, best_gap = 0, 1e18, 0
    feats = np.empty(FEATURES)
    for i in range(n):
        c = hand[i]
        j = target_row(table, c)
        gap = c - table[j, END] if j >= 0 else DECK + c
        if policy == LOWEST:
            cost = float(c)
        elif policy == HIGHEST:
            cost = -float(c)
        elif policy == GREEDY:
            if j < 0:
                cost = float(table[cheapest_row(table), PEN])
            else:
                cost = float(table[j, PEN]) if table[j, LEN] == ROW_CAP else 0.0
        elif policy == STRATEGIC:
            card_features(table, i, hand, n, public, opponents, feats)
            cost = 0.0
            for k in range(FEATURES):
                cost += WEIGHTS[n, k] * feats[k]
        else:
            cost = one_turn_risk(table, c, hand, n, public, opponents)
            if policy == PLANNER:
                after = table.copy()
                place(after, c, -1)
                future = 0.0
                for k in range(n):
                    if k != i:
                        future += one_turn_risk(after, hand[k], hand, n, public, opponents)
                cost += PLANNER_WEIGHT * future
        if cost < best_cost - 1e-12 or (cost < best_cost + 1e-12 and gap < best_gap):
            best, best_cost, best_gap = i, cost, gap
    return best


class PolicyAgent:
    """Adapts a compiled policy to the Agent interface."""

    def __init__(self, name: str):
        self.name = name
        self._policy = POLICIES[name]
        self._rng = np.zeros(1, dtype=np.uint64)

    def start_round(self, seed: int) -> None:
        self._rng[0] = seed

    def choose_card(self, obs) -> int:
        hand = np.array(obs.hand, dtype=np.int64)
        i = select(self._policy, obs.table(), hand, len(hand),
                   public_counts(obs.seen_mask()), obs.players - 1, self._rng)
        return obs.hand[i]

    def choose_row(self, obs, card, pending) -> int:
        return int(cheapest_row(obs.table()))
