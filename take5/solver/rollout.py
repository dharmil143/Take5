"""Paired Monte Carlo rollout solver.

Every candidate is evaluated on the same sampled worlds (hidden hands, opponent
types, opponents' simultaneous cards), so shared luck cancels in comparisons.
In playouts our own later moves use a base policy that sees only our own
information; it never sees the sampled hands.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from ..belief.sampler import sample_hands, sample_hands_weighted, sample_type
from ..game.engine import rows_table
from ..game.kernel import DECK, ROWS, place
from ..game.rng import derive_seed, next_u64
from ..opponents.policies import POLICIES, public_counts, select


@njit(cache=True)
def _resolve(table, cards, count, my_card, my_row):
    """Place cards[:count] in ascending order; return the penalty on my_card."""
    order = np.sort(cards[:count])
    mine = 0
    for c in order:
        if c == my_card:
            mine = place(table, c, my_row)
        else:
            place(table, c, -1)
    return mine


@njit(cache=True)
def _playout(table, hands, n, seen, types, players, base, rng):
    """Play the last n turns; seat 0 is us. Returns our penalty."""
    cards = np.empty(players, dtype=np.int64)
    total = 0
    while n > 0:
        public = public_counts(seen)
        for s in range(players):
            i = select(base if s == 0 else types[s], table, hands[s], n, public, players - 1, rng)
            cards[s] = hands[s, i]
            hands[s, i] = hands[s, n - 1]
        for s in range(players):
            seen[cards[s]] = True
        total += _resolve(table, cards, players, cards[0], -1)
        n -= 1
    return total


@njit(cache=True)
def _sample_world(hand, n, seen, players, mix_ids, mix_cum, past, rng, hands, types):
    plays, tables, publics, guesses, slip = past
    pool = np.empty(DECK, dtype=np.int64)
    m = 0
    for c in range(1, DECK + 1):
        if not seen[c]:
            mine = False
            for i in range(n):
                if hand[i] == c:
                    mine = True
            if not mine:
                pool[m] = c
                m += 1
    if len(plays) > 0:
        sample_hands_weighted(pool, m, hands, types, players - 1, n, mix_ids, mix_cum,
                              plays, tables, publics, guesses, slip, rng)
        return
    sample_hands(pool, m, hands, players - 1, n, rng)
    for s in range(1, players):
        types[s] = sample_type(mix_ids, mix_cum, rng)


@njit(cache=True)
def eval_cards(table, hand, seen, players, mix_ids, mix_cum, past, base, seed, first, worlds, active):
    """(worlds, actions, 2) array of [penalty this turn, penalty later]."""
    n = len(hand)
    out = np.zeros((worlds, len(active), 2))
    hands = np.zeros((players, n), dtype=np.int64)
    work = np.zeros((players, n), dtype=np.int64)
    types = np.zeros(players, dtype=np.int64)
    cards = np.zeros(players, dtype=np.int64)
    public = public_counts(seen)
    rng = np.zeros(1, dtype=np.uint64)
    for w in range(worlds):
        rng[0] = np.uint64(seed) + np.uint64(first + w) * np.uint64(0xD1342543DE82EF95)
        rng[0] = next_u64(rng)
        _sample_world(hand, n, seen, players, mix_ids, mix_cum, past, rng, hands, types)
        for s in range(1, players):
            i = select(types[s], table, hands[s], n, public, players - 1, rng)
            cards[s] = hands[s, i]
            hands[s, i] = hands[s, n - 1]
        after = next_u64(rng)
        for a in range(len(active)):
            work[:] = hands
            for i in range(n):
                work[0, i] = hand[i]
            cards[0] = hand[active[a]]
            work[0, active[a]] = hand[n - 1]
            t = table.copy()
            sn = seen.copy()
            for s in range(players):
                sn[cards[s]] = True
            rng[0] = after
            out[w, a, 0] = _resolve(t, cards, players, cards[0], -1)
            out[w, a, 1] = _playout(t, work, n - 1, sn, types, players, base, rng)
    return out


@njit(cache=True)
def eval_rows(table, hand, seen, card, pending, players, mix_ids, mix_cum, past, base, seed, first, worlds, active):
    """Like eval_cards, but the action is which row `card` captures."""
    n = len(hand)
    out = np.zeros((worlds, len(active), 2))
    hands = np.zeros((players, max(n, 1)), dtype=np.int64)
    work = np.zeros((players, max(n, 1)), dtype=np.int64)
    types = np.zeros(players, dtype=np.int64)
    rng = np.zeros(1, dtype=np.uint64)
    for w in range(worlds):
        rng[0] = np.uint64(seed) + np.uint64(first + w) * np.uint64(0xD1342543DE82EF95)
        rng[0] = next_u64(rng)
        _sample_world(hand, n, seen, players, mix_ids, mix_cum, past, rng, hands, types)
        after = next_u64(rng)
        for a in range(len(active)):
            work[:] = hands
            for i in range(n):
                work[0, i] = hand[i]
            t = table.copy()
            rng[0] = after
            out[w, a, 0] = place(t, card, active[a])
            _resolve(t, pending, len(pending), -1, -1)
            out[w, a, 1] = _playout(t, work, n, seen.copy(), types, players, base, rng)
    return out


@dataclass(frozen=True)
class Budget:
    rollouts: int  # total simulated round completions per decision
    stages: int = 5
    z: float = 3.0  # drop a candidate this many paired std. errors behind


BUDGETS = {
    "quick": Budget(500), "standard": Budget(5_000), "deep": Budget(50_000),
}
MIXES = {
    "basic": {"random": 0.2, "greedy": 0.3, "careful": 0.5},
    "strong": {"random": 0.1, "greedy": 0.2, "careful": 0.2, "strategic": 0.5},
}


@dataclass(frozen=True)
class Candidate:
    action: int  # card number, or row index for a row decision
    expected: float
    now: float
    later: float
    take_risk: float  # chance of collecting a row this turn
    behind: float  # paired mean gap to the chosen action
    behind_se: float
    worlds: int


@dataclass(frozen=True)
class Decision:
    kind: str  # "card" or "row"
    action: int
    candidates: tuple[Candidate, ...] = field(default=())  # best first


class _Tally:
    """Running paired statistics. Survivors always share the same worlds."""

    def __init__(self, k: int):
        self.n = np.zeros(k)
        self.sum = np.zeros((k, 2))
        self.takes = np.zeros(k)
        self.cost: list[list[np.ndarray]] = [[] for _ in range(k)]

    def add(self, active, out):
        for a, i in enumerate(active):
            self.n[i] += len(out)
            self.sum[i] += out[:, a].sum(axis=0)
            self.takes[i] += np.count_nonzero(out[:, a, 0])
            self.cost[i].append(out[:, a].sum(axis=1))

    def gap(self, i, best):
        """Paired mean and standard error of cost(i) - cost(best)."""
        x = np.concatenate(self.cost[i])
        d = x - np.concatenate(self.cost[best])[: len(x)]
        se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else math.inf
        return float(d.mean()), float(se)


class RolloutSolver:
    def __init__(self, budget: str | Budget = "standard", mix: str | dict[str, float] = "strong",
                 base: str = "strategic", guesses: int = 16, slip: float = 0.3, name: str | None = None):
        """guesses > 0 weights sampled hands by opponents' past plays."""
        self.budget = BUDGETS[budget] if isinstance(budget, str) else budget
        mix = MIXES[mix] if isinstance(mix, str) else mix
        if min(mix.values()) < 0 or sum(mix.values()) <= 0:
            raise ValueError("opponent weights must be non-negative and not all zero")
        self._ids = np.array([POLICIES[k] for k in mix], dtype=np.int64)
        self._cum = np.cumsum(np.array(list(mix.values()), dtype=float)) / sum(mix.values())
        self._base = POLICIES[base]
        self.name = name or f"rollout-{budget if isinstance(budget, str) else self.budget.rollouts}"
        self._guesses, self._slip = guesses, slip
        self._seed = 0

    def start_round(self, seed: int) -> None:
        self._seed = seed

    def _past(self, obs):
        """Opponents' plays (column 0 unused) with what they could see then."""
        turns = len(obs.past_rows) if self._guesses else 0
        others = [s for s in range(obs.players) if s != obs.seat]
        plays = np.zeros((turns, obs.players), dtype=np.int64)
        tables = np.zeros((turns, ROWS, 3), dtype=np.int64)
        publics = np.zeros((turns, DECK + 1), dtype=np.int64)
        seen = obs.seen_mask()
        for t in reversed(range(turns)):
            seen[list(obs.history[t])] = False
            plays[t, 1:] = [obs.history[t][s] for s in others]
            tables[t] = rows_table(obs.past_rows[t])
            publics[t] = public_counts(seen)
        return plays, tables, publics, self._guesses, self._slip

    def choose_card(self, obs) -> int:
        return obs.hand[0] if len(obs.hand) == 1 else self.decide_card(obs).action

    def choose_row(self, obs, card, pending) -> int:
        return self.decide_row(obs, card, pending).action

    def decide_card(self, obs) -> Decision:
        if not obs.hand:
            raise ValueError("hand is empty")
        table, seen = obs.table(), obs.seen_mask()
        hand = np.array(obs.hand, dtype=np.int64)
        seed = np.uint64(derive_seed(self._seed, len(hand), 0))

        past = self._past(obs)

        def run(first, worlds, active):
            return eval_cards(table, hand, seen, obs.players, self._ids, self._cum, past,
                              self._base, seed, first, worlds, active)

        return self._search("card", list(obs.hand), run)

    def decide_row(self, obs, card, pending) -> Decision:
        table, seen = obs.table(), obs.seen_mask()
        hand = np.array(obs.hand, dtype=np.int64)
        rest = np.array(sorted(pending), dtype=np.int64)
        seed = np.uint64(derive_seed(self._seed, len(hand), 1))

        past = self._past(obs)

        def run(first, worlds, active):
            return eval_rows(table, hand, seen, card, rest, obs.players, self._ids, self._cum, past,
                             self._base, seed, first, worlds, active)

        return self._search("row", list(range(ROWS)), run)

    def _search(self, kind, actions, run) -> Decision:
        tally = _Tally(len(actions))
        active = np.arange(len(actions))
        first = 0
        for _ in range(self.budget.stages):
            worlds = max(2, self.budget.rollouts // self.budget.stages // len(active))
            tally.add(active, run(first, worlds, active))
            first += worlds
            means = tally.sum[active].sum(axis=1) / tally.n[active]
            best = active[int(np.argmin(means))]
            keep = []
            for i in active:
                gap, se = tally.gap(i, best) if i != best else (0.0, 0.0)
                if gap <= self.budget.z * se:
                    keep.append(i)
            active = np.array(keep)
            if len(active) == 1:
                break
        means = tally.sum[active].sum(axis=1) / tally.n[active]
        best = active[int(np.argmin(means))]
        cands = []
        for i, action in enumerate(actions):
            gap, se = tally.gap(i, best) if i != best else (0.0, 0.0)
            now, later = tally.sum[i] / tally.n[i]
            cands.append(Candidate(int(action), float(now + later), float(now), float(later),
                                   float(tally.takes[i] / tally.n[i]), gap, se, int(tally.n[i])))
        cands.sort(key=lambda c: (c.action != actions[best], c.behind))
        return Decision(kind, int(actions[best]), tuple(cands))
