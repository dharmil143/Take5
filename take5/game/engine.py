"""Round and game engine. Holds true state; agents only get Observations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from .kernel import BULLS, DECK, HAND, ROW_CAP, ROWS
from .rng import derive_seed

Rows = tuple[tuple[int, ...], ...]


def rows_table(rows: Rows) -> np.ndarray:
    """Rows in the compact (end, length, penalty) form the kernel uses."""
    return np.array([(r[-1], len(r), sum(int(BULLS[c]) for c in r)) for r in rows], dtype=np.int64)


@dataclass(frozen=True)
class Observation:
    """Everything one player legitimately knows (perfect card memory assumed)."""

    rows: Rows
    hand: tuple[int, ...]
    seen: frozenset[int]  # public cards: starting rows and every card played
    players: int
    seat: int = 0
    scores: tuple[int, ...] = ()  # totals including this round so far
    history: tuple[tuple[int, ...], ...] = ()  # history[t][seat] = card
    past_rows: tuple[Rows, ...] = ()  # rows at the start of each turn in history
    deck: int = DECK

    def __post_init__(self):
        if len(self.rows) != ROWS or not all(1 <= len(r) <= ROW_CAP for r in self.rows):
            raise ValueError("need 4 rows of 1 to 5 cards")
        if any(a >= b for r in self.rows for a, b in zip(r, r[1:])):
            raise ValueError("each row must be ascending")
        table = [c for r in self.rows for c in r]
        if len(set(table)) != len(table) or len(set(self.hand)) != len(self.hand):
            raise ValueError("duplicate card")
        if not set(table) <= self.seen:
            raise ValueError("cards on the table must be in 'seen'")
        if self.seen & set(self.hand):
            raise ValueError("a hand card has already been played")
        if any(not 1 <= c <= self.deck for c in (*self.seen, *self.hand)):
            raise ValueError(f"cards must be between 1 and {self.deck}")
        if len(self.past_rows) not in (0, len(self.history)):
            raise ValueError("past_rows must match history")
        if self.players < 2:
            raise ValueError("need at least 2 players")
        if (self.players - 1) * len(self.hand) > self.deck - len(self.seen) - len(self.hand):
            raise ValueError("not enough unseen cards for the opponents' hands")

    def table(self) -> np.ndarray:
        return rows_table(self.rows)

    def seen_mask(self) -> np.ndarray:
        mask = np.zeros(DECK + 1, dtype=np.bool_)
        mask[0] = True
        mask[list(self.seen)] = True
        mask[self.deck + 1 :] = True  # cards outside a reduced deck
        return mask


class Agent(Protocol):
    name: str

    def start_round(self, seed: int) -> None: ...
    def choose_card(self, obs: Observation) -> int: ...
    def choose_row(self, obs: Observation, card: int, pending: Sequence[int]) -> int:
        """Pick a row for `card`, which is below every row.

        obs.hand excludes `card`; obs.seen includes all cards revealed this
        turn; `pending` holds the other revealed cards, not yet placed.
        """
        ...


def place_card(rows: list[list[int]], card: int, choose) -> int:
    """Rules on real rows. `choose()` is called only for a too-low card."""
    fits = [j for j in range(ROWS) if rows[j][-1] < card]
    if fits:
        j = max(fits, key=lambda k: rows[k][-1])
        if len(rows[j]) < ROW_CAP:
            rows[j].append(card)
            return 0
    else:
        j = choose()
        if j not in range(ROWS):
            raise ValueError(f"illegal row {j}")
    cost = sum(int(BULLS[c]) for c in rows[j])
    rows[j] = [card]
    return cost


def deal(seed: int, players: int, deck: int = DECK, hand: int = HAND):
    order = np.random.default_rng(seed).permutation(deck) + 1
    hands = [sorted(int(c) for c in order[i * hand : (i + 1) * hand]) for i in range(players)]
    start = [[int(c)] for c in order[players * hand : players * hand + ROWS]]
    return hands, start


def play_round(agents: Sequence[Agent], seed: int, scores: Sequence[int] | None = None) -> list[int]:
    """Play one 10-turn round and return each seat's penalty."""
    n = len(agents)
    base = list(scores or [0] * n)
    hands, rows = deal(derive_seed(seed, 0), n)
    for s, a in enumerate(agents):
        a.start_round(derive_seed(seed, 1, s))
    penalty = [0] * n
    seen = {r[0] for r in rows}
    history: list[tuple[int, ...]] = []
    past_rows: list[Rows] = []

    def observe(s: int) -> Observation:
        return Observation(
            rows=tuple(tuple(r) for r in rows), hand=tuple(hands[s]), seen=frozenset(seen),
            players=n, seat=s, scores=tuple(b + p for b, p in zip(base, penalty)),
            history=tuple(history), past_rows=tuple(past_rows),
        )

    for _ in range(HAND):
        played = [a.choose_card(observe(s)) for s, a in enumerate(agents)]
        for s, c in enumerate(played):
            hands[s].remove(c)  # raises on an illegal card
        seen.update(played)
        history.append(tuple(played))
        past_rows.append(tuple(tuple(r) for r in rows))
        order = sorted(range(n), key=lambda s: played[s])
        for i, s in enumerate(order):
            pending = tuple(played[k] for k in order[i + 1 :])
            penalty[s] += place_card(
                rows, played[s], lambda: agents[s].choose_row(observe(s), played[s], pending)
            )
    return penalty


def play_game(agents: Sequence[Agent], seed: int, limit: int = 66) -> tuple[list[int], list[list[int]]]:
    """Play rounds until someone has `limit` or more. Returns totals and rounds."""
    totals = [0] * len(agents)
    rounds = []
    while max(totals) < limit:
        r = play_round(agents, derive_seed(seed, 2, len(rounds)), totals)
        rounds.append(r)
        totals = [a + b for a, b in zip(totals, r)]
    return totals, rounds
