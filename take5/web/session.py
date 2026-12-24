"""Interactive play and turn-by-turn tracking, built on the engine's rules.

`Table` applies turns one card at a time and can stop when a row must be
chosen. `Game` puts a person in seat 0 against engine agents. `advise` replays
a real round the user has typed in and asks the solver about it.
"""
from __future__ import annotations

import json
import secrets
import time
from pathlib import Path

from ..evaluation.tournament import make_agent
from ..game.engine import Observation, deal, place_card
from ..game.kernel import BULLS, DECK, HAND
from ..game.rng import derive_seed
from ..solver.explain import reasons
from ..solver.rollout import Budget, Decision, RolloutSolver

LIMIT = 66
LEVELS = {"easy": "greedy", "medium": "strategic", "hard": "rollout-1000"}
NAMES = ("Pip", "Juno", "Moss", "Wren", "Otto", "Fern", "Bix", "Lark", "Odd")
ADVICE = Budget(10_000)


class RowNeeded(Exception):
    """The lowest card is below every row and its owner has not chosen yet."""


class Table:
    """Public state of one round."""

    def __init__(self, rows, players: int, gone=()):
        self.rows = [list(r) for r in rows]
        self.players = players
        self.seen = {c for r in self.rows for c in r} | set(gone)
        self.history: list[tuple[int, ...]] = []
        self.past_rows: list = []
        self.penalty = [0] * players
        self.queue: list[int] = []  # seats still to place this turn

    def reveal(self, cards) -> None:
        self.past_rows.append(self.frozen())
        self.history.append(tuple(cards))
        self.seen.update(cards)
        self.queue = sorted(range(self.players), key=lambda s: cards[s])

    def frozen(self):
        return tuple(tuple(r) for r in self.rows)

    def needs_row(self) -> int | None:
        """Seat that must choose a row next, if any."""
        if self.queue:
            card = self.history[-1][self.queue[0]]
            if all(r[-1] > card for r in self.rows):
                return self.queue[0]
        return None

    def pending(self) -> tuple[int, ...]:
        return tuple(self.history[-1][s] for s in self.queue[1:])

    def place_next(self, row: int | None = None) -> dict:
        seat = self.queue[0]
        if self.needs_row() is not None and row not in range(4):
            raise RowNeeded
        self.queue.pop(0)
        card, before = self.history[-1][seat], self.frozen()
        cost = place_card(self.rows, card, lambda: row)
        self.penalty[seat] += cost
        at = next(j for j, r in enumerate(self.rows) if r[-1] == card)
        return {"seat": seat, "card": card, "row": at, "penalty": cost,
                "taken": list(before[at]) if cost else []}

    def observe(self, hand, seat=0, scores=()) -> Observation:
        return Observation(self.frozen(), tuple(sorted(hand)), frozenset(self.seen), self.players,
                           seat, tuple(scores), tuple(self.history), tuple(self.past_rows))


def decision_json(d: Decision) -> dict:
    return {"kind": d.kind, "action": d.action, "reasons": reasons(d), "candidates": [
        {"action": c.action, "expected": c.expected, "now": c.now, "later": c.later,
         "risk": c.take_risk, "behind": c.behind, "error": 1.96 * c.behind_se}
        for c in d.candidates]}


def row_json(row) -> dict:
    return {"cards": [{"n": c, "points": int(BULLS[c])} for c in row],
            "points": int(sum(BULLS[c] for c in row))}


class Game:
    def __init__(self, players: int, level: str, record_to: Path | None = None, seed: int | None = None):
        if players not in range(2, 11):
            raise ValueError("Choose between 2 and 10 players.")
        if level not in LEVELS:
            raise ValueError("Unknown level.")
        self.id = secrets.token_urlsafe(9)
        self.players, self.level, self.record_to = players, level, record_to
        self.seed = secrets.randbits(62) if seed is None else seed
        self.bots = [make_agent(LEVELS[level]) for _ in range(players - 1)]
        self.totals = [0] * players
        self.round = 0
        self.log: list[dict] = []
        self._deal()

    def _deal(self) -> None:
        seed = derive_seed(self.seed, 2, self.round)
        self.hands, rows = deal(derive_seed(seed, 0), self.players)
        for s, bot in enumerate(self.bots, 1):
            bot.start_round(derive_seed(seed, 1, s))
        self.advice_seed = derive_seed(seed, 4)
        self.table = Table(rows, self.players)
        self.hinted = False
        self.log.append({"rows": rows, "hands": [list(h) for h in self.hands], "turns": []})

    @property
    def phase(self) -> str:
        if self.table.needs_row() == 0:
            return "row"
        if self.hands[0]:
            return "card"
        return "over" if max(self.scores()) >= LIMIT else "round"

    def scores(self) -> list[int]:
        return [t + p for t, p in zip(self.totals, self.table.penalty)]

    def _observe(self, seat: int) -> Observation:
        return self.table.observe(self.hands[seat], seat, self.scores())

    def play(self, card: int) -> dict:
        if self.phase != "card":
            raise ValueError("It is not time to play a card.")
        if card not in self.hands[0]:
            raise ValueError("That card is not in your hand.")
        cards = [card] + [b.choose_card(self._observe(s)) for s, b in enumerate(self.bots, 1)]
        for hand, c in zip(self.hands, cards):
            hand.remove(c)
        self.table.reveal(cards)
        self.log[-1]["turns"].append({"cards": cards, "row": None, "hinted": self.hinted})
        self.hinted = False
        return self._advance()

    def choose_row(self, row: int) -> dict:
        if self.phase != "row":
            raise ValueError("There is no row to choose.")
        if row not in range(4):
            raise ValueError("Choose one of the four rows.")
        return self._advance(row)

    def _advance(self, row: int | None = None) -> dict:
        steps = []
        while self.table.queue:
            seat = self.table.needs_row()
            if seat == 0 and row is None:
                break
            if seat:
                row = self.bots[seat - 1].choose_row(
                    self._observe(seat), self.table.history[-1][seat], self.table.pending())
            if seat is not None:
                self.log[-1]["turns"][-1]["row"] = row
            steps.append(self.table.place_next(row))
        if self.phase in ("round", "over"):
            self.log[-1]["penalty"] = list(self.table.penalty)
            if self.phase == "over":
                self._save()
        return {"cards": list(self.table.history[-1]), "steps": steps}

    def next_round(self) -> None:
        if self.phase != "round":
            raise ValueError("This round is not finished.")
        self.totals = self.scores()
        self.round += 1
        self._deal()

    def hint(self) -> dict:
        solver = RolloutSolver(ADVICE)
        solver.start_round(self.advice_seed)
        if self.phase == "card":
            d = solver.decide_card(self._observe(0))
        elif self.phase == "row":
            d = solver.decide_row(self._observe(0), self.table.history[-1][0], self.table.pending())
        else:
            raise ValueError("There is nothing to decide right now.")
        self.hinted = True
        return decision_json(d)

    def _save(self) -> None:
        if self.record_to is None:
            return
        self.record_to.parent.mkdir(parents=True, exist_ok=True)
        with open(self.record_to, "a") as f:
            f.write(json.dumps({"finished": int(time.time()), "players": self.players,
                                "level": self.level, "agent": LEVELS[self.level],
                                "scores": self.scores(), "rounds": self.log}) + "\n")

    def state(self) -> dict:
        """What the person in seat 0 may see. Never includes other hands."""
        scores = self.scores()
        return {
            "id": self.id, "phase": self.phase, "level": self.level, "round": self.round + 1,
            "turn": min(len(self.table.history) + (self.phase == "card"), HAND),
            "limit": LIMIT, "recording": self.record_to is not None,
            "rows": [row_json(r) for r in self.table.rows],
            "hand": [{"n": c, "points": int(BULLS[c])} for c in self.hands[0]],
            "played": list(self.table.history[-1]) if self.table.queue else [],
            "waiting": list(self.table.queue),
            "players": [{"name": "You" if s == 0 else NAMES[s - 1], "score": scores[s],
                         "round": self.table.penalty[s]} for s in range(self.players)],
        }


def _numbers(value, what: str) -> list[int]:
    if not isinstance(value, list) or any(type(c) is not int for c in value):
        raise ValueError(f"{what} must be a list of card numbers.")
    for c in value:
        if not 1 <= c <= DECK:
            raise ValueError(f"{what}: {c} is not a card. Cards run from 1 to {DECK}.")
    return value


def advise(body: dict) -> dict:
    """Replay a typed-in round and recommend the next decision.

    body: players, rows, hand, gone, and turns as [{cards: [yours, others...],
    row: index or null}]. Stateless, so undo is just sending fewer turns.
    """
    players, rows, turns = body.get("players"), body.get("rows"), body.get("turns", [])
    if type(players) is not int or players not in range(2, 11):
        raise ValueError("Choose between 2 and 10 players.")
    if not isinstance(rows, list) or len(rows) != 4 or not isinstance(turns, list):
        raise ValueError("Enter all four rows.")
    for i, r in enumerate(rows, 1):
        if not 1 <= len(_numbers(r, f"Row {i}")) <= 5:
            raise ValueError(f"Row {i} needs between 1 and 5 cards.")
        if r != sorted(set(r)):
            raise ValueError(f"Row {i} must go from low to high, left to right.")
    hand = list(_numbers(body.get("hand"), "Your hand"))
    gone = _numbers(body.get("gone", []), "Collected cards")
    if not 1 <= len(hand) <= HAND:
        raise ValueError("Your hand needs between 1 and 10 cards.")
    every = [c for r in rows for c in r] + hand + gone
    twice = sorted({c for c in every if every.count(c) > 1})
    if twice:
        raise ValueError(f"Card {twice[0]} is entered twice.")
    if (players - 1) * len(hand) > DECK - len(every):
        raise ValueError("Too many cards are used up for that many players.")

    table = Table(rows, players, gone)
    steps, waiting = [], None
    for t, turn in enumerate(turns, 1):
        if not isinstance(turn, dict):
            raise ValueError(f"Turn {t} is not valid.")
        cards = _numbers(turn.get("cards"), f"Turn {t}")
        if len(cards) != players:
            raise ValueError(f"Turn {t} needs one card from each of the {players} players.")
        if waiting is not None:
            raise ValueError(f"Turn {t - 1} still needs a row.")
        if cards[0] not in hand:
            raise ValueError(f"Turn {t}: {cards[0]} is not in your hand.")
        hand.remove(cards[0])
        for c in cards[1:]:
            if c in table.seen or c in hand or cards.count(c) > 1:
                raise ValueError(f"Turn {t}: card {c} is already accounted for.")
        table.reveal(cards)
        steps = []
        while table.queue:
            try:
                steps.append(table.place_next(turn.get("row")))
            except RowNeeded:
                waiting = table.queue[0]
                break

    decision = None
    solver = RolloutSolver(ADVICE)
    solver.start_round(derive_seed(5, *sorted(every)))
    obs = table.observe(hand)
    if waiting is None and hand:
        decision = decision_json(solver.decide_card(obs))
    elif waiting == 0:
        decision = decision_json(solver.decide_row(obs, table.history[-1][0], table.pending()))
    return {
        "phase": "row" if waiting is not None else "card" if hand else "done",
        "waiting": waiting, "players": players, "rows": [row_json(r) for r in table.rows],
        "hand": [{"n": c, "points": int(BULLS[c])} for c in sorted(hand)],
        "used": sorted(table.seen), "penalty": table.penalty, "steps": steps,
        "turn": len(turns), "last": list(table.history[-1]) if turns else [], "decision": decision,
    }
