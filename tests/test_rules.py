import random

import numpy as np
import pytest

from take5.game.engine import Observation, deal, place_card, play_game, play_round
from take5.game.kernel import BULLS, place, target_row
from take5.opponents.policies import POLICIES, PolicyAgent

from exact import step


def table(rows):
    return np.array([(r[-1], len(r), sum(BULLS[c] for c in r)) for r in rows], dtype=np.int64)


def never():
    raise AssertionError("no row choice expected")


def test_bullheads():
    assert BULLS.sum() == 171
    assert [BULLS[c] for c in (1, 5, 10, 11, 55, 100, 104)] == [1, 2, 3, 5, 7, 3, 1]


def test_amigo_rulebook_example():
    rows = [[12], [37], [43], [58]]
    for c in (14, 15, 44, 61):
        assert place_card(rows, c, never) == 0
    assert rows == [[12, 14, 15], [37], [43, 44], [58, 61]]
    costs = [place_card(rows, c, never) for c in (21, 26, 30, 36)]
    assert costs == [0, 0, 1 + 1 + 2 + 1 + 1, 0]
    assert rows[0] == [30, 36]
    assert place_card(rows, 3, lambda: 1) == 1
    for c in (9, 68, 83):
        assert place_card(rows, c, never) == 0
    assert rows == [[30, 36], [3, 9], [43, 44], [58, 61, 68, 83]]


def test_hasbro_rulebook_example():
    rows = [[43], [12], [37], [45]]
    for c in (44, 46, 58, 72):
        place_card(rows, c, never)
    assert place_card(rows, 9, lambda: 2) == 1
    assert [place_card(rows, c, never) for c in (16, 78, 80)] == [0, 0, 6]


def test_three_implementations_agree():
    rnd = random.Random(0)
    for _ in range(3000):
        deck = rnd.sample(range(1, 105), 30)
        rows = [[c] for c in deck[:4]]
        for c in deck[4:]:
            choice = rnd.randrange(4)
            t = table(rows)
            key = tuple(sorted(tuple(int(x) for x in r) for r in t))
            low = target_row(t, c) < 0
            cost = place_card(rows, c, lambda: choice)
            assert place(t, c, choice) == cost
            assert (t == table(rows)).all()
            after = tuple(sorted(tuple(int(x) for x in r) for r in t))
            options = step(key, c)
            assert len(options) == (4 if low else 1)
            assert (cost, after) in options


def test_only_the_lowest_card_can_need_a_row_choice():
    rnd = random.Random(1)
    for _ in range(2000):
        cards = rnd.sample(range(1, 105), 14)
        rows = [[c] for c in cards[:4]]
        for i, c in enumerate(sorted(cards[4:])):
            place_card(rows, c, (lambda: rnd.randrange(4)) if i == 0 else never)


@pytest.mark.parametrize("players", [2, 4, 10])
def test_round_and_deal(players):
    hands, rows = deal(3, players)
    cards = [c for h in hands for c in h] + [r[0] for r in rows]
    assert len(set(cards)) == players * 10 + 4
    names = list(POLICIES)
    agents = [PolicyAgent(names[i % len(names)]) for i in range(players)]
    a = play_round(agents, 7)
    assert a == play_round(agents, 7)
    assert all(p >= 0 for p in a) and sum(a) <= 171


def test_game_stops_at_limit():
    totals, rounds = play_game([PolicyAgent("random") for _ in range(4)], 5)
    assert max(totals) >= 66
    before = [sum(r[s] for r in rounds[:-1]) for s in range(4)]
    assert max(before) < 66


def test_agents_receive_only_their_own_information():
    class Spy(PolicyAgent):
        def choose_card(self, obs):
            table_cards = {c for r in obs.rows for c in r}
            played = {c for t in obs.history for c in t}
            assert obs.seen == table_cards | played | (obs.seen - played - table_cards)
            assert len(obs.seen) == 4 + 4 * len(obs.history)
            assert len(obs.hand) == 10 - len(obs.history)
            return super().choose_card(obs)

    play_round([Spy("greedy") for _ in range(4)], 11)


@pytest.mark.parametrize("change", [
    {"hand": (12, 50)}, {"hand": (0,)}, {"rows": ((14, 12), (37,), (43,), (58,))},
    {"rows": ((12,), (37,), (43,))}, {"players": 1},
])
def test_invalid_positions_rejected(change):
    good = dict(rows=((12,), (37,), (43,), (58,)), hand=(5, 50), players=4,
                seen=frozenset({12, 14, 37, 43, 58}))
    Observation(**good)
    with pytest.raises(ValueError):
        Observation(**{**good, **change})
