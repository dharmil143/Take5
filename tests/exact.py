"""Independent exact dynamic programme for tiny decks.

Written without the compiled kernel so it can check it. Assumes opponents play
uniformly at random, in which case their joint cards are a uniform subset of
the unseen cards, and that opponents capture the cheapest row.
"""
from functools import lru_cache
from itertools import combinations


def bulls(c):
    return 7 if c == 55 else 5 if c % 11 == 0 else 3 if c % 10 == 0 else 2 if c % 5 == 0 else 1


def step(rows, card):
    """All (cost, rows) results of placing a card; several only if too low."""
    below = [r for r in rows if r[0] < card]
    if below:
        r = max(below)
        rest = [x for x in rows if x is not r]
        if r[1] < 5:
            return [(0, tuple(sorted(rest + [(card, r[1] + 1, r[2] + bulls(card))])))]
        return [(r[2], tuple(sorted(rest + [(card, 1, bulls(card))])))]
    return [(r[2], tuple(sorted([x for x in rows if x is not r] + [(card, 1, bulls(card))])))
            for r in rows]


def cheapest(options, rows):
    k = min(range(4), key=lambda i: (rows[i][2], -rows[i][0]))
    return options[k] if len(options) > 1 else options[0]


def make_solver(opponents):
    @lru_cache(maxsize=None)
    def value(rows, hand, unseen):
        return min(q(rows, hand, unseen, c) for c in hand) if hand else 0.0

    @lru_cache(maxsize=None)
    def q(rows, hand, unseen, card):
        rest = tuple(c for c in hand if c != card)
        total = count = 0
        for opp in combinations(unseen, opponents):
            left = tuple(c for c in unseen if c not in opp)

            def go(rows, todo, cost):
                if not todo:
                    return cost + value(rows, rest, left)
                options = step(rows, todo[0])
                if todo[0] != card:
                    return go(cheapest(options, rows)[1], todo[1:], cost)
                return min(go(r, todo[1:], cost + k) for k, r in options)

            total += go(rows, sorted(opp + (card,)), 0)
            count += 1
        return total / count

    return value, q
