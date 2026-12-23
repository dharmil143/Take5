"""Compiled rules.

A row is reduced to (end card, length, penalty sum): all that placement needs.
The table is an int64 array of shape (4, 3) with those columns.
"""
import numpy as np
from numba import njit

DECK = 104
ROWS = 4
ROW_CAP = 5
HAND = 10
END, LEN, PEN = 0, 1, 2


def bullheads(card: int) -> int:
    if card == 55:
        return 7
    if card % 11 == 0:
        return 5
    if card % 10 == 0:
        return 3
    if card % 5 == 0:
        return 2
    return 1


BULLS = np.array([0] + [bullheads(c) for c in range(1, DECK + 1)], dtype=np.int64)


@njit(cache=True)
def target_row(table, card):
    """Row the card must join, or -1 if it is below every row end."""
    best, best_end = -1, 0
    for j in range(ROWS):
        e = table[j, END]
        if best_end < e < card:
            best, best_end = j, e
    return best


@njit(cache=True)
def cheapest_row(table):
    """Fewest bullheads; ties go to the highest end card."""
    best = 0
    for j in range(1, ROWS):
        if table[j, PEN] < table[best, PEN] or (
            table[j, PEN] == table[best, PEN] and table[j, END] > table[best, END]
        ):
            best = j
    return best


@njit(cache=True)
def place(table, card, row_choice):
    """Place a card in-place and return the penalty its owner collects.

    row_choice matters only for a card below every row; -1 means cheapest.
    """
    j = target_row(table, card)
    cost = 0
    if j < 0:
        j = row_choice if row_choice >= 0 else cheapest_row(table)
        cost = table[j, PEN]
    elif table[j, LEN] == ROW_CAP:
        cost = table[j, PEN]
    else:
        table[j, END] = card
        table[j, LEN] += 1
        table[j, PEN] += BULLS[card]
        return 0
    table[j, END] = card
    table[j, LEN] = 1
    table[j, PEN] = BULLS[card]
    return cost
