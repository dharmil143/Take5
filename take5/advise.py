"""Ask the solver about a position.

python -m take5.advise --players 4 --rows "12 14 15 / 37 / 43 44 / 58 61" --hand "3 9 45 62 68"
"""
import argparse
import re

from .game.engine import Observation
from .solver.explain import explain
from .solver.rollout import BUDGETS, RolloutSolver


def _cards(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text))


def main() -> None:
    p = argparse.ArgumentParser(description="Recommend a card for a Take 5 position.")
    p.add_argument("--rows", required=True, help="four rows separated by /, each left to right")
    p.add_argument("--hand", required=True)
    p.add_argument("--players", type=int, required=True)
    p.add_argument("--gone", default="", help="cards collected earlier this round")
    p.add_argument("--budget", choices=BUDGETS, default="deep")
    a = p.parse_args()
    rows = tuple(_cards(r) for r in a.rows.split("/"))
    seen = frozenset(c for r in rows for c in r) | set(_cards(a.gone))
    try:
        obs = Observation(rows=rows, hand=tuple(sorted(_cards(a.hand))), seen=seen, players=a.players)
        print(explain(RolloutSolver(a.budget).decide_card(obs)))
    except ValueError as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
