"""Duplicate-deal tournaments.

A strategy is measured by placing it in every seat of the same seeded games
against the same field. Deals and each seat's random stream depend only on the
game seed, never on the strategy. Seats within a game are correlated, so
statistics treat the game seed as the independent unit.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from ..game.engine import play_game
from ..game.rng import derive_seed
from ..opponents.policies import POLICIES, PolicyAgent
from ..solver.rollout import BUDGETS, Budget, RolloutSolver

MIXED = ("random", "greedy", "careful", "planner")


def make_agent(name: str):
    """A policy name, or 'rollout-<budget>' with optional settings, for example
    'rollout-500+guesses=16+slip=0.3+mix=strong+base=strategic'."""
    if name in POLICIES:
        return PolicyAgent(name)
    head, *extra = name.split("+")
    kind, _, budget = head.partition("-")
    if kind != "rollout":
        raise ValueError(f"unknown strategy {name!r}")
    b = BUDGETS[budget] if budget in BUDGETS else Budget(int(budget))
    casts = {"guesses": int, "slip": float, "mix": str, "base": str}
    opts = {k: casts[k](v) for k, v in (e.split("=") for e in extra)}
    return RolloutSolver(b, name=name, **opts)


def field_names(field: str, count: int, seed: int) -> list[str]:
    if field == "mixed":
        rng = np.random.default_rng(derive_seed(seed, 3))
        return [MIXED[i] for i in rng.integers(len(MIXED), size=count)]
    return [field] * count


class _Timed:
    def __init__(self, agent):
        self.agent, self.name = agent, agent.name
        self.seconds, self.calls = 0.0, 0

    def start_round(self, seed):
        self.agent.start_round(seed)

    def choose_card(self, obs):
        t = time.perf_counter()
        c = self.agent.choose_card(obs)
        self.seconds += time.perf_counter() - t
        self.calls += 1
        return c

    def choose_row(self, obs, card, pending):
        return self.agent.choose_row(obs, card, pending)


def _job(args):
    strategy, field, players, seed = args
    out = []
    me = _Timed(make_agent(strategy))
    others = [make_agent(n) for n in field_names(field, players - 1, seed)]
    for seat in range(players):
        if seat == 0 or strategy != field:  # copies of itself: every seating is the same game
            totals, rounds = play_game(others[:seat] + [me] + others[seat:], seed)
        mine = totals[seat]
        best = min(totals)
        ahead = sum(t < mine for t in totals)
        tied = sum(t == mine for t in totals)
        out.append((mine, 1 / tied if mine == best else 0.0, ahead + (tied + 1) / 2,
                    [r[seat] for r in rounds]))
    return strategy, field, players, seed, out, me.seconds, me.calls


@dataclass
class Result:
    strategy: str
    field: str
    players: int
    games: int
    per_round: float
    per_round_ci: float
    per_game: float
    per_game_ci: float
    win_rate: float
    win_rate_ci: float
    finish: float
    round_p95: float
    round_worst5: float
    round_max: int
    ms_per_decision: float
    vs_reference: float = 0.0  # paired per-round difference; negative is better
    vs_reference_ci: float = 0.0


def _ci(x):
    return float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x)))


def _per_round(jobs):
    """Ratio estimate of penalty per round, with per-seed influence values."""
    pen = np.array([sum(sum(g[3]) for g in j[4]) for j in jobs], float)
    cnt = np.array([sum(len(g[3]) for g in j[4]) for j in jobs], float)
    ratio = pen.sum() / cnt.sum()
    return ratio, (pen - ratio * cnt) / cnt.mean()


def summarise(jobs, reference=None) -> Result:
    jobs = sorted(jobs, key=lambda j: j[3])
    strategy, field, players = jobs[0][:3]
    ratio, infl = _per_round(jobs)
    game = np.array([np.mean([g[0] for g in j[4]]) for j in jobs])
    win = np.array([np.mean([g[1] for g in j[4]]) for j in jobs])
    rounds = np.sort([r for j in jobs for g in j[4] for r in g[3]])
    res = Result(
        strategy, field, players, len(jobs) * players, float(ratio), _ci(infl),
        float(game.mean()), _ci(game), float(win.mean()), _ci(win),
        float(np.mean([g[2] for j in jobs for g in j[4]])),
        float(np.percentile(rounds, 95)), float(rounds[-max(1, len(rounds) // 20):].mean()),
        int(rounds[-1]), 1000 * sum(j[5] for j in jobs) / sum(j[6] for j in jobs),
    )
    if reference:
        reference = sorted(reference, key=lambda j: j[3])
        assert [j[3] for j in reference] == [j[3] for j in jobs]
        r0, i0 = _per_round(reference)
        res.vs_reference, res.vs_reference_ci = float(ratio - r0), _ci(infl - i0)
    return res


def run(strategies, fields, player_counts, seeds, first_seed=0, workers=None):
    """First strategy is the reference for paired differences."""
    results = []
    with mp.get_context("spawn").Pool(workers or os.cpu_count()) as pool:
        for players in player_counts:
            for field in fields:
                tasks = [(s, field, players, first_seed + k) for s in strategies for k in range(seeds)]
                done: dict[str, list] = {s: [] for s in strategies}
                for j in pool.imap_unordered(_job, tasks, chunksize=4):
                    done[j[0]].append(j)
                block = [summarise(done[s], done[strategies[0]] if s != strategies[0] else None)
                         for s in strategies]
                print_block(block)
                results += block
    return results


def print_block(block):
    b = block[0]
    print(f"\n{b.players} players, field: {b.field}, {b.games} games per strategy "
          f"(an average player wins {1 / b.players:.0%})")
    print(f"{'strategy':<24}{'pts/round':>14}{'vs ' + b.strategy:>18}{'pts/game':>14}{'win rate':>16}"
          f"{'finish':>8}{'p95':>6}{'worst5%':>9}{'max':>5}{'ms':>8}")
    for r in block:
        diff = "-" if r is b else f"{r.vs_reference:+.2f} ± {r.vs_reference_ci:.2f}"
        print(f"{r.strategy:<24}{f'{r.per_round:.2f} ± {r.per_round_ci:.2f}':>14}{diff:>18}"
              f"{f'{r.per_game:.1f} ± {r.per_game_ci:.1f}':>14}"
              f"{f'{r.win_rate:.1%} ± {r.win_rate_ci:.1%}':>16}{r.finish:8.2f}{r.round_p95:6.0f}"
              f"{r.round_worst5:9.1f}{r.round_max:5d}{r.ms_per_decision:8.2f}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Compare strategies on identical seeded games.")
    p.add_argument("--strategies", nargs="+", default=["greedy", "random", "careful", "planner", "rollout-quick"])
    p.add_argument("--fields", nargs="+", default=["mixed"])
    p.add_argument("--players", nargs="+", type=int, default=[4])
    p.add_argument("--seeds", type=int, default=250, help="games = seeds x players (one per seat)")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int)
    p.add_argument("--json", help="write results to this file")
    a = p.parse_args()
    if a.seeds < 2:
        p.error("--seeds must be at least 2")
    results = run(a.strategies, a.fields, a.players, a.seeds, a.first_seed, a.workers)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"first_seed": a.first_seed, "results": [asdict(r) for r in results]}, f, indent=1)


if __name__ == "__main__":
    main()
