"""Fit the 'strategic' policy to the rollout solver's evaluations.

python -m take5.opponents.fit --seconds 40

The solver plays itself, scoring every card in hand. Each card's score relative
to its hand's average is then regressed on card_features, separately for each
hand size. Running it again with --base strategic --mix strong improves on the
previous fit (approximate policy iteration).
"""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ..game.engine import play_round
from ..game.rng import derive_seed
from ..solver.rollout import Budget, RolloutSolver
from .policies import FEATURES, WEIGHTS_FILE, card_features, public_counts

TRAIN_SEED = 77  # tournaments use other seed streams


class _Recorder:
    name = "recorder"

    def __init__(self, solver, log):
        self.solver, self.log = solver, log

    def start_round(self, seed):
        self.solver.start_round(seed)
        self.rng = np.random.default_rng(seed)

    def choose_card(self, obs):
        n = len(obs.hand)
        if n == 1:
            return obs.hand[0]
        d = self.solver.decide_card(obs)
        score = {c.action: c.expected for c in d.candidates}
        hand = np.array(obs.hand, dtype=np.int64)
        public, x = public_counts(obs.seen_mask()), np.empty((n, FEATURES))
        for i in range(n):
            card_features(obs.table(), i, hand, n, public, obs.players - 1, x[i])
        y = np.array([score[c] for c in obs.hand])
        self.log.append((n, x - x.mean(0), y - y.mean()))
        return int(self.rng.choice(hand)) if self.rng.random() < 0.1 else d.action

    def choose_row(self, obs, card, pending):
        return self.solver.choose_row(obs, card, pending)


def _collect(args):
    worker, seconds, rollouts, base, mix = args
    log, k, end = [], 0, time.time() + seconds
    while time.time() < end:
        players = (2, 3, 4, 4, 5, 6, 8, 10)[k % 8]
        agents = [_Recorder(RolloutSolver(Budget(rollouts, stages=1), mix, base, guesses=0), log)
                  for _ in range(players)]
        play_round(agents, derive_seed(TRAIN_SEED, worker, k))
        k += 1
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--rollouts", type=int, default=1500)
    p.add_argument("--base", default="careful")
    p.add_argument("--mix", default="basic")
    a = p.parse_args()
    with mp.get_context("spawn").Pool() as pool:
        n = pool._processes
        logs = pool.map(_collect, [(w, a.seconds, a.rollouts, a.base, a.mix) for w in range(n)])
    data = [d for log in logs for d in log]
    weights = np.zeros((11, FEATURES))
    for n in range(2, 11):
        rows = [d for d in data if d[0] == n]
        x, y = np.vstack([d[1] for d in rows]), np.concatenate([d[2] for d in rows])
        scale = x.std(0) + 1e-9
        z = x / scale
        weights[n] = np.linalg.solve(z.T @ z + 1e-3 * len(z) * np.eye(FEATURES), z.T @ y) / scale
        print(f"{n:2d} cards: {len(rows)} decisions, R2 {1 - np.var(y - x @ weights[n]) / np.var(y):.2f}")
    np.savetxt(WEIGHTS_FILE, weights, fmt="%.6g")
    # Compiled code bakes the weights in, so drop Numba's caches.
    for f in Path(__file__).parents[1].rglob("__pycache__/*.nb*"):
        f.unlink()


if __name__ == "__main__":
    main()
