"""The browser engine must agree with the Python reference, number for number."""
import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from take5.game.engine import Observation, deal, rows_table
from take5.game.rng import derive_seed
from take5.opponents.fit import JS_WEIGHTS, export_weights
from take5.opponents.policies import CAREFUL, GREEDY, STRATEGIC, public_counts, select
from take5.solver.rollout import Budget, RolloutSolver
from take5.web import session

HERE = Path(__file__).parent
BAD = [
    {"players": 1}, {"rows": [[20], [40], [60]]}, {"rows": [[20, 10], [40], [60], [80]]},
    {"rows": [[], [40], [60], [80]]}, {"hand": [20]}, {"hand": [105]}, {"hand": []}, {"hand": "5"},
    {"turns": [{"cards": [5, 41]}]}, {"turns": [{"cards": [6, 41, 81]}]},
    {"turns": [{"cards": [45, 90, 81]}]}, {"turns": [{"cards": [45, 81, 81]}]},
    {"turns": [{"cards": [5, 41, 81]}, {"cards": [45, 42, 82]}]},
]
START = {"players": 3, "rows": [[20], [40], [60], [80]], "hand": [5, 45, 90]}


def positions(rnd):
    """Random real rounds cut at random turns, as advisor requests."""
    for i in range(60):
        players = rnd.choice((2, 3, 4, 6, 10))
        hands, rows = deal(i, players)
        turns = []
        for t in range(rnd.randrange(10)):
            turns.append({"cards": [h[t] for h in rnd_hands(rnd, hands, i)], "row": rnd.randrange(4)})
        if turns and rnd.random() < 0.5:
            turns[-1]["row"] = None
        yield {"players": players, "rows": rows, "hand": hands[0], "gone": [], "turns": turns}


def rnd_hands(rnd, hands, i):
    return [random.Random(100 * i + s).sample(h, 10) for s, h in enumerate(hands)]


@pytest.fixture(scope="module")
def both():
    if not shutil.which("node"):
        pytest.skip("needs Node.js")
    rnd = random.Random(5)
    selects, chosen = [], []
    for _ in range(3000):
        cards = rnd.sample(range(1, 105), 60)
        rows, k = [], 0
        for _ in range(4):
            size = rnd.randint(1, 5)
            rows.append(sorted(cards[k:k + size]))
            k += size
        hand = cards[k:k + rnd.randint(2, 10)]
        seen = np.zeros(105, dtype=bool)
        seen[0] = True
        seen[cards[:k]] = True
        policy, opp = rnd.choice((GREEDY, CAREFUL, STRATEGIC)), rnd.randint(1, 9)
        table, public = rows_table(rows), public_counts(seen)
        chosen.append(int(select(policy, table, np.array(hand), len(hand), public, opp, np.zeros(1, np.uint64))))
        selects.append({"policy": policy, "table": table.ravel().tolist(), "hand": hand,
                        "public": public.tolist(), "opponents": opp})
    advice = [{"body": b, "rollouts": 1000} for b in positions(rnd)]
    advice += [{"body": {**START, **b}, "rollouts": 100} for b in BAD]
    bots, bot_moves = [], []
    for i in range(20):  # a solver opponent in a seat other than 0
        hands, rows = deal(900 + i, 4)
        seat, past = 1 + i % 3, tuple(tuple(r) for r in rows)
        table = session.Table(rows, 4)
        cards = [h.pop(4) for h in hands]
        table.reveal(cards)
        while table.queue:
            table.place_next(0)
        solver = RolloutSolver(Budget(1000))
        solver.start_round(derive_seed(i))
        bot_moves.append(solver.decide_card(table.observe(hands[seat], seat)).action)
        bots.append({"rollouts": 1000, "seed": str(derive_seed(i)), "obs": {
            "rows": table.rows, "hand": hands[seat], "seen": sorted(table.seen), "players": 4,
            "history": [[cards[seat]] + [c for s, c in enumerate(cards) if s != seat]], "pastRows": [past]}})
    games = [{"players": 2, "level": "easy", "seed": 1}, {"players": 10, "level": "medium", "seed": 2},
             {"players": 4, "level": "hard", "seed": 3}]
    run = subprocess.run(["node", str(HERE / "port.mjs")], text=True, capture_output=True, check=False,
                         input=json.dumps({"selects": selects, "advice": advice, "bots": bots, "games": games}))
    assert run.returncode == 0, run.stderr
    return {"js": json.loads(run.stdout), "selects": chosen, "advice": advice, "bots": bot_moves}


def test_weights_file_is_current():
    assert JS_WEIGHTS.read_text() == export_weights()


def test_policies_choose_the_same_cards(both):
    assert both["js"]["selects"] == both["selects"]


def test_advice_matches_number_for_number(both, monkeypatch):
    kinds = set()
    for case, js in zip(both["advice"], both["js"]["advice"]):
        monkeypatch.setattr(session, "ADVICE", Budget(case["rollouts"]))
        try:
            py = session.advise(case["body"])
        except ValueError as e:
            kinds.add("error")
            assert js == {"error": str(e)}
            continue
        d, e = py.pop("decision"), js.pop("decision")
        assert json.loads(json.dumps(py)) == js
        if d is None:
            assert e is None
            continue
        kinds.add(d["kind"])
        assert (d["kind"], d["action"]) == (e["kind"], e["action"])
        a = {c["action"]: c for c in d["candidates"]}
        b = {c["action"]: c for c in e["candidates"]}
        assert a.keys() == b.keys()
        for k in a:
            for f in ("expected", "now", "later", "risk", "behind", "error"):
                assert a[k][f] == pytest.approx(b[k][f], abs=1e-9)
    assert kinds == {"card", "row", "error"}


def test_solver_opponents_choose_the_same_cards(both):
    assert both["js"]["bots"] == both["bots"]


def test_browser_games_replay_under_python_rules(both, monkeypatch):
    monkeypatch.setattr(session, "ADVICE", Budget(100))
    for g in both["js"]["games"]:
        assert max(g["scores"]) >= 66
        for r in g["rounds"]:
            cards = [c for h in r["hands"] for c in h] + [x[0] for x in r["rows"]]
            assert len(set(cards)) == 10 * g["players"] + 4
            out = session.advise({"players": g["players"], "rows": r["rows"], "hand": r["hands"][0], "turns": r["turns"]})
            assert out["phase"] == "done" and out["penalty"] == r["penalty"]
        assert [sum(r["penalty"][s] for r in g["rounds"]) for s in range(g["players"])] == g["scores"]
