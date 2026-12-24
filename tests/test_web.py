import json
import random
import threading
import urllib.error
import urllib.request

import pytest

from take5.web.server import App, Server, make_handler
from take5.web.session import Game, advise

START = {"players": 3, "rows": [[20], [40], [60], [80]], "hand": [5, 45, 90], "gone": [], "turns": []}


@pytest.mark.parametrize("players,seed", [(2, 1), (4, 2), (10, 3)])
def test_full_game(players, seed, tmp_path):
    path = tmp_path / "games.jsonl"
    game, rnd = Game(players, "easy", path, seed), random.Random(seed)
    chose_row = False
    while game.phase != "over":
        if game.phase == "card":
            before = game.state()
            assert len(before["hand"]) == 11 - before["turn"]
            turn = game.play(rnd.choice(before["hand"])["n"])
            assert len(turn["cards"]) == players
        elif game.phase == "row":
            chose_row = True
            assert game.table.queue[0] == 0
            game.choose_row(rnd.randrange(4))
        else:
            game.next_round()
        for r in game.table.rows:
            assert 1 <= len(r) <= 5 and r == sorted(r)
    assert chose_row and max(game.scores()) >= 66
    saved = json.loads(path.read_text())
    assert [sum(r["penalty"][s] for r in saved["rounds"]) for s in range(players)] == saved["scores"]
    # The saved record replays through the advisor's table to the same score.
    last = saved["rounds"][-1]
    out = advise({"players": players, "rows": last["rows"], "hand": last["hands"][0],
                  "turns": last["turns"]})
    assert out["phase"] == "done" and out["penalty"] == last["penalty"]


def test_state_hides_other_hands():
    game = Game(4, "easy", seed=4)
    text = json.dumps(game.state())
    assert set(game.state()) == {"id", "phase", "level", "round", "turn", "limit", "recording", "rows",
                                 "hand", "played", "waiting", "players"}
    assert str(sorted(game.hands[1])) not in text
    assert "seed" not in text


def test_illegal_moves_change_nothing():
    game = Game(4, "easy", seed=4)
    before = game.state()
    for bad in (lambda: game.play(game.hands[1][0]), lambda: game.play(None),
                lambda: game.choose_row(0), game.next_round):
        with pytest.raises(ValueError):
            bad()
    assert game.state() == before


def test_not_recorded_unless_asked(tmp_path):
    app = App(tmp_path / "g.jsonl")
    s = app.handle("POST", "/api/game", {"players": 2, "level": "easy"})["state"]
    assert s["recording"] is False


def test_advisor_tracks_turns_and_row_choices():
    first = advise(START)
    assert first["phase"] == "card" and first["decision"]["action"] in START["hand"]
    low = {**START, "turns": [{"cards": [5, 41, 81], "row": None}]}
    out = advise(low)
    assert (out["phase"], out["waiting"], out["decision"]["kind"]) == ("row", 0, "row")
    low["turns"][0]["row"] = 1
    out = advise(low)
    assert [[c["n"] for c in r["cards"]] for r in out["rows"]] == [[20], [5], [60], [80, 81]] or \
           [[c["n"] for c in r["cards"]] for r in out["rows"]] == [[20, 41], [5], [60], [80, 81]]
    assert out["penalty"] == [3, 0, 0] and out["phase"] == "card"
    theirs = advise({**START, "turns": [{"cards": [45, 6, 81]}]})
    assert (theirs["phase"], theirs["waiting"], theirs["decision"]) == ("row", 1, None)


@pytest.mark.parametrize("change,words", [
    ({"players": 1}, "2 and 10"), ({"rows": [[20], [40], [60]]}, "four rows"),
    ({"rows": [[20, 10], [40], [60], [80]]}, "low to high"), ({"rows": [[], [40], [60], [80]]}, "Row 1"),
    ({"hand": [20]}, "twice"), ({"hand": [105]}, "not a card"), ({"hand": []}, "between 1 and 10"),
    ({"hand": "5"}, "list"), ({"turns": [{"cards": [5, 41]}]}, "one card from each"),
    ({"turns": [{"cards": [6, 41, 81]}]}, "not in your hand"),
    ({"turns": [{"cards": [45, 90, 81]}]}, "already accounted"),
    ({"turns": [{"cards": [45, 81, 81]}]}, "already accounted"),
])
def test_advisor_explains_bad_input(change, words):
    with pytest.raises(ValueError, match=words):
        advise({**START, **change})


def test_http(tmp_path):
    server = Server(("127.0.0.1", 0), make_handler(App(tmp_path / "g.jsonl")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def call(path, body=None, headers=None):
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data, headers or {})) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    assert call("/")[0] == 200
    status, raw = call("/api/game", {"players": 4, "level": "easy"})
    game = json.loads(raw)["state"]
    assert status == 200
    status, raw = call(f"/api/game/{game['id']}/play", {"card": game["hand"][9]["n"]})
    assert status == 200 and json.loads(raw)["turn"]["steps"]
    assert call(f"/api/game/{game['id']}/play", {"card": 999})[0] == 400
    assert call("/api/game/nope")[0] == 404
    assert call("/../session.py")[0] == 404
    assert call("/api/advise", b"{not json")[0] == 400
    assert call("/api/advise", START, {"Origin": "http://evil.example"})[0] == 403
    assert call("/", None, {"Host": "evil.example"})[0] == 403
    server.shutdown()
