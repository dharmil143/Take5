"""Local web server: python -m take5.web.server

Standard library only. Listens on this computer alone.
"""
from __future__ import annotations

import argparse
import errno
import json
import re
import threading
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .session import Game, advise

STATIC = Path(__file__).with_name("static")
FILES = {
    "/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
    "/tokens.css": ("tokens.css", "text/css"), "/base.css": ("base.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    # Only used when the page is hosted without this server:
    "/worker.js": ("worker.js", "text/javascript"), "/engine.js": ("engine.js", "text/javascript"),
    "/weights.js": ("weights.js", "text/javascript"),
}
MAX_BODY = 64 * 1024
MAX_GAMES = 50


class App:
    def __init__(self, record_to: Path):
        self.record_to = record_to
        self.games: OrderedDict[str, Game] = OrderedDict()
        self.lock = threading.Lock()  # the engine is fast; one request at a time is enough

    def handle(self, method: str, path: str, body: dict):
        with self.lock:
            if method == "POST" and path == "/api/advise":
                return advise(body)
            if method == "POST" and path == "/api/game":
                game = Game(body.get("players"), body.get("level"),
                            self.record_to if body.get("record") is True else None)
                self.games[game.id] = game
                while len(self.games) > MAX_GAMES:
                    self.games.popitem(last=False)
                return {"state": game.state()}
            m = re.fullmatch(r"/api/game/([\w-]+)(?:/(play|row|next|hint))?", path)
            if not m or (method == "GET") != (m[2] is None):
                raise LookupError("Not found.")
            game = self.games.get(m[1])
            if game is None:
                raise LookupError("That game has ended. Start a new one.")
            if m[2] == "hint":
                return {"decision": game.hint()}
            turn = None
            if m[2] == "play":
                turn = game.play(body.get("card"))
            elif m[2] == "row":
                turn = game.choose_row(body.get("row"))
            elif m[2] == "next":
                game.next_round()
            return {"state": game.state(), "turn": turn}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64  # the default of 5 drops connections when pages load together


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status: int, data: bytes, kind: str):
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status: int, value):
            self._send(status, json.dumps(value).encode(), "application/json")

        def _local(self) -> bool:
            """Refuse other sites reaching this server through the browser."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            return host in ("127.0.0.1", "localhost") and (
                origin is None or origin == f"http://{self.headers.get('Host')}")

        def _api(self, method: str):
            try:
                body = {}
                if method == "POST":
                    size = int(self.headers.get("Content-Length") or 0)
                    if not 0 <= size <= MAX_BODY:
                        self.close_connection = True
                        return self._json(413, {"error": "That request is too large."})
                    body = json.loads(self.rfile.read(size) or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("Expected a JSON object.")
                self._json(200, app.handle(method, self.path, body))
            except LookupError as e:
                self._json(404, {"error": str(e.args[0])})
            except (ValueError, TypeError) as e:
                self._json(400, {"error": str(e)})

        def do_GET(self):
            if not self._local():
                return self._json(403, {"error": "Local use only."})
            path = self.path.split("?")[0]
            if path in FILES:
                name, kind = FILES[path]
                data = (STATIC / name).read_bytes()
                if path == "/":
                    data = data.replace(b'"take5-engine" content="browser"', b'"take5-engine" content="server"')
                return self._send(200, data, kind)
            self._api("GET")

        def do_POST(self):
            if not self._local():
                return self._json(403, {"error": "Local use only."})
            self._api("POST")

    return Handler


def warm_up() -> None:
    """Compile the solver now so the first move is quick."""
    game = Game(3, "hard", seed=1)
    for _ in range(2):
        game.hint()
        game.play(game.hands[0][0])
        if game.phase == "row":
            game.hint()
            game.choose_row(0)
    advise({"players": 2, "rows": [[20], [30], [40], [50]], "hand": [10, 60],
            "turns": [{"cards": [10, 70]}]})


def main() -> None:
    p = argparse.ArgumentParser(description="Play Take 5 against the solver in your browser.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    p.add_argument("--records", type=Path, default=Path("data/human_games.jsonl"),
                   help="where games are saved when a player opts in")
    a = p.parse_args()
    try:
        server = Server(("127.0.0.1", a.port), make_handler(App(a.records)))
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        p.error(f"port {a.port} is in use, perhaps by Take 5 in another window. "
                f"Stop that one, or add --port {a.port + 1}.")
    print("Preparing the solver (the first time takes a little longer)...", flush=True)
    warm_up()
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Take 5 is ready at {url}  (Ctrl+C stops it)", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
