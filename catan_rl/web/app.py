"""Flask app: JSON API for browser games plus the built frontend (web/dist).

Run: .venv-rl/bin/python -m catan_rl.web.app [--host 127.0.0.1] [--port 8765] [--deals on|talk|off]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory

from catan_rl.voice.reply import get_replier, start_replier
from catan_rl.web.session import (CHAT_MAX_CHARS, OPPONENTS, TEST_SEEDS, ChatRateLimited, GameSession, Store,
                                  is_test_seed)

ROOT = Path(__file__).resolve().parents[2]
SERVER_DEALS = "on"  # Spec VA6 win-rate gate PASS (docs/voice.md): the server's default for new games


def seed_ranges_text() -> str:
    """The test-only seed ranges (``TEST_SEEDS``) as "a-b, c-d", touching ranges merged."""
    spans: list = []
    for r in sorted(TEST_SEEDS, key=lambda r: r.start):
        if spans and r.start <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], r.stop - 1)
        else:
            spans.append([r.start, r.stop - 1])
    return ", ".join(f"{a}-{b}" for a, b in spans)


def create_app(store_dir=None, dist_dir=None, deals=None) -> Flask:
    """``deals``: the deals mode of new games that don't ask for one (None: ``CATAN_DEALS``, else off)."""
    store = Store(Path(store_dir or os.environ.get("CATAN_WEB_STORE", ROOT / "runs" / "web_games")))
    dist = Path(dist_dir or os.environ.get("CATAN_WEB_DIST", ROOT / "web" / "dist")).resolve()  # Flask needs it absolute
    app = Flask(__name__, static_folder=None)
    app.config["store"] = store
    app.config["deals"] = deals

    def err(code: int, msg: str):
        r = jsonify({"error": msg})
        r.status_code = code
        return r

    def session_or_404(gid: str) -> GameSession:
        s = store.get(gid)
        if s is None:
            abort(404)
        return s

    @app.errorhandler(404)
    def _nf(_e):
        if request.path.startswith("/api/"):
            return err(404, "not found")
        return _index()

    @app.get("/api/meta")
    def meta():
        r = get_replier()
        return jsonify({"opponents": list(OPPONENTS), "seats": [0, 1, 2, 3], "reply_model": r.stats() if r else None})

    @app.post("/api/games")
    def new_game():
        body = request.get_json(silent=True) or {}
        seed = body.get("seed")
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little")  # UI games are not evals; never recorded
        elif not is_test_seed(seed):
            return err(400, f"seed is test-only ({seed_ranges_text()})")
        # quiet mode (Spec VA4): the body's flag, else the voice panel's cookie, so a new game starts the way you left it
        quiet = body.get("quiet", request.cookies.get("catan_voice_quiet") == "1")
        if not isinstance(quiet, bool):
            return err(400, "quiet must be true or false")
        deals = body.get("deals")  # Spec VA6: on, talk or off for this game (none: the server's default)
        if deals is None:
            deals = app.config["deals"]
        if deals is not None and deals not in ("on", "talk", "off"):
            return err(400, "deals must be on, talk or off")
        try:
            s = GameSession(os.urandom(8).hex(), seed, int(body.get("human_seat", 0)),
                            list(body.get("opponents", ["L2", "L2", "L2"])), quiet=quiet, deals=deals)
        except (ValueError, TypeError) as e:
            return err(400, str(e))
        store.put(s)
        return jsonify(s.payload())

    @app.get("/api/games/<gid>")
    def get_game(gid):
        s = session_or_404(gid)
        with s.lock:
            return jsonify(s.payload())

    def _check_version(s: GameSession, body) -> bool:
        return body.get("version") == s.version

    @app.post("/api/games/<gid>/action")
    def act(gid):
        s = session_or_404(gid)
        body = request.get_json(silent=True) or {}
        with s.lock:
            if not _check_version(s, body):
                return err(409, "stale version")
            try:
                s.apply_human(int(body.get("index", -1)))
            except PermissionError as e:
                return err(409, str(e))
            except (ValueError, TypeError) as e:
                return err(400, str(e))
            store.save(s)
            return jsonify(s.payload())

    @app.post("/api/games/<gid>/step")
    def step(gid):
        s = session_or_404(gid)
        body = request.get_json(silent=True) or {}
        n = max(1, min(int(body.get("n", 1)), 50))
        with s.lock:
            if not _check_version(s, body):
                return err(409, "stale version")
            if s.awaiting() != "ai":
                return err(409, "no AI move pending")
            for _ in range(n):
                s.step_ai()
                if s.awaiting() != "ai":
                    break
            store.save(s)
            return jsonify(s.payload())

    @app.post("/api/games/<gid>/trade")
    def trade(gid):
        """Player trades: {kind: offer (give, get, to?, promise?) | accept | reject | confirm (partner) | cancel}."""
        s = session_or_404(gid)
        body = request.get_json(silent=True) or {}
        kind = body.get("kind")
        with s.lock:
            if not _check_version(s, body):
                return err(409, "stale version")
            try:
                if kind == "offer":
                    s.offer_human(body.get("give"), body.get("get"), body.get("to"), body.get("promise"))
                elif kind in ("accept", "reject"):
                    s.respond_human(kind == "accept")
                elif kind in ("confirm", "cancel"):
                    s.confirm_human(body.get("partner") if kind == "confirm" else None)
                else:
                    return err(400, "kind must be offer, accept, reject, confirm or cancel")
            except PermissionError as e:
                return err(409, str(e))
            except (ValueError, TypeError) as e:
                return err(400, str(e))
            store.save(s)
            return jsonify(s.payload())

    @app.post("/api/games/<gid>/chat")
    def chat(gid):
        """The human's chat line {text}; may add one bot reply. Chat never changes the game."""
        s = session_or_404(gid)
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return err(400, "JSON body with text required")
        with s.lock:
            try:
                s.chat_human(body.get("text"))
            except ChatRateLimited as e:
                return err(429, str(e))
            except (ValueError, TypeError) as e:
                return err(400, str(e))
            store.save(s)
            out = s.payload()
            if s.offer_draft is not None:  # VA5: a typed offer only pre-fills the trade window; Offer sends it
                out["offer_draft"] = s.offer_draft
            return jsonify(out)

    @app.post("/api/games/<gid>/parse")
    def parse_offer(gid):
        """The offer a chat line would make {text} -> {offer: {give, get, to, text} or null}. Stores nothing, sends
        nothing, never changes the game (Spec VA5)."""
        s = session_or_404(gid)
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("text"), str) or not body["text"].strip():
            return err(400, "JSON body with text required")
        if len(body["text"]) > CHAT_MAX_CHARS:
            return err(400, f"message longer than {CHAT_MAX_CHARS} characters")
        with s.lock:
            return jsonify({"offer": s.parse_offer(" ".join(body["text"].split()))})

    @app.post("/api/games/<gid>/voice")
    def voice_mode(gid):
        """Quiet mode for this game {quiet: true|false} (Spec VA4). Talk only; never changes the game."""
        s = session_or_404(gid)
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("quiet"), bool):
            return err(400, "JSON body with quiet: true or false required")
        with s.lock:
            s.set_quiet(body["quiet"])
            store.save(s)
            return jsonify(s.payload())

    @app.post("/api/games/<gid>/idle")
    def idle(gid):
        """An idle nudge {version, level}: level 1, then 2 (from a different bot), at most 2 per turn, only while
        it is your turn. Returns the state, with the nudge line when it was allowed."""
        s = session_or_404(gid)
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return err(400, "JSON body with version and level required")
        with s.lock:
            try:
                line = s.nudge_human(body.get("version"), body.get("level"))
            except (ValueError, TypeError) as e:
                return err(400, str(e))
            if line is not None:
                store.save(s)
            return jsonify(s.payload())

    @app.get("/")
    def _index():
        if not (dist / "index.html").exists():
            return ("Frontend not built. Run scripts/play.sh (or: cd web && npm install && npm run build).", 503)
        return send_from_directory(dist, "index.html")

    @app.get("/<path:p>")
    def _static(p):
        if (dist / p).is_file():
            return send_from_directory(dist, p)
        abort(404)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CATAN_WEB_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CATAN_WEB_PORT", "8765")))
    ap.add_argument("--store", default=None)
    ap.add_argument("--dist", default=None, help="built frontend dir (default env CATAN_WEB_DIST or web/dist)")
    ap.add_argument("--deals", default=os.environ.get("CATAN_DEALS", SERVER_DEALS),
                    help=f"deals in new games (Spec VA6): on, talk or off (default env CATAN_DEALS or {SERVER_DEALS})")
    a = ap.parse_args()
    if a.deals not in ("on", "talk", "off"):
        ap.error("--deals (or CATAN_DEALS) must be on, talk or off")
    start_replier()  # background load of the local reply model (env CATAN_REPLY_MODEL; off disables)
    create_app(a.store, a.dist, deals=a.deals).run(host=a.host, port=a.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
