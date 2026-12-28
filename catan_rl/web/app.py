"""Flask app: JSON API for browser games plus the built frontend (web/dist).

Run: .venv-rl/bin/python -m catan_rl.web.app [--host 127.0.0.1] [--port 8765] [--deals on|talk|off] [--accents v1|v2]
     [--deal-rules va6|va6b]
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory

from catan_rl.voice import chat_text
from catan_rl.voice.reply import get_replier, start_replier
from catan_rl.voice.tabletalk import start_talker
from catan_rl.voice.profile import ACCENT_SETS
from catan_rl.voice.tts import get_tts, start_tts
from catan_rl.web.limits import NewGameLimiter, env_int, gzip_response, visitor_of
from catan_rl.web.session import (CHAT_MAX_CHARS, OPPONENTS, TEST_SEEDS, UX1_DEV_SEEDS, ChatRateLimited, GameSession,
                                  Store, is_test_seed)

ROOT = Path(__file__).resolve().parents[2]
SERVER_DEALS = "on"  # Spec VA6 win-rate gate PASS (docs/voice.md): the server's default for new games
SERVER_ACCENTS = "v2"  # Spec VA8c: the voices Yash picked, for new games on the server (the library's default is v1)
SERVER_DEAL_RULES = "va6b"  # Spec VA6b win-rate gate PASS (docs/voice.md): the deal rules of new games
log = logging.getLogger(__name__)


def _no_tts(line) -> None:
    """VA8: the hook of a game whose TTS hook-up failed (it stays text-only)."""


def create_app(store_dir=None, dist_dir=None, deals=None, tts="default", accents=None, deal_rules=None, challenges=False,
               manual_turns=False) -> Flask:
    """``deals``: the deals mode of new games that don't ask for one (None: ``CATAN_DEALS``, else off). ``tts``: the
    TTS service (Spec VA8; "default": the process's own, None while it was never started: text-only chat).
    ``accents``: the accent set of new games that don't ask for one (Spec VA8c; None: v1, the library's default).
    ``deal_rules``: Spec VA6b, the deal rules of new games that don't ask for them (None: ``CATAN_DEAL_RULES``, else
    va6)."""
    store = Store(Path(store_dir or os.environ.get("CATAN_WEB_STORE", ROOT / "runs" / "web_games")),
                  max_games=env_int("CATAN_MAX_GAMES"))
    limiter = NewGameLimiter(env_int("CATAN_NEW_GAMES_PER_HOUR"), env_int("CATAN_NEW_GAMES_PER_DAY"))
    dist = Path(dist_dir or os.environ.get("CATAN_WEB_DIST", ROOT / "web" / "dist")).resolve()  # Flask needs it absolute
    tts = get_tts() if tts == "default" else tts  # Spec VA8: the process's TTS service (None: text-only chat)
    app = Flask(__name__, static_folder=None)
    app.config["store"] = store
    app.config["deals"] = deals
    app.config["accents"] = accents
    app.config["deal_rules"] = deal_rules
    app.config["challenges"] = challenges
    app.config["manual_turns"] = manual_turns
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # every request body here is a few hundred bytes
    app.after_request(lambda r: gzip_response(request, r))

    def err(code: int, msg: str):
        r = jsonify({"error": msg})
        r.status_code = code
        return r

    def attach(s: GameSession, new: bool = False) -> None:
        """VA8: the game's new bot lines get synthesized right away. Talk output only: a failure leaves it text-only."""
        if tts is not None:
            try:
                tts.attach(s, new=new)
            except Exception:  # noqa: BLE001 - never a broken game over its voices
                log.exception("TTS attach failed for game %s; its chat stays text-only", s.gid)
                s.voice.on_line = _no_tts  # not retried on every request

    def session_or_404(gid: str) -> GameSession:
        s = store.get(gid)
        if s is None:
            abort(404)
        attach(s)
        return s

    @app.errorhandler(404)
    def _nf(_e):
        if request.path.startswith("/api/"):
            return err(404, "not found")
        return _index()

    @app.get("/api/meta")
    def meta():
        r = get_replier()
        return jsonify({"opponents": list(OPPONENTS), "seats": [0, 1, 2, 3], "reply_model": r.stats() if r else None,
                        "tts": tts.stats() if tts is not None else None})

    @app.post("/api/games")
    def new_game():
        body = request.get_json(silent=True) or {}
        seed = body.get("seed")
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little")  # UI games are not evals; never recorded
        elif not is_test_seed(seed):
            return err(400, "seed is test-only (" + ", ".join(f"{r.start}-{r.stop - 1}" for r in TEST_SEEDS) + ")")
        test_devs = body.get("seed") is not None and seed in UX1_DEV_SEEDS  # Spec UX1: explicit test seeds only
        # quiet mode (Spec VA4): the body's flag, else the voice panel's cookie, so a new game starts the way you left it
        quiet = body.get("quiet", request.cookies.get("catan_voice_quiet") == "1")
        if not isinstance(quiet, bool):
            return err(400, "quiet must be true or false")
        deals = body.get("deals")  # Spec VA6: on, talk or off for this game (none: the server's default)
        if deals is None:
            deals = app.config["deals"]
        if deals is not None and deals not in ("on", "talk", "off"):
            return err(400, "deals must be on, talk or off")
        accents = body.get("accents")  # Spec VA8c: v1 or v2 (none: the server's)
        if accents is None:
            accents = app.config["accents"]
        if accents is not None and accents not in ACCENT_SETS:
            return err(400, "accents must be v1 or v2")
        deal_rules = body.get("deal_rules")  # Spec VA6b: va6 or va6b for this game (none: the server's default)
        if deal_rules is None:
            deal_rules = app.config["deal_rules"]
        if deal_rules is not None and deal_rules not in ("va6", "va6b"):
            return err(400, "deal_rules must be va6 or va6b")
        try:
            s = GameSession(os.urandom(8).hex(), seed, int(body.get("human_seat", 0)),
                            list(body.get("opponents", ["L2", "L2", "L2"])), quiet=quiet, deals=deals, accents=accents,
                            test_devs=test_devs, deal_rules=deal_rules)
        except (ValueError, TypeError) as e:
            return err(400, str(e))
        refused = limiter.refuse(visitor_of(request))  # only a valid request counts
        if refused:
            return err(429, refused)
        store.put(s)
        attach(s, new=True)  # VA8: the greetings too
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
            s.challenges = app.config["challenges"]
            s.manual_turns = app.config["manual_turns"]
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
                    if s.threat_pending():  # VA6b: the answer to a bot's threat at its 7
                        s.answer_threat_human(kind == "accept")
                    else:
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
            if s.chat_note:  # VA5d: no bot could answer this line; the chat panel shows why
                out["chat_note"] = s.chat_note
            return jsonify(out)

    @app.post("/api/games/<gid>/parse")
    def parse_offer(gid):
        """The offer a chat line would make {text} -> {offer: {give, get, to, text} or null}. Stores nothing, sends
        nothing, never changes the game (Spec VA5). VA5d: the text is cleaned and measured exactly as /chat does."""
        s = session_or_404(gid)
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            return err(400, "JSON body with text required")
        text = chat_text.clean(body["text"])
        if not text:
            return err(400, "empty message")
        if len(text) > CHAT_MAX_CHARS:
            return err(400, f"message longer than {CHAT_MAX_CHARS} characters")
        with s.lock:
            return jsonify({"offer": s.parse_offer(text)})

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

    @app.get("/api/games/<gid>/tts/<int:line_id>")
    def tts_line(gid, line_id):
        """A bot line's audio (Spec VA8): a WAV for a bot line in this game's stored chat, 404 for anything else, and 204
        when it has no audio within tts.WAIT_S (TTS off, still loading, failed or slow): the browser then uses text
        timing. What is spoken is the stored line's text only."""
        s = session_or_404(gid)
        # a snapshot, without the session lock (a reply or an AI step may hold it for seconds); stored lines never change
        line = next((x for x in list(s.voice.chat) if x["id"] == line_id and x["kind"] == "bot"), None)
        if line is None:
            abort(404)
        data = None
        if tts is not None and s.voice.on_line is not _no_tts:
            try:
                data = tts.audio(s.gid, line_id, line["text"], tts.voices_for(s).get(line["color"]))
            except Exception:  # noqa: BLE001 - no audio for this line: the browser uses text timing
                log.exception("TTS failed for line %s of game %s", line_id, s.gid)
        if data is None:
            return Response(status=204)
        return Response(data, mimetype="audio/wav", headers={"Cache-Control": "no-store"})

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
    ap.add_argument("--port", type=int, default=int(os.environ.get("CATAN_WEB_PORT") or os.environ.get("PORT") or "8765"))
    ap.add_argument("--store", default=None)
    ap.add_argument("--dist", default=None, help="built frontend dir (default env CATAN_WEB_DIST or web/dist)")
    ap.add_argument("--deals", default=os.environ.get("CATAN_DEALS", SERVER_DEALS),
                    help=f"deals in new games (Spec VA6): on, talk or off (default env CATAN_DEALS or {SERVER_DEALS})")
    ap.add_argument("--accents", default=os.environ.get("CATAN_ACCENTS", SERVER_ACCENTS),
                    help=f"accent set of new games (Spec VA8c): v1 or v2 (default env CATAN_ACCENTS or {SERVER_ACCENTS})")
    ap.add_argument("--deal-rules", default=os.environ.get("CATAN_DEAL_RULES", SERVER_DEAL_RULES),
                    help=f"deal rules in new games (Spec VA6b): va6 or va6b (default env CATAN_DEAL_RULES or "
                         f"{SERVER_DEAL_RULES})")
    a = ap.parse_args()
    if a.deals not in ("on", "talk", "off"):
        ap.error("--deals (or CATAN_DEALS) must be on, talk or off")
    if a.accents not in ACCENT_SETS:
        ap.error("--accents (or CATAN_ACCENTS) must be v1 or v2")
    if a.deal_rules not in ("va6", "va6b"):
        ap.error("--deal-rules (or CATAN_DEAL_RULES) must be va6 or va6b")
    start_talker()  # opt-in chat model (env CATAN_TALKER_ADAPTER=<converted adapter folder>); off otherwise
    replier = start_replier()  # background load of the local reply model (env CATAN_REPLY_MODEL; off disables)
    # VA8: the local voices, after the reply model loads (env CATAN_TTS=kokoro; off by default); VA8c: with set v2,
    # also the engines of its accent voices
    start_tts(after=replier, accents=a.accents)
    create_app(a.store, a.dist, deals=a.deals, accents=a.accents, deal_rules=a.deal_rules,
               challenges=os.environ.get("CATAN_CHALLENGES", "on") != "off",
               manual_turns=True).run(
        host=a.host, port=a.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
