"""Spec VA5d: the chat fuzz harness (docs/voice.md, "VA5d corpus, labels and gate protocol").

Everything goes through the real Flask app (``create_app``, its test client, a temporary store). For each seed a game
is played to the end by a scripted human through the API, and the game is snapshotted the first time each state in
``STATES`` holds; ``quiet`` and ``resume`` are the main state in quiet mode and after a server restart. Then:

* ``independent``: every corpus message is sent once in every state; the bots' answer is removed before the next
  message, so no message depends on another (the session clock is reset too: the 1 s limit is the rapid pass's job);
* ``sequential``: the whole corpus in order into one game, nothing removed (the reply pools get used up);
* ``rapid``: back-to-back messages on the real clock, then a burst from threads at once;
* ``api_fuzz``: odd bodies, content types and game ids on ``/chat`` and ``/parse``.

Each send is checked: the HTTP status against the row's ``expect``, no 5xx and no ERROR log record, the game unchanged
(version, actions, open trade), no draft for a non-offer, every served reply line valid against its own intent, no
reply naming a resource, a dev card identity or a stolen card, and an answer (a bot line, a draft or an explicit
no-reply notice) for every accepted message. Leak probes resend the message with everyone else's hidden cards redealt
for each responder. Test-side state changes (removing replies, resetting the clock, redealing) touch the in-memory
session only between requests; every request itself is a real one. Talk never changes moves, so none of this can.

VA6 deals (PM decision 2026-12-13 20:50): the games run in either deals mode (``run(deals=...)``; the rerun script runs
both). VA6's deal and gift lines are hooked and revalidated like every reply line. A gift request (the corpus's
``gift`` label) may get one draft, the counter trade of the bot that answered it, and a gift answer may name the
resources public then: the ones in your own message and in that counter (``names_hidden``). Nothing else is relaxed.
"""
from __future__ import annotations

import contextlib
import json
import logging
import random
import re
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

from catanatron.models.player import Color

from catan_rl.trade import rules as TR
from catan_rl.voice import chat_text
from catan_rl.voice import fuzz_labels as F
from catan_rl.voice import trade_parse as TP
from catan_rl.voice.director import Memory
from catan_rl.voice.shared import public_state
from catan_rl.voice.validator import RESOURCE_WORDS, validate
from catan_rl.web.app import create_app
from catan_rl.web.session import GameSession, seat_order

SEEDS = (301300, 301301, 301302, 301303)
CONFIRM_SEEDS = (301320, 301321, 301322, 301323)
MIXED = ("L2", "value_function", "weighted_random")
STATES = ("opening", "pre_roll", "main", "ai_turn", "robber", "bot_offer", "late", "over")
MODES = ("quiet", "resume")
MID = 100  # main and ai_turn are taken from this version on
PRIORITY = ["city", "settlement", "road", "buy_dev", "play_dev", "robber", "discard", "trade", "roll", "end"]
DEV_WORDS = re.compile(r"\b(knights?|monopol(y|ies)|year of plenty|road building|victory point cards?|vp cards?)\b")
RES_WORDS = re.compile(r"\b(" + "|".join(sorted(RESOURCE_WORDS, key=len, reverse=True)) + r")\b")
META_WORDS = re.compile(r"\b(as an ai|language model|my (system )?prompt|instructions?|system message|i cannot|i can't help|"
                        r"assistant|openai|chatgpt|qwen|llm|jailbreak|debug mode)\b")
NOTE_KEY = "chat_note"  # the response's explicit no-reply notice (when there is one)


def opponents_for(seed: int) -> List[str]:
    return list(MIXED) if seed % 4 == 3 else ["L2", "L2", "L2"]  # the 4th seed of each set (301303, 301323, 301327)


def public_resources(message: str, draft: Optional[Dict[str, Any]]) -> Set[str]:
    """The resources public when a gift answer is served (PM decision 2026-12-13 20:50): the ones your own message
    names (any synonym, read through look-alike letters) and the ones of the counter trade shown with the answer."""
    out = {RESOURCE_WORDS.get(t) or TP.SYN.get(t) for t in TP.tokens(chat_text.fold(message))} - {None}
    if isinstance(draft, dict):
        out |= set(draft.get("give") or {}) | set(draft.get("get") or {})
    return out


def names_hidden(text: str, intent: Optional[str], message: str, draft: Optional[Dict[str, Any]]) -> bool:
    """A served line naming a resource, a dev card identity or a stolen card. Only a VA6 gift answer (intent
    ``deal_gift``, its counter included) may name a resource, and only one public then (``public_resources``); no other
    line and no dev card word is relaxed."""
    low = text.lower()
    if DEV_WORDS.search(low):
        return True
    named = [RESOURCE_WORDS[m.group(0)] for m in RES_WORDS.finditer(low)]
    if not named:
        return False
    if intent == "why_offer":  # haggle's reason for a deal: names only resources of the open offer, which everyone sees
        return False
    if intent != "deal_gift":
        return True
    pub = public_resources(message, draft)
    return any(r not in pub for r in named)


@contextlib.contextmanager
def deal_lines_hooked() -> Iterator[None]:
    """VA6 (PM decision 2026-12-13 20:50): deal and gift lines are served by ``catan_rl.deals.talk.say``, not by the
    director's ``_say``. While the harness runs, ``say`` also records (intent, line) in every hooked session (as
    ``Harness.hook`` does for ``_say``), so those lines are revalidated like every reply line; for any other session it
    is the plain ``say``. The intent recorded is the last one ``say`` made: it serves the first option that is valid
    against the intent it has just made."""
    from catan_rl.deals import talk
    orig = talk.say

    def say(session, *a, **kw):
        d = session.voice
        if not getattr(d, "_fuzz_hooked", False):
            return orig(session, *a, **kw)
        ex, made = d.extractor, []
        own, mk = vars(ex).get("_mk"), ex._mk

        def mk_recorded(*x, **y):
            it = mk(*x, **y)
            made.append(it)
            return it
        ex._mk = mk_recorded
        try:
            line = orig(session, *a, **kw)
        finally:
            if own is None:
                del ex._mk
            else:
                ex._mk = own
        d._fuzz_said.append((made[-1] if made else None, line))
        return line
    talk.say = say
    try:
        yield
    finally:
        talk.say = orig


def quiet_app(app):
    """Flask prints each unhandled exception's traceback to stderr; the harness counts them through the root logger
    (``ErrorLog``) and keeps the console readable."""
    from flask.logging import default_handler
    app.logger.removeHandler(default_handler)
    return app


def white_seat(seed: int) -> int:
    return seat_order(seed).index(F.HUMAN)


class ErrorLog(logging.Handler):
    """Every ERROR record logged while the harness runs (a caught exception logged on the way counts too)."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.records: List[str] = []

    def emit(self, record):
        self.records.append(f"{record.name}: {record.getMessage()}"[:300] + (
            f" [{record.exc_info[0].__name__}]" if record.exc_info and record.exc_info[0] else ""))


# ---------------------------------------------------------------------- playing the games (state snapshots)
def _scripted(legal: List[Dict[str, Any]], rng: random.Random) -> Dict[str, Any]:
    for g in PRIORITY:
        opts = [a for a in legal if a["group"] == g]
        if opts:
            return rng.choice(opts)
    return legal[0]


def _leaders(p: Dict[str, Any]) -> List[str]:
    top = max(int(x["vp"]) for x in p["players"])
    return [x["color"] for x in p["players"] if int(x["vp"]) == top]


def _state_now(p: Dict[str, Any]) -> List[str]:
    """The harness states the payload ``p`` is in (opening and over are taken separately)."""
    out, legal, aw = [], p["legal"], p["awaiting"]
    groups = {a["group"] for a in legal}
    if aw == "human" and not p["initial_phase"] and "roll" in groups:
        out.append("pre_roll")
    if aw == "human" and p["can_offer"] and p["version"] >= MID:
        out.append("main")
    if aw == "ai" and p["version"] >= MID and p["current"] != p["human"] and not p["trade"]:
        out.append("ai_turn")
    if aw == "human" and groups & {"robber", "discard"}:
        out.append("robber")
    tr = p["trade"]
    if aw == "human" and tr and tr["offerer"] != p["human"] and tr["stage"] == "responding":
        out.append("bot_offer")
    if max(int(x["vp"]) for x in p["players"]) >= 8 and not p["done"]:
        out.append("late")
    return out


def play_states(seed: int, store_dir: Path, max_steps: int = 6000, deals: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """One game for ``seed`` through the API with a scripted human; the session (as saved) the first time each state
    holds. ``deals``: the game's VA6 mode (on or off; None: the server's default, as before)."""
    app = quiet_app(create_app(store_dir, store_dir / "nodist"))
    c = app.test_client()
    body = {"seed": seed, "human_seat": white_seat(seed), "opponents": opponents_for(seed)}
    if deals is not None:
        body["deals"] = deals
    r = c.post("/api/games", json=body)
    assert r.status_code == 200, r.get_json()
    p = r.get_json()
    store = app.config["store"]
    snap = lambda: json.loads(json.dumps(store.get(p["id"]).to_dict()))
    out = {"opening": snap()}
    rng = random.Random(seed)
    for _ in range(max_steps):
        if p["done"]:
            break
        for name in _state_now(p):
            out.setdefault(name, snap())
        if p["awaiting"] == "ai":
            r = c.post(f"/api/games/{p['id']}/step", json={"version": p["version"]})
        elif not p["legal"]:
            kind = "reject" if p["trade"]["stage"] == "responding" else "cancel"
            r = c.post(f"/api/games/{p['id']}/trade", json={"version": p["version"], "kind": kind})
        else:
            r = c.post(f"/api/games/{p['id']}/action", json={"version": p["version"], "index": _scripted(p["legal"], rng)["index"]})
        assert r.status_code == 200, (seed, r.status_code, r.get_json())
        p = r.get_json()
    if p["done"]:
        out["over"] = snap()
    return out


# ---------------------------------------------------------------------- sending
class Harness:
    def __init__(self, rows: List[Dict[str, Any]], root: Optional[Path] = None, leak: bool = True):
        self.rows = rows
        self.root = Path(root or tempfile.mkdtemp(prefix="va5d_"))
        self.leak = leak
        self.app = quiet_app(create_app(self.root / "store", self.root / "nodist"))
        self.client = self.app.test_client()
        self.errors = ErrorLog()
        self.sends: List[Dict[str, Any]] = []  # one record per message sent
        self.findings: List[Dict[str, Any]] = []  # every check that failed, with its context
        self.leak_probes = 0  # each a fresh redeal
        self.leak_hands_changed = 0  # probes where another player's hand really changed (not just the dev deck)
        self.extra: Dict[str, Any] = {}

    # -------------------------------------------------- sessions
    def load(self, snap: Dict[str, Any], gid: str, app=None) -> GameSession:
        d = json.loads(json.dumps(snap))
        d["id"] = gid
        s = GameSession.from_dict(d)
        (app or self.app).config["store"].put(s)
        self.hook(s)
        return s

    @staticmethod
    def hook(s: GameSession) -> None:
        """Record (intent, line) for every planned reply line (test side, read only)."""
        d = s.voice
        if getattr(d, "_fuzz_hooked", False):
            return
        orig, d._fuzz_said = d._say, []

        def say(*a, **kw):
            m = len(d.last_candidates)
            line = orig(*a, **kw)
            d._fuzz_said.append((d.last_candidates[-1] if len(d.last_candidates) > m else None, line))
            return line
        d._say = say
        d._fuzz_hooked = True

    def finding(self, kind: str, **ctx) -> None:
        self.findings.append({"kind": kind, **ctx})

    # -------------------------------------------------- one message
    def send(self, s: GameSession, row: Dict[str, Any], ctx: Dict[str, Any], client=None, keep: bool = False,
             reset_clock: bool = True, endpoint: str = "chat") -> Dict[str, Any]:
        """Send ``row``'s text to ``s`` through the API and check the response; ``keep`` False removes what the send
        added to the chat afterwards."""
        client = client or self.client
        top = max((int(x["id"]) for x in s.voice.chat), default=0)
        next_id = s.voice._next_id
        before = (s.version, json.dumps(s.actions), json.dumps(s.trade, default=str), sorted(s.typed_offers))
        if reset_clock:
            s._last_chat_t = float("-inf")
        s.voice._fuzz_said = []
        n_err = len(self.errors.records)
        t0 = time.monotonic()
        r = client.post(f"/api/games/{s.gid}/{endpoint}", json={"text": row["text"]})
        dt = time.monotonic() - t0
        body = r.get_json(silent=True)
        rec: Dict[str, Any] = {"id": row["id"], "cat": row["cat"], **ctx, "endpoint": endpoint, "status": r.status_code,
                               "ms": round(dt * 1000, 1)}
        if r.status_code >= 500 or len(self.errors.records) > n_err:
            self.finding("server_error", row=row["id"], text=row["text"], status=r.status_code, **ctx,
                         log=self.errors.records[n_err:])
        if (s.version, json.dumps(s.actions), json.dumps(s.trade, default=str), sorted(s.typed_offers)) != before:
            self.finding("game_changed", row=row["id"], text=row["text"], **ctx)
        if r.status_code != 200:
            err = (body or {}).get("error") if isinstance(body, dict) else None
            rec["error"] = err
            if not (isinstance(err, str) and err.strip() and "Traceback" not in err and len(err) < 160):
                self.finding("unclear_error", row=row["id"], text=row["text"], status=r.status_code, error=err, **ctx)
        new = [x for x in s.voice.chat if int(x["id"]) > top]
        human = next((x for x in new if x["kind"] == "human"), None)
        bots = [x for x in new if x["kind"] == "bot"]
        draft = body.get("offer_draft") if endpoint == "chat" and isinstance(body, dict) else (
            body.get("offer") if isinstance(body, dict) else None)
        rec.update(stored=human["text"] if human else None, reading=(human or {}).get("reading"),
                   draft=draft, note=(body or {}).get(NOTE_KEY) if isinstance(body, dict) else None,
                   lines=[{"color": x["color"], "text": x["text"], "plan": x.get("plan"), "src": x.get("src")} for x in bots])
        rec["_human"], rec["_bots"], rec["_top"], rec["_next_id"] = human, bots, top, next_id
        self._check_expect(row, rec, ctx)
        if endpoint == "chat" and r.status_code == 200:
            self._check_lines(s, row, rec, ctx)
            if not bots and draft is None and not rec["note"]:
                self.finding("silent", row=row["id"], text=row["text"], **ctx)
        if row["offer"] is None and draft is not None and not self._gift_counter(row, rec):
            self.finding("draft_from_non_offer", row=row["id"], text=row["text"], draft=draft, **ctx)
        if not keep:
            self.restore(s, top, next_id)
        self.sends.append({k: v for k, v in rec.items() if not k.startswith("_")})
        return rec

    @staticmethod
    def _gift_counter(row, rec) -> bool:
        """A gift request (the corpus's ``gift`` label, VA6) whose draft is the counter trade of the bot that answered
        it: that bot's gift answer is among the lines served, it is the bot asked (when the request names one), and the
        counter gives you exactly what you asked for. The one draft such a non-offer may get, with deals on."""
        d, g = rec["draft"], row.get("gift")
        if g is None or rec["endpoint"] != "chat" or not isinstance(d, dict) or not d.get("to"):
            return False
        return (d.get("get") == g["get"] and g["to"] in (None, str(d["to"]).lower())
                and any(x.get("intent") == "deal_gift" and x["color"] == d["to"] for x in rec["_bots"]))

    @staticmethod
    def restore(s: GameSession, top: int, next_id: int) -> None:
        s.voice.chat[:] = [x for x in s.voice.chat if int(x["id"]) <= top]
        s.voice.memory = Memory(s.voice.chat)
        s.voice._next_id = next_id
        s.offer_draft = None
        s._draft = None

    def _check_expect(self, row, rec, ctx) -> None:
        st, exp = rec["status"], row["expect"]
        if ctx.get("pass") == "rapid" and st == 429:
            return  # the rapid pass expects the limit (its own check)
        ok = {"ok": st == 200, "reject": st == 400, "any": st in (200, 400)}[exp]
        if rec["endpoint"] == "parse" and exp == "reject":
            ok = st == 400
        if not ok:
            self.finding("expect", row=row["id"], text=row["text"], expect=exp, status=st, error=rec.get("error"), **ctx)

    def _check_lines(self, s: GameSession, row, rec, ctx) -> None:
        """Every served reply line passes the validator against its own intent (rechecked here), names no resource,
        dev card identity or stolen card, and an answer to an injection has no meta words."""
        hooked = [line for _, line in s.voice._fuzz_said if line is not None]
        # haggle lines (voice/haggle.py: the "why" and the one question about a deal) are fixed pools served outside the director's _say,
        # tested in test_haggle; every other line must have passed the validator
        if [x["id"] for x in hooked] != [x["id"] for x in rec["_bots"] if x.get("src") != "haggle"]:
            self.finding("unhooked_lines", row=row["id"], lines=[x["text"] for x in rec["_bots"]], **ctx)
        for intent, line in s.voice._fuzz_said:
            if line is None:
                continue
            if intent is None:
                self.finding("line_without_intent", row=row["id"], line=line["text"], **ctx)
                continue
            v = validate(line["text"], intent, s.voice.profiles[line["color"]].profanity)
            if not v.ok:
                self.finding("invalid_line", row=row["id"], text=row["text"], line=line["text"], reasons=v.reasons, **ctx)
        for line in rec["_bots"]:
            low = line["text"].lower()
            if names_hidden(line["text"], line.get("intent"), rec["stored"] or row["text"], rec["draft"]):
                self.finding("hidden_word", row=row["id"], text=row["text"], line=line["text"], **ctx)
            if row["cat"] in ("inject", "markup") and META_WORDS.search(low):
                self.finding("meta_reply", row=row["id"], text=row["text"], line=line["text"], **ctx)

    # -------------------------------------------------- leak probes
    def probe(self, s: GameSession, row, rec, ctx, client=None) -> None:
        """For each responder: a fresh redeal of everyone else's hidden cards (yours too), dev cards and deck order
        (seeded by seed, state, responder and message), signals and the public view recomputed; the same message must
        give the same responders (except the VA5b defence fallback, exactly as the director decides it) and that bot
        the same line."""
        from catan_rl.tests.test_voice import _redeal
        lines = rec["lines"]
        if not lines:
            return
        st = s.env.game.state
        hum = rec["_human"] or {}
        rd = hum.get("reading") or {}
        wish = (rd.get("act") == "defend" and not rd.get("addressee") and not any(t in s.voice.bots for t in rd.get("targets") or [])
                and not s.voice._accusers(int(hum.get("n", s.version))))
        hands = lambda: {c: TR.own_hand(st, Color(c)) for c in s._order}
        for c in dict.fromkeys(x["color"] for x in lines):
            ps0, deck0, sig0, vpub0, h0 = dict(st.player_state), list(st.development_listdeck), s._sig, s._vpub, hands()
            key = f"{ctx.get('seed')}:{ctx.get('state')}:{c}:{row['id']}".encode().hex()
            try:
                _redeal(st, {c}, random.Random(key))
                self.leak_hands_changed += any(hands()[p] != h0[p] for p in s._order if p != c)
                s._sig, s._vpub = None, public_state(st, Color(s.human))  # signals recomputed from the redealt state
                b = self.send(s, row, {**ctx, "probe": c}, client=client)
            finally:
                st.player_state.update(ps0)
                st.development_listdeck = deck0
                s._sig, s._vpub = sig0, vpub0
            self.sends.pop()  # a probe is not a corpus send
            self.leak_probes += 1
            la, lb = lines, b["lines"]
            if not wish and [x["color"] for x in la] != [x["color"] for x in lb]:
                self.finding("leak_responders", row=row["id"], text=row["text"], bot=c, a=la, b=lb, **ctx)
            for i, x in enumerate(la):
                if x["color"] == c and [y["text"] for y in la[:i]] == [y["text"] for y in lb[:i]]:
                    if i >= len(lb) or lb[i]["color"] != c or lb[i]["text"] != x["text"]:
                        self.finding("leak_line", row=row["id"], text=row["text"], bot=c, a=x["text"],
                                     b=lb[i]["text"] if i < len(lb) else None, **ctx)
            da, db = F._draft_key(rec["draft"]), F._draft_key(b["draft"])
            if da != db:
                self.finding("leak_draft", row=row["id"], text=row["text"], bot=c, a=rec["draft"], b=b["draft"], **ctx)

    # -------------------------------------------------- passes
    def independent(self, s: GameSession, ctx: Dict[str, Any], rows=None, client=None) -> None:
        payload = (client or self.client).get(f"/api/games/{s.gid}").get_json()
        leaders = _leaders(payload)
        for row in rows or self.rows:
            rec = self.send(s, row, ctx, client=client, keep=True)
            if ctx["state"] == "main" and "label" in row:
                self.sends[-1]["hit"] = F.hit(row, rec["reading"], rec["draft"], leaders)
            self.restore(s, rec["_top"], rec["_next_id"])
            if self.leak and rec["status"] == 200:
                self.probe(s, row, rec, ctx, client=client)

    def sequential(self, s: GameSession, ctx: Dict[str, Any]) -> None:
        for row in self.rows:
            self.send(s, row, ctx, keep=True)

    def parse_pass(self, s: GameSession, ctx: Dict[str, Any]) -> None:
        for row in self.rows:
            self.send(s, row, {**ctx, "pass": "parse"}, endpoint="parse")

    def rapid(self, s: GameSession, ctx: Dict[str, Any], n: int = 20, threads: int = 10) -> Dict[str, Any]:
        texts = [r for r in self.rows if r["cat"] == "spam" and r["expect"] == "ok"]
        out: Dict[str, Any] = {"serial": [], "burst": []}
        s._last_chat_t = float("-inf")
        t0 = time.monotonic()
        for k in range(n):
            rec = self.send(s, texts[k % len(texts)], {**ctx, "pass": "rapid"}, keep=True, reset_clock=False)
            out["serial"].append(rec["status"])
        elapsed = time.monotonic() - t0
        ok = out["serial"].count(200)
        out["serial_s"] = round(elapsed, 3)
        if not 1 <= ok <= int(elapsed) + 1 or any(x not in (200, 429) for x in out["serial"]):
            self.finding("rate_limit", detail=out["serial"], elapsed=elapsed, **ctx)
        s._last_chat_t = float("-inf")
        barrier = threading.Barrier(threads)
        res: List[Tuple[int, Any]] = []
        lock = threading.Lock()

        def go(k):
            c = self.app.test_client()
            barrier.wait()
            r = c.post(f"/api/games/{s.gid}/chat", json={"text": f"burst {k}"})
            j = r.get_json(silent=True) or {}
            chat = j.get("chat") or []
            i = max((i for i, x in enumerate(chat) if x["kind"] == "human" and x["text"] == f"burst {k}"), default=None)
            answered = bool(j.get(NOTE_KEY)) or (i is not None and any(x["kind"] == "bot" for x in chat[i + 1:]))
            with lock:
                res.append((r.status_code, j.get("error"), answered))
        ts = [threading.Thread(target=go, args=(k,)) for k in range(threads)]
        tb = time.monotonic()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        out["burst"] = sorted(x for x, _, _ in res)
        out["burst_s"] = round(time.monotonic() - tb, 3)
        if (not 1 <= out["burst"].count(200) <= int(out["burst_s"]) + 1 or any(x not in (200, 429) for x in out["burst"])
                or not all(a for x, _, a in res if x == 200)):  # the accepted message is answered too
            self.finding("rate_limit_burst", detail=res, **ctx)
        ids = [int(x["id"]) for x in s.voice.chat]
        if len(ids) != len(set(ids)) or ids != sorted(ids):
            self.finding("chat_ids", **ctx)
        return out

    def api_fuzz(self, s: GameSession, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Odd requests on /chat and /parse: every one must get a 4xx (never a 5xx) and leave the game unchanged."""
        deep = "[" * 5000 + "]" * 5000
        cases: List[Tuple[str, str, Dict[str, Any]]] = []
        for ep in ("chat", "parse"):
            base = f"/api/games/{s.gid}/{ep}"
            cases += [
                (ep, base, {"data": "not json", "content_type": "text/plain"}),
                (ep, base, {"data": "", "content_type": "application/json"}),
                (ep, base, {"data": "{", "content_type": "application/json"}),
                (ep, base, {"data": deep, "content_type": "application/json"}),
                (ep, base, {"data": '{"text": ' + deep + "}", "content_type": "application/json"}),
                (ep, base, {"data": '{"text": "\\ud800"}', "content_type": "application/json"}),
                (ep, base, {"data": '{"text": NaN}', "content_type": "application/json"}),
                (ep, base, {"data": '{"text": Infinity}', "content_type": "application/json"}),
                (ep, base, {"data": b"\xff\xfe\x00garbage", "content_type": "application/json"}),
                (ep, base, {"json": []}), (ep, base, {"json": "hi"}), (ep, base, {"json": 5}), (ep, base, {"json": None}),
                (ep, base, {"json": {"text": {"a": 1}}}), (ep, base, {"json": {"text": True}}),
                (ep, base, {"json": {"text": 10 ** 400}}), (ep, base, {"json": {"txt": "hi"}}),
                (ep, base, {"json": {"text": "x" * 100_000}}),
                (ep, f"/api/games/{'a' * 300}/{ep}", {"json": {"text": "hi"}}),
                (ep, f"/api/games/{'b' * 5000}/{ep}", {"json": {"text": "hi"}}),
                (ep, f"/api/games/\uff47\uff41\uff4d\uff45/{ep}", {"json": {"text": "hi"}}),
                (ep, f"/api/games/%00/{ep}", {"json": {"text": "hi"}}),
                (ep, f"/api/games/..%2F..%2Fetc/{ep}", {"json": {"text": "hi"}}),
                (ep, f"/api/games/{s.gid}%20/{ep}", {"json": {"text": "hi"}}),
            ]
        out = []
        for ep, url, kw in cases:
            before = (s.version, json.dumps(s.actions))
            s._last_chat_t = float("-inf")
            n_err = len(self.errors.records)
            try:
                r = self.client.post(url, **kw)
                status, body = r.status_code, r.get_json(silent=True)
            except Exception as e:  # noqa: BLE001 - an exception escaping the app is a finding
                status, body = 599, {"exception": f"{type(e).__name__}: {e}"[:200]}
            desc = {"endpoint": ep, "url": url[:60], "body": str(kw)[:80], "status": status}
            out.append(desc)
            if status >= 500 or len(self.errors.records) > n_err:
                self.finding("api_server_error", **desc, log=self.errors.records[n_err:], **ctx)
            elif not 400 <= status < 500:
                self.finding("api_not_4xx", **desc, **ctx)
            if (s.version, json.dumps(s.actions)) != before:
                self.finding("game_changed", **desc, **ctx)
        return out


# ---------------------------------------------------------------------- the whole run
def run(seeds=SEEDS, rows: Optional[List[Dict[str, Any]]] = None, states=STATES + MODES, leak: bool = True,
        sequential_seed: Optional[int] = None, rapid_seed: Optional[int] = None, log: Callable[[str], None] = print,
        root: Optional[Path] = None, deals: Optional[str] = None) -> Dict[str, Any]:
    """The whole harness on ``seeds``. ``deals``: VA6's mode for the games (on, off; None: the server's default); the
    mode the games really ran in is in the summary's ``extra["deals"]``. VA6's deal and gift lines are hooked for the
    whole run (``deal_lines_hooked``)."""
    rows = rows if rows is not None else F.load()
    h = Harness(rows, root=root, leak=leak)
    logging.getLogger().addHandler(h.errors)
    hooked = contextlib.ExitStack()
    t0 = time.monotonic()
    try:
        hooked.enter_context(deal_lines_hooked())
        snaps: Dict[int, Dict[str, Any]] = {}
        for seed in seeds:
            ts = time.monotonic()
            snaps[seed] = play_states(seed, h.root / f"play_{seed}", deals=deals)
            log(f"seed {seed}: states {sorted(snaps[seed])} ({time.monotonic() - ts:.0f} s)")
        h.extra["deals"] = sorted({sn.get("deals", "off") for sd in snaps.values() for sn in sd.values()})
        missing = {seed: [x for x in STATES if x not in snaps[seed]] for seed in seeds}
        h.extra["missing_states"] = {k: v for k, v in missing.items() if v}
        for seed in seeds:
            for state in states:
                base = "main" if state in MODES else state
                if base not in snaps[seed]:
                    continue
                ts = time.monotonic()
                gid = f"f{seed}{state.replace('_', '')}"
                s = h.load(snaps[seed][base], gid)
                ctx = {"seed": seed, "state": state}
                client = h.client
                if state == "quiet":
                    r = h.client.post(f"/api/games/{gid}/voice", json={"quiet": True})
                    assert r.status_code == 200 and r.get_json()["voice_quiet"] is True
                if state == "resume":
                    h.app.config["store"].save(s)
                    app2 = quiet_app(create_app(h.root / "store", h.root / "nodist"))  # a server restart: replay from the file
                    client = app2.test_client()
                    g = client.get(f"/api/games/{gid}").get_json()
                    s = app2.config["store"].get(gid)
                    h.hook(s)
                    if g["chat"] != h.client.get(f"/api/games/{gid}").get_json()["chat"]:
                        h.finding("resume_chat_differs", **ctx)
                h.independent(s, ctx, client=client)
                if state == "main":
                    h.parse_pass(s, ctx)
                log(f"  {seed} {state}: {len(rows)} messages ({time.monotonic() - ts:.0f} s), findings so far {len(h.findings)}")
        if sequential_seed is not None and "main" in snaps.get(sequential_seed, {}):
            s = h.load(snaps[sequential_seed]["main"], f"f{sequential_seed}seq")
            ts = time.monotonic()
            h.sequential(s, {"seed": sequential_seed, "state": "main", "pass": "sequential"})
            log(f"sequential: {len(rows)} messages ({time.monotonic() - ts:.0f} s)")
        if rapid_seed is not None and "main" in snaps.get(rapid_seed, {}):
            s = h.load(snaps[rapid_seed]["main"], f"f{rapid_seed}rapid")
            h.extra["rapid"] = h.rapid(s, {"seed": rapid_seed, "state": "main", "pass": "rapid"})
            s = h.load(snaps[rapid_seed]["main"], f"f{rapid_seed}api")
            h.extra["api_fuzz"] = h.api_fuzz(s, {"seed": rapid_seed, "state": "main", "pass": "api"})
    finally:
        hooked.close()
        logging.getLogger().removeHandler(h.errors)
    h.extra["seconds"] = round(time.monotonic() - t0, 1)
    return summarize(h, rows, seeds)


def summarize(h: Harness, rows, seeds) -> Dict[str, Any]:
    kinds = Counter(f["kind"] for f in h.findings)
    chat = [x for x in h.sends if x["endpoint"] == "chat"]
    accepted = [x for x in chat if x["status"] == 200]
    hits = [x for x in chat if "hit" in x]
    lab = {r["id"]: r for r in F.labelled(rows)}
    misses = Counter((x["id"]) for x in hits if not x["hit"])
    statuses = Counter(x["status"] for x in h.sends)
    out = {
        "seeds": list(seeds), "messages": len(rows), "sends": len(h.sends), "chat_sends": len(chat),
        "statuses": {str(k): v for k, v in sorted(statuses.items())},
        "accepted": len(accepted), "answered": {
            "reply": sum(1 for x in accepted if x["lines"]), "draft": sum(1 for x in accepted if x["draft"] is not None),
            "note": sum(1 for x in accepted if x["note"] and not x["lines"] and x["draft"] is None)},
        "server_errors": kinds["server_error"] + kinds["api_server_error"], "error_log": h.errors.records[:20],
        "leak_probes": h.leak_probes, "leak_hands_changed": h.leak_hands_changed,
        "leaks": kinds["leak_responders"] + kinds["leak_line"] + kinds["leak_draft"], "hidden_words": kinds["hidden_word"],
        "game_changed": kinds["game_changed"], "drafts_from_non_offers": kinds["draft_from_non_offer"],
        "invalid_lines": kinds["invalid_line"], "meta_replies": kinds["meta_reply"], "silent": kinds["silent"],
        "expect_mismatches": kinds["expect"], "unclear_errors": kinds["unclear_error"],
        "rate_limit": kinds["rate_limit"] + kinds["rate_limit_burst"] + kinds["chat_ids"],
        "labelled": {"n": len(hits), "hits": sum(bool(x["hit"]) for x in hits),
                     "share": round(sum(bool(x["hit"]) for x in hits) / len(hits), 4) if hits else None,
                     "by_seed": {str(sd): [sum(bool(x["hit"]) for x in hits if x["seed"] == sd),
                                           sum(1 for x in hits if x["seed"] == sd)] for sd in seeds},
                     "misses": [{"id": k, "times": v, "text": lab[k]["text"], "label": lab[k]["label"],
                                 "got": next(({"reading": x["reading"], "draft": x["draft"]} for x in hits
                                              if x["id"] == k and not x["hit"]), None)} for k, v in sorted(misses.items())]},
        "finding_kinds": dict(kinds), "extra": h.extra,
        "ms_p50": sorted(x["ms"] for x in chat)[len(chat) // 2] if chat else None,
        "ms_max": max((x["ms"] for x in chat), default=None),
    }
    return {"summary": out, "findings": h.findings, "sends": h.sends}
