"""One browser game: a human seat plus three AI seats, advanced one decision at a time.

State is fully determined by (seed, seat assignment, list of applied action entries), so a
session is saved as a tiny JSON file and restored by replaying the actions (the engine's RNG
streams are seeded; no agent is consulted during replay). An entry is an action index, or a
player-trade step (engine domestic flow): ["offer", give5, get5, to|None], ["accept"], ["reject"],
["confirm", color], ["cancel"].

Information policy: ``payload()`` is the ONLY thing sent to the browser. It contains the
human's per-viewer observation (env/observation.py), the public static board, the human's
own legal actions (only when it is the human's turn), the open trade offer and answers
(public in Catan) and a log built from the human's per-viewer events. Nothing about
opponents' hands, dev identities, actual VP, deck order or why a bot accepted.

Voice (Spec VA0, catan_rl/voice): after every applied action the bots' candidate lines are built from
the shared view only (public state, public action, the human's events minus dev-buy identities), and
the payload adds ``chat`` and ``voices`` (profile summaries). Lines are stored in the saved game and
never regenerated on resume (replay runs the voice trackers with ``live=False``). Voice is output
only: no agent, trader or env reads it, and it never touches a game RNG stream.

VA6 (catan_rl/deals/web.py): deals and extortion behind ``CATAN_DEALS`` (on, talk, off; saved per game). An offer entry
may carry a promise as its 5th element; the game's ``DealBook`` (attached to the env) is rebuilt by replay.

VA4: on live actions each bot's own model signals (voice/signals.py: L2's value head on its own view and on the
others' public views, and its needs) go to the voice director, read-only and computed on first use; just before a
roll, a robber move or a trade they are frozen for the old state. Replays compute none. Quiet mode is per game.

UX1: a test game (an explicit seed in UX1_DEV_SEEDS, flagged ``test_devs`` and saved with it) starts with the human
holding one of each playable dev card. No other game is ever changed.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from catanatron.game import Game
from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.models.player import Color, Player, RandomPlayer
from catanatron.state_functions import player_has_rolled

from catan_rl.belief import events as ev
from catan_rl.deals import publichands
from catan_rl.deals import talk as deal_talk
from catan_rl.deals import web as deal_web
from catan_rl.env.actions import COLORS, DOMESTIC, to_index
from catan_rl.env.env import CatanEnv
from catan_rl.trade import rules as TR
from catan_rl.voice.backends import get_backend
from catan_rl.voice.director import VoiceDirector
from catan_rl.voice.profile import DEFAULT_ACCENTS
from catan_rl.voice.reply import get_replier
from catan_rl.voice import reading as chat_reading, tabletalk
from catan_rl.voice.shared import StaticBoard, public_action, public_state, shared_events
from catan_rl.voice import chat_text, haggle, trade_parse
from catan_rl.voice.signals import SignalSource
from catan_rl.web.board import RES_NAME, describe_action, static_board

log = logging.getLogger(__name__)

_ckpt = Path(os.environ.get("CATAN_WEB_CHECKPOINT", "checkpoints/ppo_FINAL.pt"))
DEFAULT_CHECKPOINT = str(_ckpt if _ckpt.is_absolute() else Path(__file__).resolve().parents[2] / _ckpt)
OPPONENTS = {  # UI name -> agent factory key in catan_rl.eval.agents
    "L2": None,  # resolved to ppo:<checkpoint> lazily
    "value_function": "value_function",
    "alpha_beta": "alpha_beta",
    "weighted_random": "weighted_random",
}
TEST_SEEDS = (range(300600, 300700), range(300800, 300900), range(300900, 301000),
              range(301000, 301100), range(301100, 301200),
              range(301300, 301400))  # test-only (baselines.md: U0, VA0, VA2, VA4, VA5, VA5d)
TEST_SEEDS += (range(301400, 301500),)  # VA5c chat flow: Playwright games and the timing traces (baselines.md)
TEST_SEEDS += (range(301500, 301600),)  # VA6 deals: API and Playwright games (baselines.md)
TEST_SEEDS += (range(301600, 301700),)  # VA8 (TTS) test-only, baselines.md
TEST_SEEDS += (range(301700, 301800),)  # VA8c (accents) test-only, baselines.md
TEST_SEEDS += (range(301930, 301945),)  # VA6b threats: tests and Playwright games (baselines.md)
PRE_SIGNALS = (ActionType.ROLL, ActionType.MOVE_ROBBER, ActionType.CONFIRM_TRADE)  # VA4 lines that read the old state
CHAT_MAX_CHARS = 200
CHAT_MIN_INTERVAL_S = 1.0
NO_REPLY = "No reply: the bots have run out of new things to say this game"  # VA5d: a clear non-reply, never silence
NO_REPLY_OFF = "No reply: bot voices are off"
GAME_ID = re.compile(r"[0-9A-Za-z]{1,64}")  # ids are 16 hex characters; anything longer is not a file we wrote
EV_RES = {"LUMBER": "wood", "BRICK": "brick", "WOOL": "sheep", "GRAIN": "wheat", "ORE": "ore"}
LOG_MAX = 300
# Spec UX1 test-only (baselines.md): a game created with one of these seeds given explicitly (a test) starts with the
# human holding TEST_DEVS, so the dev card pickers can be tested without playing for the cards. Never any other game.
UX1_DEV_SEEDS = range(301910, 301930)
TEST_SEEDS += (UX1_DEV_SEEDS,)
TEST_DEVS = ("KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING")


def seat_order(seed: int) -> List[str]:
    """Turn order the engine picks for this seed (seat stream depends only on the seed)."""
    g = Game([RandomPlayer(c) for c in COLORS], seed=seed)
    return [c.value for c in g.state.colors]


def _make_agent(kind: str, color):
    from catan_rl.eval import agents as reg
    key = OPPONENTS[kind] or f"ppo:{DEFAULT_CHECKPOINT}"
    if kind == "L2" and os.environ.get("CATAN_ROBBER", "") == "threat":  # opt-in: the robber hits the leader (eval/threat_robber.py)
        key = f"ppo_rob:{DEFAULT_CHECKPOINT}"
    return reg.get(key).factory(color)


def _cards(d: Optional[Dict[str, int]]) -> str:
    if not d:
        return "nothing"
    return ", ".join(f"{n} {EV_RES.get(r, r.lower())}" for r, n in sorted(d.items()) if n)


RES5 = ("wood", "brick", "sheep", "wheat", "ore")  # catanatron RESOURCES order
TRADE_STEP = {"accept": ActionType.ACCEPT_TRADE, "reject": ActionType.REJECT_TRADE,
              "confirm": ActionType.CONFIRM_TRADE, "cancel": ActionType.CANCEL_TRADE}


def _res(vec) -> Dict[str, int]:
    return {r: int(n) for r, n in zip(RES5, vec) if n}


def _res_text(vec) -> str:
    return " + ".join(f"{n} {r}" for r, n in _res(vec).items())


def _vec(d) -> Tuple[int, ...]:
    """Validate a browser {resource: count} dict."""
    if not isinstance(d, dict) or any(k not in RES5 for k in d):
        raise ValueError(f"resources must be among {RES5}")
    if any(not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= 19 for n in d.values()):
        raise ValueError("card counts must be integers 0-19")
    return tuple(int(d.get(r, 0)) for r in RES5)


class ChatRateLimited(Exception):
    pass


def is_test_seed(seed) -> bool:
    return isinstance(seed, int) and not isinstance(seed, bool) and any(seed in r for r in TEST_SEEDS)


def _give_test_devs(state, color: Color) -> None:
    """Spec UX1 test hook: ``color`` holds one of each TEST_DEVS card, drawn from the deck (so the card totals stay
    right) and playable from their first turn."""
    k = f"P{state.color_to_index[color]}"
    for d in TEST_DEVS:
        state.development_listdeck.remove(d)
        state.player_state[f"{k}_{d}_IN_HAND"] += 1
        state.player_state[f"{k}_{d}_OWNED_AT_START"] = True


class GameSession:
    def __init__(self, gid: str, seed: int, human_seat: int, opponents: List[str], actions=None,
                 voice_state: Optional[Dict[str, Any]] = None, voice_backend=None, replier="default", quiet: bool = False,
                 typed_offers: Optional[List[int]] = None, parse_offers: bool = True, deals: Optional[str] = None,
                 accents: Optional[str] = None, test_devs: bool = False, deal_rules: Optional[str] = None):
        if not 0 <= human_seat <= 3:
            raise ValueError("human_seat must be 0..3")
        if len(opponents) != 3 or any(o not in OPPONENTS for o in opponents):
            raise ValueError(f"need 3 opponents from {sorted(OPPONENTS)}")
        self.gid, self.seed, self.human_seat, self.opponents = gid, seed, human_seat, list(opponents)
        self.lock = threading.Lock()
        order = seat_order(seed)
        self.human = order[human_seat]
        others = [c for c in order if c != self.human]
        self.seat_kind = {c: k for c, k in zip(others, self.opponents)}
        self.seat_kind[self.human] = "human"
        self._order = order
        self._agents: Dict[str, Any] = {}
        self._traders: Dict[str, Any] = {}
        self.trade: Optional[Dict[str, Any]] = None  # the open offer (public)
        # VA5: offers typed in the chat. ``parse_offers`` False: chat is never parsed (the no-regress baseline).
        self.parse_offers = bool(parse_offers)
        self.typed_offers = set(int(k) for k in (typed_offers or []))  # action indices of offers sent from a typed draft
        self._draft: Optional[Dict[str, Any]] = None  # the last typed offer, until sent or replaced (never executed)
        self.offer_draft: Optional[Dict[str, Any]] = None  # the draft made by the latest chat line (for the endpoint)
        self.chat_note: Optional[str] = None  # VA5d: why the latest chat line got no bot line (for the endpoint)
        self._why: Dict[str, Dict[str, Any]] = {}  # VA5: the answering bot's own reasons for this action (talk only)
        self._window: Dict[Tuple[int, str], Dict[str, Any]] = {}  # (turn, AI color) -> offers made, tried, closed
        self.env = CatanEnv(auto_forced=False, record_events=False)
        self.env.on_event = self._on_event
        self._pending: List[object] = []
        self._public = publichands.PublicHands(order)  # a public estimate of every hand (deals/publichands.py): what a threat may ask for
        self.env.reset(seed, [None] * 4)
        assert [c.value for c in self.env.game.state.colors] == order, "seat order must depend on the seed only"
        self.test_devs = bool(test_devs) and seed in UX1_DEV_SEEDS  # Spec UX1: flagged at creation, on its seeds only
        if self.test_devs:
            _give_test_devs(self.env.game.state, Color(self.human))
        self.board = static_board(self.env.game.state.board.map)
        self._tile_ids = {c: t.id for c, t in self.env.game.state.board.map.land_tiles.items()}
        self.deals_mode = deal_web.mode(deals)  # VA6: before any action, so a replay rebuilds the deal book
        self.deal_rules = deal_web.rules(deal_rules)  # VA6b: va6 or va6b, saved with the game
        self._book = deal_web.book_for(self)
        self.actions: List[int] = []
        self.log: List[Dict[str, Any]] = []
        self.last: Optional[Dict[str, Any]] = None
        vs = voice_state or {}
        self.voice = VoiceDirector(seed, order, self.human, StaticBoard(self.env.game.state.board.map),
                                   get_backend() if voice_backend is None else voice_backend,
                                   profiles=vs.get("profiles"), chat=vs.get("chat"),
                                   replier=get_replier() if replier == "default" else replier,
                                   quiet=bool(vs.get("quiet", quiet)),
                                   # VA8c: a resumed game keeps the set it was made with (saves before VA8c are v1)
                                   accents=vs.get("accents", DEFAULT_ACCENTS) if voice_state is not None
                                   else accents or DEFAULT_ACCENTS)
        self._kinds = {c: k for c, k in self.seat_kind.items() if k != "human"}
        self._values = None  # L2's value head for the signals, loaded on first use
        self._sig: Optional[SignalSource] = None  # the current state's signals (live only)
        self._vpub = public_state(self.env.game.state, Color(self.human))
        self._tt_last = 0  # the action count at the last unprompted chat-model line
        self._moves: List[str] = []  # plain-text public moves, for the chat model's prompt (tabletalk.py)
        self._last_chat_t = float("-inf")
        self._replaying = True
        for a in actions or []:
            self._apply(a)
        self._replaying = False
        if voice_state is None and not actions:
            self.voice.start(self._vpub)

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.gid, "seed": self.seed, "human_seat": self.human_seat,
                "opponents": self.opponents, "actions": self.actions, "voice": self.voice.to_dict(),
                "typed_offers": sorted(self.typed_offers), "deals": self.deals_mode, "deal_rules": self.deal_rules,
                **({"test_devs": True} if self.test_devs else {})}

    @classmethod
    def from_dict(cls, d: Dict[str, Any], voice_backend=None) -> "GameSession":
        return cls(d["id"], int(d["seed"]), int(d["human_seat"]), list(d["opponents"]), list(d["actions"]),
                   voice_state=d.get("voice", {}), voice_backend=voice_backend, typed_offers=d.get("typed_offers"),
                   deals=d.get("deals", "off"), deal_rules=d.get("deal_rules", "va6"),
                   test_devs=d.get("test_devs") is True)

    # ------------------------------------------------------------ engine
    @property
    def version(self) -> int:
        return len(self.actions)

    def _current(self) -> str:
        return self.env.current_player().value

    def _main_phase(self, c: str) -> bool:
        """``c`` is on turn, has rolled and is free to build or trade."""
        st = self.env.game.state
        return (st.current_prompt == ActionPrompt.PLAY_TURN and not st.is_initial_build_phase
                and not st.is_road_building and not st.is_resolving_trade and self._current() == c
                and player_has_rolled(st, Color(c)))

    # haggling: a bot's open question about your offer. Not saved: a restarted server asks again.
    challenges = False  # the web server turns it on; library games and their tests never wait for an answer
    manual_turns = False  # likewise: on the web you press Roll and End turn yourself, even when nothing else is possible
    question: Optional[Dict[str, Any]] = None
    _asked: Tuple = ()  # (turn, bot) pairs already questioned: one question a turn
    _promised: Tuple = ()  # (bot, marks seen) for every promise it took your word on

    def awaiting(self) -> str:
        if self.env.done:
            return "over"
        if self.question is not None:
            return "human"
        st, cur = self.env.game.state, self._current()
        if self._book is not None and deal_web.threat_for_you(self) is not None:
            return "human"  # VA6b: a bot's threat at its 7 waits for your answer (before its robber moves)
        if cur != self.human:
            return "ai"
        if st.current_prompt == ActionPrompt.DECIDE_TRADE and self.trade and (self.trade.get("promise") or {}).get(
                "deal") is not None:
            return "ai"  # VA6b: the trade you agreed to at a 7 goes through without asking again
        if st.current_prompt == ActionPrompt.DECIDE_TRADE and (
                self.trade is None or self.trade["offerer"] == cur or self.trade["to"] not in (None, cur)):
            return "ai"  # the engine asks the offerer about its own offer; offers to someone else: auto-reject
        if st.current_prompt == ActionPrompt.DECIDE_TRADE and self.trade.get("promise") and self.trade["to"] == cur:
            return "human"  # VA6: a deal aimed at you shows even when you can't pay (Accept disabled; you decline)
        if len(self.env.game.playable_actions) > 1:
            return "human"
        if self.manual_turns and st.current_prompt == ActionPrompt.PLAY_TURN and self.env.game.playable_actions[
                0].action_type in (ActionType.ROLL, ActionType.END_TURN):
            return "human"  # your turn: you press Roll and End turn yourself
        if self._main_phase(cur) and TR.card_count(st, Color(cur)) > 0:
            return "human"  # only END_TURN is legal, but the human may still offer a trade
        return "ai"  # a forced (single-option) move

    def _on_event(self, viewer, e) -> None:
        if viewer == self.human:
            self._pending.append(e)

    def _action_for(self, entry):
        if isinstance(entry, int):
            return self.env._resolve(entry)
        kind = entry[0]
        if kind == "offer":
            return Action(self.env.current_player(), ActionType.OFFER_TRADE, tuple(entry[1]) + tuple(entry[2]))
        for a in self.env.game.playable_actions:
            if a.action_type == TRADE_STEP.get(kind) and (kind != "confirm" or a.value[10].value == entry[1]):
                return a
        raise ValueError(f"illegal trade step {entry}")

    def _signal_source(self) -> SignalSource:
        if self._values is None and "L2" in self._kinds.values():
            from catan_rl.rl.agent import load_net
            from catan_rl.trade.valuer import Valuer
            self._values = Valuer(load_net(DEFAULT_CHECKPOINT)).values
        return SignalSource(self.env.game, self._kinds, self._values)

    def _talks(self) -> bool:
        """Live, with a backend that speaks: only then are the bots' model signals computed (voice off computes none,
        so the no-regress games with voice off are a true no-signals baseline)."""
        b = self.voice.backend
        return not self._replaying and b is not None and getattr(b, "name", None) != "off"

    def set_quiet(self, quiet: bool) -> None:
        """Quiet mode for this game (Spec VA4): bots speak only when you talk to them, about trades with you, idle
        nudges and game over."""
        self.voice.set_quiet(bool(quiet))

    def _apply(self, entry) -> None:
        if isinstance(entry, list) and entry and entry[0] in ("seven", "seven_answer"):
            self._apply_threat(entry)
            return
        st = self.env.game.state
        actor = self._current()
        key, main = (st.num_turns, actor), self._main_phase(actor)
        action = self._action_for(entry)
        pre = None
        talk = self._talks()
        if talk:  # VA4: the bots' own signals for the old state (frozen if a line will read them)
            pre = self._sig if self._sig is not None else self._signal_source()
            pre = pre.freeze() if action.action_type in PRE_SIGNALS else None
        self._pending = []
        promise = entry[4] if isinstance(entry, list) and entry[0] == "offer" and len(entry) > 4 else None
        if promise and self._book is not None:  # VA6: a deal (the book binds it when the trade executes)
            self._book.register_offer(Color(actor), entry[1], entry[2], Color(entry[3]) if entry[3] else None, promise)
        self.env._apply(action)  # same path as CatanEnv.step, without auto-advance
        self._sig = self._signal_source() if talk else None
        self.actions.append(int(entry) if isinstance(entry, int) else list(entry))
        rec = st.action_records[-1]
        t = rec.action.action_type
        if t == ActionType.OFFER_TRADE:
            give, get = tuple(entry[1]), tuple(entry[2])
            w = self._window.setdefault(key, {"offers": 0, "tried": [], "closed": False})
            w["offers"] += 0 if promise else 1  # VA6: a bot's extortion comes before its usual offers
            w["tried"].append((give, get))
            self.trade = {"offerer": actor, "give": give, "get": get, "to": entry[3] if len(entry) > 3 else None,
                          "typed": len(self.actions) - 1 in self.typed_offers,
                          "responses": {c: "pending" for c in self._order if c != actor}}
            if promise and self._book is not None:
                self.trade["promise"] = dict(promise)
        elif t in (ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE):
            if self.trade and actor != self.trade["offerer"]:
                self.trade["responses"][actor] = "accept" if t == ActionType.ACCEPT_TRADE else "reject"
        elif main and t not in DOMESTIC:
            self._window.setdefault(key, {"offers": 0, "tried": [], "closed": False})["closed"] = True
        self._log(actor, rec, self._pending)
        self._public.observe(self._pending, {c.value: TR.card_count(st, c) for c in st.colors})  # every colour alike, public events only
        self._observe_voice(rec, pre)
        if not st.is_resolving_trade:
            self.trade = None

    def _apply_threat(self, entry) -> None:
        """VA6b: a bot's threat at its own 7 (``["seven", target, give, get]``, the bot's side) or the target's answer
        (``["seven_answer", yes]``): deal steps before the robber moves, outside the engine, saved with the game so a
        replay rebuilds them."""
        b = self._book
        if b is None:
            raise ValueError("no deals in this game")
        actor = self._current()
        if entry[0] == "seven":
            d = b.register_seven(Color(actor), entry[2], entry[3], Color(entry[1]))
            to = "you" if d["to"] == self.human else d["to"].title()
            text = (f"{self._name(actor)} wants {_res_text(d['get'])} from {to} for {_res_text(d['give'])}, "
                    f"or the robber goes on {to}")
        else:
            d = b.answer_seven(bool(entry[1]))
            who = self._name(d["to"])
            text = f"  {who} {'agreed' if entry[1] else 'refused'}"
        self.actions.append(list(entry))
        self.log.append({"n": len(self.actions), "color": actor if entry[0] == "seven" else d["to"], "text": text})
        del self.log[:-LOG_MAX]
        events = b.take_events()
        if not self._replaying:
            try:
                deal_talk.react(self, events, len(self.actions))
            except Exception:  # noqa: BLE001 - talk only: a failed deal line never stops the game
                log.exception("deal lines failed")

    def answer_threat_human(self, accept: bool) -> None:
        """Your answer to a bot's threat at its 7 (accept only if you hold the cards it asks for)."""
        deal_web.check_answer(self, bool(accept))
        self._apply(["seven_answer", bool(accept)])

    def threat_pending(self) -> bool:
        """VA6b: a bot's 7-time threat waits for your answer."""
        return self._book is not None and deal_web.threat_for_you(self) is not None

    def _observe_voice(self, rec, pre: Optional[SignalSource] = None) -> None:
        """Shared view (public state, the public action, the human's events minus hidden cards) plus each bot's own
        model signals (VA4: its own beliefs, never another player's hidden cards)."""
        post = public_state(self.env.game.state, Color(self.human))
        w = self.env.winner
        live = not self._replaying
        why, self._why = self._why, {}
        deal_step = bool(self.trade and self.trade.get("promise")) and rec.action.action_type in (
            ActionType.OFFER_TRADE, ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE)
        act = public_action(rec, None if deal_step else self.trade)
        self._moves.append(tabletalk.move_text(act, self.voice.extractor.board))
        del self._moves[:-tabletalk.MOVES_KEPT]
        said = self.voice.observe(len(self.actions), self._vpub, post, act,
                           shared_events(self._pending, self.human), None if w is None else w.value, live=live,
                           sig=self._sig.get if live and self._sig is not None else None,
                           pre_sig=pre.get if live and pre is not None else None, why=why.get if live else None)
        self._vpub = post
        if live and not said and w is None:
            self._table_talk()
        if self._book is not None:  # VA6: deal lines (pitches, answers, follow-throughs, broken promises)
            events = self._book.take_events()
            if live:
                try:
                    deal_talk.react(self, events, len(self.actions))
                except Exception:  # noqa: BLE001 - talk only: a failed deal line never stops the game
                    log.exception("deal lines failed")

    # ------------------------------------------------------------ chat (output only: never read by a bot)
    def chat_human(self, text, now: Optional[float] = None) -> List[Dict[str, Any]]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        text = chat_text.clean(text)  # VA5d: what is stored and shown; the limit counts it
        if not text:
            raise ValueError("empty message")
        if len(text) > CHAT_MAX_CHARS:
            raise ValueError(f"message longer than {CHAT_MAX_CHARS} characters")
        now = time.monotonic() if now is None else now
        if now - self._last_chat_t < CHAT_MIN_INTERVAL_S:
            raise ChatRateLimited("at most one message per second")
        self._last_chat_t = now
        self.offer_draft = None
        self.chat_note = None
        haggled = self._haggle(text)
        if haggled is not None:
            return haggled
        dealt = deal_web.chat(self, text) if self._book is not None and self.parse_offers else None
        if dealt is not None:  # VA6: a deal draft (with its promise) or a gift request's answer
            if len(dealt) == 1 and self.offer_draft is None:  # VA5d: a gift request nobody answered: say so
                self.chat_note = NO_REPLY_OFF if getattr(self.voice.backend, "name", None) == "off" else NO_REPLY
            return dealt
        offer = self.parse_offer(text) if self.parse_offers else None
        if offer is None:  # VA5b: the bots that answer take their stances from their own signals
            talked = self._talk_reply(text)  # the chat model, with the code deciding yes/no; None: the template path below
            if talked is not None:
                return talked
            out = self.voice.human(self.version, text, self._vpub, sig=self._chat_signals())
            if len(out) == 1:  # VA5d: nobody could answer: say so, never a silent failure
                self.chat_note = NO_REPLY_OFF if getattr(self.voice.backend, "name", None) == "off" else NO_REPLY
            return out
        # VA5: an offer is only a draft: it pre-fills the trade window, and the bots answer once you send it
        self._draft = {"give": _vec(offer["give"]), "get": _vec(offer["get"]), "to": offer["to"],
                       "turn": int(self.env.game.state.num_turns)}  # a draft belongs to the turn it was typed in
        self.offer_draft = offer
        return self.voice.human(self.version, text, self._vpub, reply=False)

    TABLE_TALK_EVERY = 12  # actions between unprompted chat-model lines

    def _table_talk(self) -> None:
        """An unprompted table-talk line from the chat model (opt-in: tabletalk.start_talker), only when the usual voice said
        nothing at this action. Every colour is treated alike: the bots that apply a situation (from public facts) and have
        not spoken lately are candidates, one is picked by the action count. The model writes the line to code's focus
        note and a checker vets it; no line is better than a bad one."""
        t = tabletalk.get_talker()
        n = len(self.actions)
        if t is None or not self._moves or not self._talks() or self.voice.quiet or n - self._tt_last < self.TABLE_TALK_EVERY:
            return
        try:
            recent = {x["color"] for x in self.voice.chat[-6:]}
            recs = [r for r in tabletalk.records(self, self._moves, step=self.version) if r["eligible"] and r["speaker"] not in recent]
            if not recs:
                return
            rec = recs[n % len(recs)]
            sid = rec["eligible"][n % len(rec["eligible"])]
            line = t.table_line(rec, sid, [x["text"] for x in self.voice.chat if x["kind"] == "bot"])
        except Exception:  # noqa: BLE001 - chat only: a failed line is no line, never a broken game
            log.exception("chat model table talk failed")
            return
        if line:
            self._tt_last = n
            self.voice._add(self.version, rec["speaker"], "bot", line, intent=sid, src="chat_model")

    def _talk_reply(self, text: str) -> Optional[List[Dict[str, Any]]]:
        """The chat model's answer to a typed message (opt-in: tabletalk.start_talker). It reads the message, the code
        decides yes/no from public facts (reading.decide), the model writes a line that must match, and a checker vets
        it. Any miss (model not ready, an offer, an unreadable message, a failed check) returns None and the usual
        template reply is served. The bot is picked the same way for every colour: the one the message names, else a
        seeded pick; the human is just a colour."""
        t = tabletalk.get_talker()
        if t is None or not self._moves or not self._talks():
            return None
        try:
            recs = {r["speaker"]: r for r in tabletalk.records(self, self._moves, step=self.version)}
            low = chat_text.fold(text).lower()
            named = [b for b in self._order if b != self.human and b.lower() in low.split()]
            bot = named[0] if named else sorted(recs)[(self.version + len(self.voice.chat)) % len(recs)]
            rec = recs[bot]
            reading = t.read(rec, bot, self.human, None, text)
            if reading["act"] in ("counter_offer", "other"):
                return None  # offers are the trade window's job; an unreadable message gets the template reply
            vps = rec["vps"]
            target_lead = None
            if reading["act"] == "recruit":
                tg = reading["targets"][0].upper()
                if tg not in vps or tg in (bot, self.human):
                    return None
                top = max(vps.values())
                target_lead = vps[tg] >= 7 or (vps[tg] == top and top >= 5)  # an early tie is no threat
            robbed = any(m["kind"] == "rob" and m["actor"] == self.human and m["victim"] == bot for m in self.voice.marks)
            ahead = vps[self.human] > max(v for c, v in vps.items() if c != self.human)  # strictly: a tie is not "ahead"
            dec, why = chat_reading.decide(reading, you_lead=ahead,
                                           your_cards=rec["cards"][self.human], trusted=not robbed,
                                           target_lead=target_lead)
            seen = [x["text"] for x in self.voice.chat if x["kind"] == "bot"]
            line = t.reply(rec, bot, self.human, None, text, reading, dec, why, seen)
        except Exception:  # noqa: BLE001 - chat only: a failed model reply is the template reply, never a broken game
            log.exception("chat model reply failed")
            return None
        if line is None:
            return None
        mine = self.voice._add(self.version, self.human, "human", text, reading=reading)
        return [mine, self.voice._add(self.version, bot, "bot", line, intent="reply", src="chat_model", to_human=mine["id"])]

    def _haggle(self, text: str) -> Optional[List[Dict[str, Any]]]:
        """Your line as an answer to a bot's question, or a "why" about the offer in front of you; None: neither."""
        if self.question is not None:
            return self._settle(text)
        tr = self.trade
        if not (self._talks() and tr and tr["offerer"] != self.human and self.awaiting() == "human"
                and self.env.game.state.current_prompt == ActionPrompt.DECIDE_TRADE and haggle.asks_why(text)):
            return None
        c = tr["offerer"]
        mine = self.voice._add(self.version, self.human, "human", text)
        line = haggle.why(_res(tr["get"]), _res(tr["give"]), self._chat_signals()(c).needs, mine["id"])
        return [mine, self.voice._add(self.version, c, "bot", line, intent="why_offer", src="haggle")]

    def _questions(self, c: str, tr: Dict[str, Any]) -> bool:
        """Bot ``c``, about to refuse your offer, asks you to make your case: only when it gains but thinks you gain
        more, and at most once a turn."""
        turn = int(self.env.game.state.num_turns)
        if not (self.challenges and self.seat_kind[c] == "L2" and self._talks() and (turn, c) not in self._asked):
            return False
        why = self._answer_why(c, tr, False, True)
        if why["reason"] != "helps_you" or why["d_self"] <= 0:
            return False
        self._asked = self._asked + ((turn, c),)
        line = self.voice._add(self.version, c, "bot", haggle.pick(haggle.QUESTIONS, self.version + len(self._asked)),
                               intent="question_offer", src="haggle")
        self.question = {"bot": c, "line": line["id"]}
        return True

    def _settle(self, text: Optional[str]) -> List[Dict[str, Any]]:
        """Your answer (None: none, the popup ran out) decides the bot's yes or no."""
        c, st = self.question["bot"], self.env.game.state
        out = [] if text is None else [self.voice._add(self.version, self.human, "human", text)]
        vp = {p.value: TR.visible_vp(st, p) for p in st.colors}
        robbed = lambda since: any(m["kind"] == "rob" and m["actor"] == self.human and m["victim"] == c
                                   for m in self.voice.marks[since:])
        trusted = not any(robbed(since) for bot, since in self._promised if bot == c)
        yes, reason = (False, "weak") if text is None else haggle.judge(
            text, vp[self.human] >= max(vp.values()), TR.card_count(st, Color(self.human)), trusted)
        if reason == "promise":
            self._promised = self._promised + ((c, len(self.voice.marks)),)
        if text is not None:
            out.append(self.voice._add(self.version, c, "bot",
                                       haggle.pick((haggle.YES if yes else haggle.NO)[reason], out[0]["id"]),
                                       intent="settle_offer", src="haggle"))
        self.question = None
        self._why = {}
        self._apply(["accept" if yes else "reject"])
        return out

    def _chat_signals(self):
        """Each bot's own signals for the current state (VA5b: the stances of replies), or None when the voice is off."""
        if not self._talks():
            return None
        if self._sig is None:
            self._sig = self._signal_source()
        return self._sig.get

    def parse_offer(self, text: str) -> Optional[Dict[str, Any]]:
        """Spec VA5: the offer a chat line makes, from your side ({give, get, to (a bot colour or None), desc, text}),
        or None. Rules first, then the local reply model (when it is loaded) for trade talk the rules miss. A target
        that is not one of the bots (yourself) means it is not an offer. Never changes the game. VA5d: the parser reads
        the folded text (look-alike letters as the letters they show), and once the game is over nothing is an offer."""
        if self.env.done:
            return None
        offer = trade_parse.parse(chat_text.fold(text), llm=self._offer_llm())
        if offer is None:
            return None
        to = offer["to"].upper() if offer["to"] else None
        if to is not None and (to == self.human or to not in self._order):
            return None
        name = lambda c: c.lower() if c else "everyone"
        out = {"give": offer["give"], "get": offer["get"], "to": to}
        out["desc"] = trade_parse.describe(out, name)
        hand = TR.own_hand(self.env.game.state, Color(self.human))
        short = any(n > hand[RES5.index(r)] for r, n in offer["give"].items())
        out["text"] = f"offer ready: {out['desc']}, " + ("but you don't have those cards" if short else "press Offer to send")
        return out

    def _offer_llm(self):
        r = self.voice.replier
        return getattr(r, "offer_json", None) if r is not None else None

    def nudge_human(self, version, level) -> Optional[Dict[str, Any]]:
        """An idle nudge (Spec VA2), only on the human's own turn while they are to move at this exact version (not
        a discard or a trade answer during someone else's turn); None if not allowed (wrong level or turn, more than
        2 this turn: the voice director enforces it from the saved chat)."""
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("version must be an integer")
        if isinstance(level, bool) or not isinstance(level, int) or level not in (1, 2):
            raise ValueError("level must be 1 or 2")
        st = self.env.game.state
        if version != self.version or self.awaiting() != "human" or st.colors[st.current_turn_index].value != self.human:
            return None
        return self.voice.nudge(self.version, level, int(st.num_turns), self._vpub)

    def apply_human(self, index: int) -> None:
        if self.awaiting() != "human":
            raise PermissionError("not your turn")
        if self.threat_pending():  # VA6b: the legal moves are the bot's robber moves; yours is the answer
            raise PermissionError("answer the threat first")
        if index not in self.env.legal_actions():
            raise ValueError("illegal action")
        self._apply(index)

    # ------------------------------------------------------------ player trades (human side)
    def offer_human(self, give, get, to: Optional[str] = None, promise: Optional[Dict[str, str]] = None) -> None:
        if self.awaiting() != "human" or not self._main_phase(self.human):
            raise PermissionError("you can offer a trade on your turn, after rolling")
        g, r = _vec(give), _vec(get)
        if not sum(g) or not sum(r):
            raise ValueError("an offer must give and ask for at least one card")
        if any(a and b for a, b in zip(g, r)):
            raise ValueError("you cannot give and ask for the same resource")
        if any(x > h for x, h in zip(g, TR.own_hand(self.env.game.state, Color(self.human)))):
            raise ValueError("you don't have those cards")
        if to is not None and (to not in self._order or to == self.human):
            raise ValueError("unknown player")
        bp = deal_web.book_promise(promise) if self._book is not None else None  # VA6: a deal's promise
        d, self._draft = self._draft, None
        if d is not None and (d["give"], d["get"], d["to"], d["turn"]) == (g, r, to, int(self.env.game.state.num_turns)) \
                and d.get("promise") == bp:
            self.typed_offers.add(len(self.actions))  # VA5: sent from a typed draft (the answers are must-say)
        self._apply(["offer", list(g), list(r), to] + ([bp] if bp else []))

    def respond_human(self, accept: bool) -> None:
        if self.question is not None:  # the web's timer: you never answered the bot's question
            self._settle(None)
            return
        if self.awaiting() != "human" or self.env.game.state.current_prompt != ActionPrompt.DECIDE_TRADE:
            raise PermissionError("no offer to answer")
        if accept and not any(a.action_type == ActionType.ACCEPT_TRADE for a in self.env.game.playable_actions):
            raise ValueError("you don't have the cards asked for")
        self._apply(["accept" if accept else "reject"])

    def confirm_human(self, partner: Optional[str]) -> None:
        """Trade with ``partner`` (one of the players who accepted), or cancel with None."""
        if self.awaiting() != "human" or self.env.game.state.current_prompt != ActionPrompt.DECIDE_ACCEPTEES:
            raise PermissionError("no accepted offer to confirm")
        if partner is None:
            self._apply(["cancel"])
            return
        if partner not in [a.value[10].value for a in self.env.game.playable_actions
                           if a.action_type == ActionType.CONFIRM_TRADE]:
            raise ValueError("that player did not accept")
        self._apply(["confirm", partner])

    # ------------------------------------------------------------ AI side
    def _trader(self, c: str):
        if c not in self._traders:
            if self.seat_kind[c] == "L2":
                from catan_rl.rl.agent import load_net
                from catan_rl.trade.valuer import ValueTrader
                self._traders[c] = ValueTrader(Color(c), load_net(DEFAULT_CHECKPOINT))
            else:
                self._traders[c] = TR.RuleTrader(Color(c))
        return self._traders[c]

    def _step_trade(self) -> bool:
        """One AI trade step (answer, confirm, or open an offer in its trade window). False if none."""
        st, g = self.env.game.state, self.env.game
        c = self._current()
        if self._book is not None and self._book.rules == "va6b":  # VA6b: a 7-time threat, or a punishment at once
            e = deal_web.seven_step(self, c)
            if e is not None:
                self._apply(e)
                return True
            a = deal_web.punish(self, c)
            if a is not None:
                self._apply(a)
                return True
        if st.current_prompt == ActionPrompt.DECIDE_TRADE:
            tr = self.trade
            can = any(a.action_type == ActionType.ACCEPT_TRADE for a in g.playable_actions)
            if (tr.get("promise") or {}).get("deal") is not None:  # VA6b: the trade agreed at a 7: the target pays
                self._apply(["accept" if c == tr["to"] and can else "reject"])
                return True
            asked = c not in (tr["offerer"], self.human) and tr["to"] in (None, c)
            if tr.get("promise") and self._book is not None:  # VA6: a deal
                yes = asked and can and deal_web.answer(self, c, tr)
                self._apply(["accept" if yes else "reject"])
                return True
            yes = asked and can and self._trader(c).respond(self.env, Color(tr["offerer"]), tr["give"], tr["get"])
            if asked and can and not yes and tr["offerer"] == self.human and self._questions(c, tr):
                return True
            if asked and tr["offerer"] == self.human and self._talks():
                try:
                    self._why = {c: self._answer_why(c, tr, yes, can)}
                except Exception:  # noqa: BLE001 - talk only: a failed reason means a plain answer, never a stuck bot
                    log.exception("reasons for %s's answer failed; plain answer", c)
                    self._why = {}
            self._apply(["accept" if yes else "reject"])
            return True
        if st.current_prompt == ActionPrompt.DECIDE_ACCEPTEES:
            options = [a.value[10] for a in g.playable_actions if a.action_type == ActionType.CONFIRM_TRADE]
            if self.trade.get("promise") and self.trade["to"]:  # VA6: a bot's deal goes to its target only
                p = next((o for o in options if o.value == self.trade["to"]), None)
                self._apply(["confirm", p.value] if p is not None else ["cancel"])
                return True
            p = self._trader(c).choose(self.env, options, self.trade["give"], self.trade["get"])
            self._apply(["confirm", p.value] if p is not None else ["cancel"])
            return True
        if c != self.human and self._main_phase(c):
            if self._book is not None:
                e = deal_web.agreed_entry(self, c)
                if e is not None:  # VA6b: the trade agreed at its 7 goes out first
                    self._apply(e)
                    return True
            w = self._window.get((st.num_turns, c), {"offers": 0, "tried": [], "closed": False})
            if self._book is not None and not w["closed"] and not w.get("ext_checked"):
                w = self._window.setdefault((st.num_turns, c), w)
                w["ext_checked"] = True  # VA6: one extortion check per window, before its usual offers
                ext = deal_web.extortion(self, c)
                if ext is not None:
                    self._apply(ext)
                    return True
            t = self._trader(c)
            if not w["closed"] and w["offers"] < t.max_offers:
                props = [p for p in t.proposals(self.env) if p not in w["tried"]]
                if props:
                    self._apply(["offer", list(props[0][0]), list(props[0][1]), None])
                    return True
        return False

    def _answer_why(self, c: str, tr: Dict[str, Any], yes: bool, can: bool) -> Dict[str, Any]:
        """Spec VA5: why bot ``c`` answers your offer the way it does, from its own trade logic only (its own hand,
        its own signals and value head, your public view). Talk only: the decision ``yes`` is already made and never
        changes. ``reason``, each the claim its lines make:
        accept: ``need`` (a card it gets is one of its own needs) or ``good`` (it says no reason);
        reject: ``cant`` (it holds fewer of a card you asked for than you asked), ``leader`` (the near-win rule: you
        are at 8+ visible VP and the trade could complete a build for you), ``no_need`` (L2: no card it gets has
        any marginal value to it), ``ripoff`` (it would lose value: its value head for L2, its trade value for rule
        bots), ``helps_you`` (L2: it gains, but you gain more by its estimate) or ``not_worth`` (it gains too
        little to be worth it). ``want``: the card it gets that it values most (a needed one for ``need``);
        ``spare``: the one it values least; ``lack``: a card you asked for that it holds too few of (else the first
        you asked for)."""
        st, g = self.env.game.state, self.env.game
        me, you = Color(c), Color(tr["offerer"])
        hand = TR.own_hand(st, me)
        gets = [RES5[i] for i, n in enumerate(tr["give"]) if n]
        asks = [RES5[i] for i, n in enumerate(tr["get"]) if n]
        lack = next((r for r in asks if hand[RES5.index(r)] < tr["get"][RES5.index(r)]), asks[0])
        near = TR.near_win_refusal(st, you, tr["give"], tr["get"])
        out: Dict[str, Any] = {"src": self.seat_kind[c], "lack": lack, "want": gets[0], "spare": gets[0], "top": None}
        if self.seat_kind[c] != "L2":
            tv = float(TR.trade_value(st, me, give=tr["get"], get=tr["give"]))
            out["reason"] = ("good" if yes else "cant" if not can else "leader" if near
                             else "ripoff" if tv < 0 else "not_worth")
            out["value"] = round(tv, 6)
            return out
        sg = self._sig.get(c) if self._sig is not None else self._signal_source().get(c)
        marg = {r: sg.marginal[RES5.index(r)] for r in gets}
        needed = [r for r in gets if r in sg.needs]
        out.update(want=max(needed or gets, key=lambda r: (marg[r], -RES5.index(r))),
                   spare=min(gets, key=lambda r: (marg[r], RES5.index(r))), top=sg.top)
        d_self, d_part = self._trader(c).valuer.parts(g, me, [(tuple(tr["get"]), tuple(tr["give"]))], [you])
        ds, dp = float(d_self[0, 0]), float(d_part[0, 0])
        if yes:
            out["reason"] = "need" if needed else "good"
        elif not can:
            out["reason"] = "cant"
        elif near:
            out["reason"] = "leader"
        elif all(marg[r] <= 0 for r in gets):
            out["reason"] = "no_need"
        else:
            out["reason"] = "ripoff" if ds < 0 else "helps_you" if dp > ds else "not_worth"
        out.update(d_self=round(ds, 6), d_part=round(dp, 6))
        return out

    def step_ai(self) -> None:
        if self.awaiting() != "ai":
            raise PermissionError("no AI or forced move pending")
        if self._step_trade():
            return
        acts = self.env.game.playable_actions
        cur = self.env.current_player()
        if len(acts) == 1:
            self._apply(to_index(acts[0]))
            return
        c = cur.value
        if c not in self._agents:
            self._agents[c] = _make_agent(self.seat_kind[c], cur)
        agent = self._agents[c]
        if self._book is not None:  # VA6: promises kept, threats followed through (the plain move otherwise)
            self._apply(deal_web.move(self, c, cur, agent))
            return
        if isinstance(agent, Player):
            self._apply(to_index(agent.decide(self.env.game, acts)))
        else:
            self._apply(int(agent(self.env, cur)))

    # ------------------------------------------------------------ public log (human's view)
    def _name(self, c: str) -> str:
        return "You" if c == self.human else c.title()

    def _log(self, actor: str, rec, events: List[object]) -> None:
        a, t = rec.action, rec.action.action_type
        who = self._name(actor)
        lines: List[str] = []
        last: Dict[str, Any] = {"color": actor, "type": t.value}
        if t == ActionType.ROLL:
            d = list(rec.result)
            last["dice"] = d
            lines.append(f"{who} rolled {sum(d)} ({d[0]}+{d[1]})")
        elif t in (ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY):
            kind = {ActionType.BUILD_ROAD: "road", ActionType.BUILD_SETTLEMENT: "settlement",
                    ActionType.BUILD_CITY: "city"}[t]
            last["target"] = f"{min(a.value)}-{max(a.value)}" if kind == "road" else a.value
            lines.append(f"{who} built a {kind}")
        elif t == ActionType.BUY_DEVELOPMENT_CARD:
            card = next((e.card for e in events if isinstance(e, ev.DevBuyEvent) and e.card), None)
            lines.append(f"{who} bought a development card" + (f" ({card.replace('_', ' ').lower()})" if card else ""))
        elif t == ActionType.PLAY_KNIGHT_CARD:
            lines.append(f"{who} played a knight")
        elif t == ActionType.PLAY_ROAD_BUILDING:
            lines.append(f"{who} played road building")
        elif t == ActionType.PLAY_YEAR_OF_PLENTY:
            lines.append(f"{who} played year of plenty: " + " + ".join(RES_NAME[x] for x in a.value))
        elif t == ActionType.PLAY_MONOPOLY:
            m = next((e for e in events if isinstance(e, ev.MonopolyEvent)), None)
            lines.append(f"{who} played monopoly on {RES_NAME[a.value]}" + (f" and took {m.total}" if m else ""))
            last["monopoly"] = {"res": RES_NAME[a.value], "total": int(m.total) if m else 0}  # already public in the log line above
        elif t == ActionType.MOVE_ROBBER:
            coord, victim = a.value
            tid = self._tile_ids[coord]
            last["target"] = tid
            s = f"{who} moved the robber to tile {tid}"
            if victim is not None:
                st = next((e for e in events if isinstance(e, ev.StealEvent)), None)
                known = EV_RES[st.card] if st is not None and st.card else None  # only if the human was thief or victim
                card = f" ({known})" if known else ""
                last["steal"] = {"thief": actor, "victim": victim.value, "card": known}
                s += f" and stole from {self._name(victim.value)}{card}"
            lines.append(s)
        elif t == ActionType.MARITIME_TRADE:
            give = [x for x in a.value[:4] if x is not None]
            lines.append(f"{who} traded {len(give)} {RES_NAME[give[0]]} for 1 {RES_NAME[a.value[4]]}")
        elif t == ActionType.DISCARD_RESOURCE:
            lines.append(f"{who} discarded 1 {RES_NAME[a.value]}")
        elif t == ActionType.END_TURN:
            lines.append(f"{who} ended the turn")
        elif t == ActionType.OFFER_TRADE and self.trade:
            to = f" to {self._name(self.trade['to'])}" if self.trade["to"] else ""
            lines.append(f"{who} offered {_res_text(self.trade['give'])} for {_res_text(self.trade['get'])}{to}")
        elif t == ActionType.ACCEPT_TRADE:
            lines.append(f"  {who} accepted")
        elif t == ActionType.REJECT_TRADE and not self.env.game.state.is_resolving_trade and self.trade:
            lines.append("  No one accepted")
        elif t == ActionType.CONFIRM_TRADE and self.trade:
            partner = a.value[10].value
            last["trade"] = {"offerer": actor, "partner": partner,
                             "give": _res(self.trade["give"]), "get": _res(self.trade["get"])}
            lines.append(f"{who} traded {_res_text(self.trade['give'])} for {_res_text(self.trade['get'])}"
                         f" with {self._name(partner)}")
        elif t == ActionType.CANCEL_TRADE:
            lines.append(f"  {who} cancelled the offer")
        if t in (ActionType.ROLL, ActionType.BUILD_SETTLEMENT):
            gains: Dict[str, Dict[str, int]] = {}
            for e in events:
                if isinstance(e, ev.ProductionEvent):
                    lines.append(f"  {self._name(e.player)} got {_cards(e.cards)}")
                    g = {EV_RES.get(r, r.lower()): int(n) for r, n in sorted((e.cards or {}).items()) if n}
                    if g:
                        gains[e.player] = g
            if t == ActionType.ROLL:
                last["gains"] = gains
        last["n"] = len(self.actions)  # which action this is: a bot's threat steps add log lines but leave `last` alone, so the page keys its effects on this
        self.last = last
        for s in lines:
            self.log.append({"n": len(self.actions), "color": actor, "text": s})
        del self.log[:-LOG_MAX]

    # ------------------------------------------------------------ browser payload
    def payload(self) -> Dict[str, Any]:
        obs = self.env.observed_state(Color(self.human))
        st = self.env.game.state
        aw = self.awaiting()
        legal = []
        threat = deal_web.public_threat(self) if self._book is not None else None
        if aw == "human" and threat is None:  # VA6b: while a 7-time threat waits, you can only answer it
            by_idx = {to_index(a): a for a in self.env.game.playable_actions if a.action_type not in DOMESTIC}
            for i in self.env.legal_actions():
                legal.append({"index": i, **describe_action(by_idx[i], self._tile_ids)})
        players = []
        for c in obs["seat_order"]:
            p = obs["players"][c]
            row = {
                "color": c, "kind": self.seat_kind[c], "is_human": c == self.human,
                "vp": p["victory_points"], "cards": p["num_resources"], "dev_cards": p["num_dev_cards"],
                "knights": p["played_dev"]["KNIGHT"], "road_length": p["longest_road_length"],
                "longest_road": bool(p["has_road"]), "largest_army": bool(p["has_army"]),
                "roads_left": p["roads_available"], "settlements_left": p["settlements_available"],
                "cities_left": p["cities_available"],
                "devs_used": dict(p["played_dev"]),
            }
            if c == self.human:
                row["hand"] = {RES_NAME[r]: n for r, n in p["hand"].items()}
                row["dev_hand"] = dict(p["dev_cards"])
                row["actual_vp"] = p["actual_victory_points"]
            elif self.env.winner is not None:  # the game is over: everyone's real points (with any victory point cards) are shown
                gs = self.env.game.state
                row["actual_vp"] = int(gs.player_state[f"P{gs.color_to_index[Color(c)]}_ACTUAL_VICTORY_POINTS"])
            players.append(row)
        winner = self.env.winner
        trade = None
        if self.trade:
            tr = self.trade
            trade = {"offerer": tr["offerer"], "to": tr["to"], "give": _res(tr["give"]), "get": _res(tr["get"]),
                     "responses": dict(tr["responses"]),
                     "stage": "confirming" if st.current_prompt == ActionPrompt.DECIDE_ACCEPTEES else "responding"}
            if aw == "human" and st.current_prompt == ActionPrompt.DECIDE_TRADE:
                trade["can_accept"] = any(a.action_type == ActionType.ACCEPT_TRADE for a in self.env.game.playable_actions)
            if tr.get("promise") and self._book is not None:
                trade["promise"] = deal_web.public_promise(self, tr)
        return {
            "id": self.gid, "version": self.version, "human": self.human,
            "awaiting": aw, "current": obs["current_player"], "prompt": obs["prompt"],
            "turn": obs["turn"], "initial_phase": obs["is_initial_build_phase"],
            "done": self.env.done, "winner": None if winner is None else winner.value,
            "trade": trade,
            **({"question": self.question} if self.question is not None else {}),
            "can_offer": aw == "human" and self._main_phase(self.human),
            "board": self.board,
            "robber": self._tile_ids[obs["robber"]],
            "buildings": [{"node": n, "color": c, "kind": k.lower()} for n, c, k in obs["buildings"]],
            "roads": [{"edge": f"{e[0]}-{e[1]}", "color": c} for e, c in obs["roads"]],
            "bank": dict(zip(["wood", "brick", "sheep", "wheat", "ore"], obs["bank"])),
            "dev_deck": obs["dev_deck_size"],
            "players": players,
            "legal": legal,
            "last": self.last,
            "log": self.log[-80:],
            "vp_to_win": getattr(st, "vps_to_win", 10),
            "chat": self.voice.recent(60),
            "voices": self.voice.voices(),
            "voice_quiet": self.voice.quiet,
            **({"deals": self._book.public()} if self._book is not None else {}),
            **({"threat": threat} if threat is not None else {}),
        }


class Store:
    """In-memory sessions plus one JSON file per game (resume across server restarts)."""

    def __init__(self, root: Path, max_games: int = 0):
        self.max_games = max_games  # 0: keep every game; else the least recently played are deleted
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.games: Dict[str, GameSession] = {}
        self.lock = threading.Lock()

    def _path(self, gid: str) -> Path:
        return self.root / f"{gid}.json"

    def put(self, s: GameSession) -> None:
        with self.lock:
            self.games[s.gid] = s
        self.save(s)
        self._prune()

    def _prune(self) -> None:
        """Keeps the ``max_games`` most recently saved games, on disk and in memory."""
        if not self.max_games:
            return
        with self.lock:
            saved = sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
            for path in saved[self.max_games:]:
                path.unlink(missing_ok=True)
                self.games.pop(path.stem, None)

    def save(self, s: GameSession) -> None:
        tmp = self._path(s.gid).with_suffix(".tmp")
        tmp.write_text(json.dumps(s.to_dict()))
        tmp.replace(self._path(s.gid))

    def get(self, gid: str) -> Optional[GameSession]:
        if not GAME_ID.fullmatch(gid):  # VA5d: a 300-character id used to raise "file name too long" (a 500)
            return None
        with self.lock:
            s = self.games.get(gid)
            if s is None and self._path(gid).exists():
                s = self.games[gid] = GameSession.from_dict(json.loads(self._path(gid).read_text()))
            return s
