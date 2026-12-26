"""Per-game voice state (Specs VA0, VA2): profiles, intent extraction, talk rate, exchanges, nudges and the chat.

The session calls ``observe`` after EVERY applied action (``live=False`` while replaying a saved game, so
trackers are rebuilt but no line is generated), ``start`` once for a new game, ``human`` for chat messages and
``nudge`` for the idle endpoint. Lines are persisted in ``chat`` and never regenerated on resume. Chat lines are
``{id, n, color, kind: bot|human, text}`` plus metadata (``intent``, ``src``, ``tid``, ``turn``, ``level``);
``n`` is the game version (action count) when said.

VA2: no repeats within a game (``Memory``: never the same line, never the same sentence, compared lowercased
without punctuation, vocatives or regional words, and never the same core template twice for one bot), rebuilt
from the saved chat so a resumed game behaves the same. Exchanges: at a big moment the bot a line is aimed at
(or another bot) may answer, and sometimes the first speaker gets a third line; 1 to ``MAX_EXCHANGES`` per game.

VA4: ``observe`` takes each bot's own model signals (``sig`` after the action, ``pre_sig`` before it) for the politics
and truth intents. A bluffable statement (a threat call, a roll plea's number, a line about its own odds) is a bluff
on the bot's hidden bluff index: the k-th statement it makes is a bluff iff floor((k+1)b + u) > floor(kb + u) (b its
index, u its own uniform phase), so each statement is a bluff with probability exactly b and its realized rate stays
within 1/k of b. The truth, what was said and whether it was a bluff stay in the line's server-side metadata
(``recent`` never sends them). A bot declares kingmaker at most once a game, at most ``MAX_PLAYFUL`` playful
"fuck you <player>" / "gg fuckers" lines a game, a bot at 8+ visible VP only says must-say lines (rate.py, exchanges
too), and quiet mode (``set_quiet``) keeps only replies, trades with you, idle nudges and game over (no greetings).
"""
from __future__ import annotations

import math
import os
import re
import time
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from catan_rl.voice import chat_text, rate, reply_plan, understand
from catan_rl.voice.backends import line_seed
from catan_rl.voice.intents import EXCHANGE_TRIGGERS, NEAR_WIN, Intent, IntentExtractor, colour_of, name_for
from catan_rl.voice.profile import (NUDGE_STREAM, RATE_STREAM, REPLY_STREAM, VoiceProfile, bluff_index, game_profiles,
                                    voice_rng)
from catan_rl.voice.profile import ACCENT_SETS, DEFAULT_ACCENTS  # Spec VA8c
from catan_rl.voice.notice import DevHistory
from catan_rl.voice.shared import StaticBoard
from catan_rl.voice.template_pools import MARKER_WORDS
from catan_rl.voice.templates import ENTRY_BY_TID
from catan_rl.voice.validator import heated, playful

CHAT_KEEP = 1000  # stored lines per game (the payload shows the last 60)
CONTEXT = 6  # bot lines a backend sees (the VA3 student; templates ignore them)
MAX_EXCHANGES = 6
P_EXCHANGE = {"robbery": 0.2, "plea": 0.15, "callout": 0.3, "blocked": 0.45, "trade": 0.3, "gameover": 0.5}
P_THIRD = 0.3
MAX_NUDGES = 2  # per turn
MAX_PLAYFUL = 2  # VA4: "fuck you <player>" / "gg fuckers" lines per game
BLUFF_STREAM = 6  # VA4: each bot's bluff-schedule phase (voice RNG)
ODDS_CONDS = frozenset({"odds_low", "odds_high", "robbed_odds_low", "robbed_odds_high"})
REASON_CONDS = frozenset({"yes_need", "no_need", "no_ripoff", "no_worth", "no_helps", "no_leader", "no_leader_top",
                          "no_cant"})  # VA5: the answer says why
VOCATIVES = frozenset({"bro", "guys", "everyone", "all", "yall", "red", "blue", "white", "orange"}) | MARKER_WORDS


def sentences(text: str) -> List[str]:
    """A line's sentences, normalized for the no-repeat rule: lowercase, no punctuation, no regional words,
    no vocatives at either end."""
    out = []
    for part in re.split(r"[.!?]+", text.lower()):
        toks = [t for t in re.findall(r"[a-z0-9']+", part) if t not in MARKER_WORDS]
        while toks and toks[0] in VOCATIVES:
            toks.pop(0)
        while toks and toks[-1] in VOCATIVES:
            toks.pop()
        if toks:
            out.append(" ".join(toks))
    return out


ECHO_LINES = 8  # a model reply may not echo any of the last 8 bot lines
REPLY_BUDGET_S = float(os.environ.get("CATAN_REPLY_TOTAL", "0.9"))  # VA5b: a whole reply (reading, plan, every line)
MIN_MODEL_S = 0.25  # the model reads or rephrases only with at least this much of the budget left
FOCUS_ACTIONS = 20  # a public action this recent can put a player in focus ("him", "this guy")
ROB_WORDS = re.compile(r"\b(rob|robbed|robbing|robber|stole|steal|stealing)\b")
DEV_WORDS = re.compile(r"\bdev(s|elopment)?\b")  # a count question about dev cards (public counts), not resources
ARGUES_YOU = frozenset({"pb_you", "out_you", "argue", "ww_you", "isw_no_you", "why_you", "cb_you"})


def _words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z']+", text.lower()) if w not in MARKER_WORDS]


def echoes(text: str, recent: List[str]) -> bool:
    """True if a model reply copies a recent bot line: the same first two words or a shared three-word phrase
    (regional words ignored). Small models copy their context, so a phrase can loop through every reply."""
    w = _words(text)
    grams = {tuple(w[i:i + 3]) for i in range(len(w) - 2)}
    for r in recent:
        v = _words(r)
        if (len(w) >= 2 and w[:2] == v[:2]) or grams & {tuple(v[i:i + 3]) for i in range(len(v) - 2)}:
            return True
    return False


def reply_plan_colours(text: str) -> List[str]:
    """The player colours a line names."""
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w in understand.COLOURS]


def names_self(text: str, colour: str) -> bool:
    """True if a bot's line names its own colour (small models talk about themselves in the third person or copy
    a vocative aimed at them)."""
    return colour.lower() in re.findall(r"[a-z]+", text.lower())


def back_role(first: Intent, role: str) -> str:
    """The role of the first speaker's last word in an exchange: a robber who gloated, a caller an ally backed,
    the winner; otherwise "back" (the victim, the pleader, the blocked bot, the trader, a caller the leader
    answered, a loser)."""
    if first.type == "robber_by_me":
        return "back_robber"
    if role == "ally":
        return "back_ally"
    if first.type == "win_mine":
        return "back_winner"
    return "back"


def _ally(x: Dict[str, Any]) -> bool:
    """A bot-to-bot exchange line where another bot joined a callout (its second step, role "ally")."""
    if x.get("intent") != "exchange" or x.get("step") != 2:
        return False
    e = ENTRY_BY_TID.get(x.get("tid") or "")
    return x.get("role") == "ally" or (e is not None and e.cond == "ex:callout:ally")


class Memory:
    """What the bots already said this game (bot lines only)."""

    def __init__(self, chat: Optional[List[Dict[str, Any]]] = None):
        self.lines: Set[str] = set()
        self.sents: Set[str] = set()
        self.tids: Dict[str, Set[str]] = {}
        for x in chat or []:
            if x.get("kind") == "bot":
                self.add(x["color"], x.get("tid"), x["text"])

    def ok(self, color: str, tid: Optional[str], text: str) -> bool:
        s = sentences(text)
        return bool(s) and " / ".join(s) not in self.lines and not any(x in self.sents for x in s) and (
            tid is None or tid not in self.tids.get(color, set()))

    def add(self, color: str, tid: Optional[str], text: str) -> None:
        s = sentences(text)
        self.lines.add(" / ".join(s))
        self.sents.update(s)
        if tid:
            self.tids.setdefault(color, set()).add(tid)


class VoiceDirector:
    def __init__(self, seed: int, order: List[str], listener: str, board: StaticBoard, backend,
                 profiles: Optional[Dict[str, Dict[str, Any]]] = None, chat: Optional[List[Dict[str, Any]]] = None,
                 replier: Optional[Callable[..., Optional[Any]]] = None, quiet: bool = False,
                 accents: str = DEFAULT_ACCENTS):
        if accents not in ACCENT_SETS:
            raise ValueError(f"accents must be one of {ACCENT_SETS}")
        self.seed, self.order, self.listener, self.backend = int(seed), list(order), listener, backend
        self.accents = accents  # VA8c: the game's accent set (saved with it, so a resumed game keeps it)
        self.seats = {c: i for i, c in enumerate(self.order)}
        self.bots = [c for c in self.order if c != listener]
        self.quiet = bool(quiet)
        if profiles:
            self.profiles: Dict[str, VoiceProfile] = {
                c: VoiceProfile.from_dict(profiles[c]) if "bluff" in profiles[c]
                else replace(VoiceProfile.from_dict(profiles[c]), bluff=bluff_index(self.seed, self.seats[c]))
                for c in self.bots}  # a game saved before VA4 gets the bluff index a new game would draw
        else:
            drawn = game_profiles(self.seed, [self.seats[c] for c in self.bots], self.accents)
            self.profiles = {c: drawn[self.seats[c]] for c in self.bots}
        self.chat: List[Dict[str, Any]] = list(chat or [])
        self._next_id = max((int(x["id"]) for x in self.chat), default=0) + 1
        self.memory = Memory(self.chat)
        self.extractor = IntentExtractor(self.order, listener, board)
        self.replier = replier
        self.events: List[Dict[str, Any]] = []  # recent public events, for the model's free replies
        self._pub: Optional[Dict[str, Any]] = None
        self.last_candidates: List[Intent] = []
        self._stated: Optional[Intent] = None  # the last realized intent as said (VA4: after any bluff)
        self.sources: Dict[str, int] = {}
        # VA5b: public actions that put a player in focus or count as targeting you, rebuilt by every replay
        self.marks: List[Dict[str, Any]] = []
        self.devs = DevHistory()  # public dev-card counts over time (notice.py)
        self.robbed_you: Set[str] = set()  # every bot that did you a "why did u rob me" can mean (a denial must be true)
        self.last_reply_s: Optional[float] = None  # wall time of the last reply (latency gate)
        self.on_line: Optional[Callable[[Dict[str, Any]], None]] = None  # VA8: each new bot line (TTS prefetch, output only)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        d = {"profiles": {c: p.to_dict() for c, p in self.profiles.items()}, "chat": self.chat, "quiet": self.quiet}
        if self.accents != DEFAULT_ACCENTS:  # v1 games save exactly as before VA8c
            d["accents"] = self.accents
        return d

    def set_quiet(self, quiet: bool) -> None:
        self.quiet = bool(quiet)

    def voices(self) -> Dict[str, Dict[str, Any]]:
        return {c: self.profiles[c].summary() for c in self.bots}

    def recent(self, k: int = 60) -> List[Dict[str, Any]]:
        return [{key: x[key] for key in ("id", "n", "color", "kind", "text")} for x in self.chat[-k:]]

    def exchanges(self) -> int:
        return sum(1 for x in self.chat if x.get("intent") == "exchange" and x.get("step") == 2)

    # ------------------------------------------------------------------ lines
    def context(self) -> List[Dict[str, Any]]:
        """What a backend sees of the chat: the last CONTEXT unprompted bot lines (event lines and exchanges). The
        human's messages and the replies to them are left out, so nothing he types reaches the VA3 student (the
        reply model answers him), and serving matches the training games, which have no human chat."""
        return [x for x in self.chat if x["kind"] == "bot" and x.get("intent") not in rate.PROMPTED][-CONTEXT:]

    def _add(self, n: int, color: str, kind: str, text: str, **meta) -> Dict[str, Any]:
        line = {"id": self._next_id, "n": int(n), "color": color, "kind": kind, "text": text, **meta}
        self._next_id += 1
        self.chat.append(line)
        self._trim()
        if kind == "bot":
            self.memory.add(color, meta.get("tid"), text)
            if self.on_line is not None:
                try:
                    self.on_line(line)
                except Exception:  # noqa: BLE001 - talk output only: a failed hook never touches the game
                    pass
        return line

    def _trim(self) -> None:
        """Keep at most ``CHAT_KEEP`` lines, dropping your oldest messages, replies and nudges first. The bots'
        unprompted lines stay (at most about 30 a game), and so does every line with a bluff record (a reply or an
        answer that stated something bluffable): the soft cap, the exchanges, the bluff schedules and the playful and
        kingmaker limits are all counted from them."""
        extra = len(self.chat) - CHAT_KEEP
        if extra <= 0:
            return
        drop = [k for k, x in enumerate(self.chat)
                if (x["kind"] != "bot" or x.get("intent") in rate.PROMPTED) and not x.get("bluffable")][:extra]
        gone = set(drop)
        self.chat[:] = [x for k, x in enumerate(self.chat) if k not in gone]

    # ------------------------------------------------------------------ VA4 bluffing and limits
    def _phase(self, c: str) -> float:
        return float(voice_rng(BLUFF_STREAM, self.seed, self.seats[c]).random())

    def statements(self, c: str, reason: bool = False) -> int:
        """Bluffable statements bot ``c`` has made this game (the saved chat is the only record): VA4's (threats, odds,
        needs) or, with ``reason``, VA5's reasons for its answers to your offers (a schedule of their own)."""
        return sum(1 for x in self.chat if x.get("color") == c and x.get("bluffable")
                   and (x["bluffable"] == "reason") == reason)

    def _bluff_now(self, c: str, reason: bool = False) -> bool:
        k, b = self.statements(c, reason), self.profiles[c].bluff
        u = float(voice_rng(BLUFF_STREAM, self.seed, self.seats[c], 1).random()) if reason else self._phase(c)
        return math.floor((k + 1) * b + u) > math.floor(k * b + u)

    def _apply_bluff(self, it: Intent) -> Tuple[Intent, Optional[Dict[str, Any]]]:
        """The intent as the bot will state it, and the bluff record (None if it states nothing bluffable)."""
        m = it.meta or {}
        kind, alts = m.get("bluff_kind"), m.get("alts") or []
        if not kind or not alts:
            return it, None  # nothing it could say instead: not a bluffable statement
        rec = {"bluffable": kind, "truth": m["truth"], "said": m["truth"], "bluff": False}
        if not self._bluff_now(it.speaker, reason=kind == "reason"):
            return it, rec
        alt, f = alts[0], dict(it.facts)
        if kind == "reason":  # VA5: which other reason it claims, from its own stream (one draw a statement)
            k = self.statements(it.speaker, reason=True)
            alt = alts[int(voice_rng(BLUFF_STREAM, self.seed, self.seats[it.speaker], 2, k).integers(len(alts)))]
        if kind == "threat":
            nm = name_for(alt, it.speaker, self.listener)
            vp = int(f["table"][nm]["vp"])
            f.update(target=nm, target_vp=vp)
            if it.type == "leader_target":
                f.update(subject=nm, leader=nm, vp=vp)
            elif it.type == "robber_deflect":
                f["subject"] = nm
        else:
            f[m["field"]] = alt
        rec.update(said=alt, bluff=True)
        return replace(it, facts=f), rec

    def playful_lines(self) -> int:
        return sum(1 for x in self.chat if x.get("kind") == "bot" and x.get("playful"))

    def _kingmade(self, c: str) -> bool:
        return any(x.get("intent") == "kingmaker" and x.get("color") == c for x in self.chat)

    def _realize(self, intent: Intent, n: int, slot: int, **meta) -> Optional[Dict[str, Any]]:
        """Realize and store one line (the first option that is valid and new this game); None if none is."""
        if self.backend is None:
            return None
        intent, bluff = self._apply_bluff(intent)
        self._stated = intent  # as said (after any bluff): an exchange answers what was said, not the truth
        sp = intent.speaker
        room = self.playful_lines() < MAX_PLAYFUL
        # VA5: an answer to an offer you typed may reuse its template with other cards ("not enough ore", later "not
        # enough brick"); a sentence already said this game is still refused
        same_tid = not (intent.type == "answer_yours" and intent.facts.get("typed"))
        accept = lambda tid, text: self.memory.ok(sp, tid if same_tid else None, text) and (room or not playful(text))
        r = self.backend.realize(intent, self.profiles[sp], (self.seed, n, self.seats[sp], slot), accept=accept,
                                 chat=self.context())
        if r is None and intent.type == "answer_yours" and intent.facts.get("reason") not in (None, "good"):
            # VA5: every line for this reason already said this game: a plain yes or no (it states no reason, so it
            # takes no step of the bluff schedule)
            yes = intent.facts.get("answer") == "yes"
            intent = replace(intent, facts={**intent.facts, "reason": "good" if yes else None})
            self._stated = intent
            r = self.backend.realize(intent, self.profiles[sp], (self.seed, n, self.seats[sp], slot), accept=accept,
                                     chat=self.context())
        if r is None:
            return None
        self.sources[r.source] = self.sources.get(r.source, 0) + 1
        meta = {"intent": intent.type, "src": r.source, **meta}
        if r.tid:
            meta["tid"] = r.tid
        if r.fallback:
            meta["fallback"] = r.fallback
        if playful(r.text):
            meta["playful"] = True
        if heated(intent):
            meta["heated"] = True  # VA4: a moment that may swear (server side, for the swearing gate)
        stated = {"odds": ODDS_CONDS, "reason": REASON_CONDS}.get(bluff["bluffable"]) if bluff is not None else None
        if bluff is not None and (stated is None or (r.tid in ENTRY_BY_TID and ENTRY_BY_TID[r.tid].cond in stated)):
            meta.update(bluff)  # it made the statement: one step of its bluff schedule
        if intent.meta and intent.meta.get("sig"):
            meta["sig"] = intent.meta["sig"]  # the speaker's own beliefs then (server side, for the truth checks)
        if intent.meta and intent.meta.get("why"):
            meta["why"] = intent.meta["why"]  # VA5: its own reasons for its answer (server side, for the truth checks)
        if intent.type == "answer_yours" and intent.facts.get("typed"):
            meta["typed"] = True  # VA5: you started it: not counted toward the soft cap
        return self._add(n, sp, "bot", r.text, **meta)

    def _responder(self, it: Intent, n: int) -> Optional[tuple]:
        """(bot, role) who may answer ``it`` at a big moment, or None."""
        trig = EXCHANGE_TRIGGERS.get(it.type)
        f = it.facts

        def bot(name):
            c = colour_of(name, it.speaker, self.listener)
            return c if c in self.bots and c != it.speaker else None
        if trig == "robbery":
            if it.type == "robber_on_me" and f.get("victim") == "me":
                return (bot(f.get("mover")), "robber") if bot(f.get("mover")) else None
            if it.type == "robber_by_me":
                return (bot(f.get("victim")), "victim") if bot(f.get("victim")) else None
            return None
        if trig == "plea":
            return (bot(f.get("mover")), "mover") if bot(f.get("mover")) else None
        if trig == "blocked":
            return (bot(f.get("blocker")), "blocker") if bot(f.get("blocker")) else None
        if trig == "trade":
            return (bot(f.get("partner")), "partner") if bot(f.get("partner")) else None
        others = [c for c in self.bots if c != it.speaker]
        if trig == "callout":
            lead = bot(f.get("leader"))
            r = voice_rng(RATE_STREAM, self.seed, n, 10)
            if lead and r.random() < 0.6:
                return lead, "leader"
            rest = [c for c in others if c != lead]
            return (rest[int(r.integers(len(rest)))], "ally") if rest else None
        if trig == "gameover":
            return others[int(voice_rng(RATE_STREAM, self.seed, n, 11).integers(len(others)))], "gg"
        return None

    def _near_win(self, c: str) -> bool:
        """``c`` sits at 8+ visible VP (VA4: then it says only must-say lines)."""
        return self._pub is not None and int(self._pub["players"][c]["victory_points"]) >= NEAR_WIN

    def _exchanges(self, said: List[tuple], n: int, game_over: bool) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if self.quiet:
            return out  # quiet mode: no bot-to-bot exchanges
        for k, (it, line) in enumerate(said):
            if self.exchanges() >= MAX_EXCHANGES:
                break
            who = self._responder(it, n)
            if who is None:
                continue
            c, role = who
            trig = EXCHANGE_TRIGGERS[it.type]
            if trig != "gameover" and (self._near_win(c) or self._near_win(it.speaker)):
                continue  # a bot at 8+ answers only at game over
            forced = game_over and trig == "gameover" and self.exchanges() == 0  # every game has an exchange
            if rate.capped(self.chat) and not forced:  # the soft cap: no more exchanges
                continue
            rng = voice_rng(RATE_STREAM, self.seed, n, 20 + k)
            if not forced and rng.random() >= min(1.0, P_EXCHANGE[trig] * self.profiles[c].chattiness):
                continue
            pub = self._pub
            ex = self.extractor.exchange(pub, c, it, role, 2)
            l2 = self._realize(ex, n, 200 + k, step=2, to_line=line["id"], role=role)
            if l2 is None:
                continue
            out.append(l2)
            if not rate.capped(self.chat) and rng.random() < P_THIRD:
                back = self.extractor.exchange(pub, it.speaker, ex, back_role(it, role), 3)
                l3 = self._realize(back, n, 300 + k, step=3, to_line=l2["id"])
                if l3 is not None:
                    out.append(l3)
        return out

    def _speak(self, cands: List[Intent], n: int, game_over: bool = False) -> List[Dict[str, Any]]:
        said = []
        cands = [i for i in cands if not (i.type == "kingmaker" and self._kingmade(i.speaker))]
        budget = rate.Budget(self.chat)
        for it in rate.plan(cands, n, self.seed, self.seats, self.profiles, self.chat, quiet=self.quiet):
            if not budget.admits(it):
                continue
            line = self._realize(it, n, budget.lines)  # the slot counts served lines only (public)
            if line:
                budget.served(it)
                said.append((self._stated, line))
        return [line for _, line in said] + self._exchanges(said, n, game_over)

    def start(self, pub: Dict[str, Any]) -> List[Dict[str, Any]]:
        """A brand-new game (version 0): greetings from at most 2 of the 3 bots (none in quiet mode)."""
        self._pub = pub
        if self.quiet:
            self.last_candidates = []
            return []
        cands = self.extractor.greetings(pub)
        self.last_candidates = cands
        rng = voice_rng(RATE_STREAM, self.seed, 0, 8)
        k = 1 + int(rng.random() < 0.5)
        pick = sorted(rng.permutation(len(cands))[:k].tolist())
        out = []
        for j in pick:
            line = self._realize(cands[j], 0, j)
            if line:
                out.append(line)
        return out

    def observe(self, n: int, pre: Dict[str, Any], post: Dict[str, Any], act: Dict[str, Any],
                events: List[Dict[str, Any]], winner: Optional[str], live: bool, sig=None, pre_sig=None, why=None
                ) -> List[Dict[str, Any]]:
        cands = self.extractor.step(pre, post, act, events, winner, sig if live else None, pre_sig if live else None,
                                    why if live else None)
        self._mark(n, act, post)
        self.devs.observe(post)
        self.events = (self.events + list(events))[-20:]
        self.last_candidates = cands
        self._pub = post
        return self._speak(cands, n, game_over=winner is not None) if live else []

    # ------------------------------------------------------------------ the human (Spec VA5b: replies that listen)
    def _mark(self, n: int, act: Dict[str, Any], pub: Optional[Dict[str, Any]] = None) -> None:
        """Public actions the replies remember: robberies (who robbed whom), city and settlement builds, dev cards; and
        every bot that robbed you in any sense a "why did u rob me" can mean (stole from you, put the robber on a tile
        with one of your buildings, played a Monopoly), so only a bot that did none of these denies it."""
        t = act.get("type")
        if act.get("actor") in self.bots and (t == "PLAY_MONOPOLY" or (t == "MOVE_ROBBER" and (
                act.get("victim") == self.listener or (pub is not None and act.get("coord") is not None and self.listener
                                                       in self.extractor.board.tile_owners(act["coord"], pub["buildings"]))))):
            self.robbed_you.add(act["actor"])
        if t == "MOVE_ROBBER" and act.get("victim"):
            self.marks.append({"n": int(n), "kind": "rob", "actor": act["actor"], "victim": act["victim"]})
        elif t in ("BUILD_CITY", "BUILD_SETTLEMENT") or str(t).startswith("PLAY_"):
            self.marks.append({"n": int(n), "kind": "act", "actor": act["actor"]})
        del self.marks[:-200]

    def _robber(self, n: int) -> Optional[str]:
        """The bot that robbed you most recently (within ``ACCUSE_WINDOW`` actions)."""
        for m in reversed(self.marks):
            if m["n"] < n - reply_plan.ACCUSE_WINDOW:
                break
            if m["kind"] == "rob" and m["victim"] == self.listener and m["actor"] in self.bots:
                return m["actor"]
        return None

    def _focus(self, n: int, text: str = "") -> Optional[str]:
        """The player "him" / "this guy" / "u" means: for a message about robbing, the bot that robbed you; else the
        bot your last message was about (if it is among the last few lines), else the bot the latest bot line is
        about (or its speaker), else the actor of a public action this recent, else the latest bot line's speaker."""
        if ROB_WORDS.search(text.lower()) and self._robber(n):
            return self._robber(n)
        for x in reversed(self.chat[-reply_plan.TALK_WINDOW:]):
            if x["kind"] == "human":
                t = [c for c in (x.get("reading") or {}).get("targets", []) if c in self.bots]
                if t:
                    return t[0]
                break
        for x in reversed(self.chat[-reply_plan.TALK_WINDOW:]):
            if x["kind"] == "bot":
                about = x.get("about") or x.get("said")
                return about if about in self.bots and about != x["color"] else x["color"]
        for m in reversed(self.marks):
            if m["n"] >= n - FOCUS_ACTIONS and m["actor"] in self.bots:
                return m["actor"]
        return next((x["color"] for x in reversed(self.chat) if x["kind"] == "bot"), None)

    def _accusers(self, n: int) -> List[str]:
        """Bots that targeted you within ``ACCUSE_WINDOW`` actions, latest first: a threat call naming you, an ally
        joining one (not a bot that answered it otherwise, like a mover saying "lol nope"), a reply arguing you are
        the threat, a robbery of you."""
        said = {x["id"]: x.get("said") for x in self.chat if x.get("bluffable") == "threat"}
        hits: List[Tuple[int, int, str]] = []
        for k, x in enumerate(self.chat):
            if x["kind"] != "bot" or x["n"] < n - reply_plan.ACCUSE_WINDOW:
                continue
            if (x.get("bluffable") == "threat" and x.get("said") == self.listener) or x.get("accused") == self.listener or (
                    _ally(x) and said.get(x.get("to_line")) == self.listener):
                hits.append((x["n"], k, x["color"]))
        for m in self.marks:
            if m["kind"] == "rob" and m["victim"] == self.listener and m["actor"] in self.bots and m["n"] >= n - reply_plan.ACCUSE_WINDOW:
                hits.append((m["n"], -1, m["actor"]))
        out: List[str] = []
        for _, _, c in sorted(hits, reverse=True):
            if c not in out:
                out.append(c)
        return out

    def _wronged(self, n: int) -> Optional[str]:
        """The bot you robbed most recently (within ``ACCUSE_WINDOW`` actions): who an apology is probably for."""
        for m in reversed(self.marks):
            if m["n"] < n - reply_plan.ACCUSE_WINDOW:
                break
            if m["kind"] == "rob" and m["actor"] == self.listener and m["victim"] in self.bots:
                return m["victim"]
        return None

    def _last_replier(self) -> Optional[str]:
        for k in range(len(self.chat) - 1, -1, -1):
            if self.chat[k]["kind"] == "human":
                nxt = self.chat[k + 1] if k + 1 < len(self.chat) else None
                return nxt["color"] if nxt and nxt["kind"] == "bot" and nxt.get("intent") == "reply" else None
        return None

    def _last_speaker(self) -> Optional[str]:
        return next((x["color"] for x in reversed(self.chat[-reply_plan.TALK_WINDOW:]) if x["kind"] == "bot"), None)

    @staticmethod
    def _top(c: str, sig) -> Optional[str]:
        """Bot ``c``'s real top threat from its own signals (None without signals)."""
        rank = list(sig(c).ranking) if sig is not None else []
        return rank[0] if rank else None

    def _claim(self, c: str, sig) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Who bot ``c`` says its top threat is: its real one (its own signals), or on its VA4 bluff schedule the next
        one in its ranking; and the statement's record. (None, None) without signals."""
        if sig is None:
            return None, None
        rank = list(sig(c).ranking)
        if not rank:
            return None, None
        truth = rank[0]
        bluff = len(rank) > 1 and self._bluff_now(c)
        said = rank[1] if bluff else truth
        return said, {"bluffable": "threat", "truth": truth, "said": said, "bluff": bluff}

    def _reader(self, deadline: float):
        r = self.replier
        if r is None or not getattr(r, "message_json", None) or deadline - time.monotonic() < MIN_MODEL_S:
            return None
        return lambda text: r.message_json(text, deadline=deadline)

    def human(self, n: int, text: str, pub: Dict[str, Any], reply: bool = True, sig=None) -> List[Dict[str, Any]]:
        """Store your line and answer it (Spec VA5b): read what it means (act, target, addressee), plan who answers
        (1-2 bots: the target pushes back and another says whether it's in, the bots that went after you answer a
        defence, an addressed bot first) and what each says (its stance from its own signals, ``sig``: colour -> its
        Signals; true public facts), then phrase each line with a template, rephrased by the local model when it
        is ready and keeps the plan. Your claims about yourself are stored (VA6). ``reply`` False (VA5: a typed
        offer): no reply; the bots answer the offer once you send it. VA5d: everything that reads the message sees
        ``chat_text.fold(text)`` (look-alike letters as the letters they show); the chat stores ``text``."""
        t0 = time.monotonic()
        self._pub = pub
        k = sum(1 for x in self.chat if x["kind"] == "human")
        if not reply:
            self.last_candidates = []
            return [self._add(n, self.listener, "human", text)]
        shown, text = text, chat_text.fold(text)
        free = getattr(self.replier, "mode", None) == "free"
        deadline = t0 + (self.replier.budget_s if free else REPLY_BUDGET_S)
        bots = [c.lower() for c in self.bots]
        focus = self._focus(n, text)
        rd = understand.read(text, bots, focus.lower() if focus else None, llm=self._reader(deadline))
        targets = reply_plan.resolve(rd, self.listener, self.bots, pub)
        meta: Dict[str, Any] = {"reading": {"act": rd["act"], "targets": targets, "addressee": (rd["addressee"] or "").upper()
                                            or None, "src": rd["src"]}}
        if rd.get("claim"):
            me = reply_plan.public_facts(pub, self.listener)
            meta["claim"] = {"kind": rd["claim"], "turn": int(pub.get("turn", 0)), "vp": me["vp"], "cards": me["cards"],
                             "leader": reply_plan.leader(pub, self.listener)}
        out = [self._add(n, self.listener, "human", shown, **meta)]
        hid = out[0]["id"]
        qk = understand.question_kind(text) if rd["act"] == "question" else ""
        if qk == "cards" and DEV_WORDS.search(text.lower()):
            qk = "dev_cards"  # "how many dev cards": the public dev-card count, not the resource cards
        rng = voice_rng(REPLY_STREAM, self.seed, n, k)
        steps = reply_plan.responders(rd, qk, self.listener, self.bots, targets, self._accusers(n), self._last_replier(),
                                      self._last_speaker(), self._wronged(n), rng)
        if steps and steps[0].wish:  # a defence nobody provoked: the first bot (public order) whose own top threat is you
            pick = next((st for st in steps if self._top(st.bot, sig) == self.listener), steps[0])
            steps = [reply_plan.Step(pick.bot, "defend", about=self.listener)]
        self.last_candidates = []
        said: List[Dict[str, Any]] = []
        for slot, st in enumerate(steps[:2]):
            line = self._say(st, text, qk, n, k, slot, sig, hid, deadline)
            if line:
                said.append(line)
        if (len(said) == 2 and steps[0].role == "pushback" and said[0]["color"] == steps[0].bot
                and said[1].get("stance") == "in" and rng.random() < reply_plan.P_BACK):  # a quick back-and-forth
            line = self._say(reply_plan.Step(steps[0].bot, "back", about=steps[0].about), text, qk, n, k, 2, sig, hid,
                             deadline)
            if line:
                said.append(line)
        self.last_reply_s = time.monotonic() - t0
        return out + said

    def _plan_facts(self, st: "reply_plan.Step", c: str, said: Optional[str], cond: Optional[str], qk: str
                    ) -> Dict[str, Any]:
        """What the line may cite, from the public state only, named from ``c``'s side."""
        pub, L = self._pub, self.listener
        nm = lambda col: name_for(col, c, L) if col else None
        P = lambda col: reply_plan.public_facts(pub, col)
        about = st.about
        f: Dict[str, Any] = {"subject": "me", "plan": st.role, "stance": cond, "target": nm(about), "threat": nm(said),
                             "you_vp": P(L).get("vp"), "you_cards": P(L).get("cards"), "my_vp": P(c).get("vp"),
                             "my_cards": P(c).get("cards"), "target_vp": P(about).get("vp"),
                             "target_cards": P(about).get("cards"), "threat_vp": P(said).get("vp"),
                             "my_devs": P(c).get("devs"), "target_devs": P(about).get("devs")}
        f["title"] = P(reply_plan.named(cond, st.role, about, said, L)).get("title")
        if st.role == "title":
            flag, f["title"] = (("has_road", reply_plan.LR) if qk == "longest_road" else ("has_army", reply_plan.LA))
            f["holder"] = nm(next((x for x in pub["seat_order"] if pub["players"][x][flag]), None))
        if st.role == "count":
            f["count_of"] = {"cards": "cards", "dev_cards": "devs"}.get(qk, "vp")
            if f["count_of"] == "devs":
                f["dev"] = P(about or c).get("devs")  # the dev-card count it cites (the validator's dev fact)
            f["target"] = nm(about or c)
        if st.role == "turn":
            f["current"] = nm(pub.get("current_player"))
        return f

    def _say(self, st: "reply_plan.Step", text: str, qk: str, n: int, k: int, slot: int, sig, hid: int,
             deadline: float) -> Optional[Dict[str, Any]]:
        """One planned reply line by ``st.bot``: its stance, the template line, the model's rephrasing if it keeps the
        plan and arrives in time."""
        c = st.bot
        if self.backend is None or c not in self.bots:
            return None
        role = st.role
        said, rec = (self._claim(c, sig) if role in reply_plan.STATING or role in ("why", "advice", "comeback")
                     else (None, None))
        cond = reply_plan.stance(role, said, st.about, self.listener, c, st.accuser)
        if role == "why" and ROB_WORDS.search(text.lower()) and c not in self.robbed_you:
            cond, said, rec = "why_not_me", None, None  # it never robbed you this game in any sense: it says so (public)
        if role in reply_plan.STATING and cond is None:
            role = "other"  # no signals (tests): a plain reply
        f = self._plan_facts(reply_plan.Step(c, role, st.about, accuser=st.accuser), c, said, cond, qk)
        f["nobody_accused"] = not self._accusers(n)  # "nobody said u were" only when that is true
        intent = self.extractor.reply(self._pub, c, text, facts=f)
        self.last_candidates.append(intent)
        prof = self.profiles[c]
        seed_ints = (self.seed, n, self.seats[c], 600 + 10 * k + slot)
        # a reply may reuse its template with other players or numbers (as VA5's typed answers do); a sentence already
        # said this game is still refused
        r = self.backend.realize(intent, prof, seed_ints, accept=lambda tid, t: self.memory.ok(c, None, t),
                                 chat=self.context())
        if r is None:
            return None
        line_text, src = r.text, r.source
        about = reply_plan.named(cond, role, st.about, said, self.listener)
        free = getattr(self.replier, "mode", None) == "free"
        if free and deadline - time.monotonic() >= MIN_MODEL_S:  # the model writes the reply; the template is the backup
            recent = [x["text"] for x in self.chat if x["kind"] == "bot"][-ECHO_LINES:]
            # a colour the model may name: one the planned line or your message names (it can't pick a new target)
            allowed = set(reply_plan_colours(r.text)) | set(reply_plan_colours(text))
            m = self.replier(intent, prof, self.events, self.context(), seed=line_seed(seed_ints), deadline=deadline,
                             note=r.text if cond else None,
                             accept=lambda tid, t: self.memory.ok(c, None, t) and not echoes(t, recent)
                             and not names_self(t, c) and set(reply_plan_colours(t)) <= allowed)
            if m is not None:
                line_text, src = m.text, m.source
        rp = None if free else getattr(self.replier, "rephrase", None)
        if rp is not None and deadline - time.monotonic() >= MIN_MODEL_S and role not in ("small", "other"):
            recent = [x["text"] for x in self.chat if x["kind"] == "bot"][-ECHO_LINES:]
            m = rp(intent, prof, r.text, text, deadline=deadline, seed=line_seed(seed_ints),
                   accept=lambda tid, t: self.memory.ok(c, None, t) and not echoes(t, recent) and not names_self(t, c))
            if m is not None:
                line_text, src = m.text, m.source
        self.sources[src] = self.sources.get(src, 0) + 1
        meta: Dict[str, Any] = {"intent": "reply", "src": src, "plan": role, "to_human": hid}
        if r.tid:
            meta["tid"] = r.tid
        if cond:
            meta["stance"] = cond
        if about:
            meta["about"] = about
        if cond in ARGUES_YOU:
            meta["accused"] = self.listener
        if rec is not None and reply_plan.states(cond):
            meta.update(rec)  # it named its threat: one step of its VA4 bluff schedule
        return self._add(n, c, "bot", line_text, **meta)

    def nudge(self, n: int, level: int, turn: int, pub: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """An idle nudge at ``level`` (1, then 2 from a different bot), at most ``MAX_NUDGES`` per turn; the saved
        chat is the only record, so the limits hold across restarts. None when not allowed."""
        self._pub = pub
        this_turn = [x for x in self.chat if x.get("intent") == "idle_nudge" and x.get("turn") == turn]
        if level != len(this_turn) + 1 or len(this_turn) >= MAX_NUDGES:
            return None
        bots = [c for c in self.bots if c not in {x["color"] for x in this_turn}]
        bots = [c for c in bots if not self._near_win(c)] or bots  # VA4: a bot at 8+ nudges only if no other can
        sp = bots[int(voice_rng(NUDGE_STREAM, self.seed, turn, level).integers(len(bots)))]
        intent = self.extractor.nudge(pub, sp, level)
        self.last_candidates = [intent]
        return self._realize(intent, n, 500 + level, turn=int(turn), level=int(level))
