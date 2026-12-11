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
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Set

from catan_rl.voice import rate
from catan_rl.voice.backends import line_seed
from catan_rl.voice.intents import EXCHANGE_TRIGGERS, Intent, IntentExtractor, colour_of
from catan_rl.voice.profile import (NUDGE_STREAM, RATE_STREAM, REPLY_STREAM, VoiceProfile, game_profiles,
                                    voice_rng)
from catan_rl.voice.shared import StaticBoard
from catan_rl.voice.template_pools import MARKER_WORDS

CHAT_KEEP = 1000  # stored lines per game (the payload shows the last 60)
CONTEXT = 6  # bot lines a backend sees (the VA3 student; templates ignore them)
MAX_EXCHANGES = 6
P_EXCHANGE = {"robbery": 0.2, "plea": 0.15, "callout": 0.4, "blocked": 0.45, "trade": 0.3, "gameover": 0.5}
P_THIRD = 0.3
MAX_NUDGES = 2  # per turn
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
                 replier: Optional[Callable[..., Optional[Any]]] = None):
        self.seed, self.order, self.listener, self.backend = int(seed), list(order), listener, backend
        self.seats = {c: i for i, c in enumerate(self.order)}
        self.bots = [c for c in self.order if c != listener]
        if profiles:
            self.profiles: Dict[str, VoiceProfile] = {c: VoiceProfile.from_dict(profiles[c]) for c in self.bots}
        else:
            drawn = game_profiles(self.seed, [self.seats[c] for c in self.bots])
            self.profiles = {c: drawn[self.seats[c]] for c in self.bots}
        self.chat: List[Dict[str, Any]] = list(chat or [])
        self._next_id = max((int(x["id"]) for x in self.chat), default=0) + 1
        self.memory = Memory(self.chat)
        self.extractor = IntentExtractor(self.order, listener, board)
        self.replier = replier
        self._pub: Optional[Dict[str, Any]] = None
        self.last_candidates: List[Intent] = []
        self.sources: Dict[str, int] = {}

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        return {"profiles": {c: p.to_dict() for c, p in self.profiles.items()}, "chat": self.chat}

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
        del self.chat[:-CHAT_KEEP]
        if kind == "bot":
            self.memory.add(color, meta.get("tid"), text)
        return line

    def _realize(self, intent: Intent, n: int, slot: int, **meta) -> Optional[Dict[str, Any]]:
        """Realize and store one line (the first option that is valid and new this game); None if none is."""
        if self.backend is None:
            return None
        sp = intent.speaker
        r = self.backend.realize(intent, self.profiles[sp], (self.seed, n, self.seats[sp], slot),
                                 accept=lambda tid, text: self.memory.ok(sp, tid, text), chat=self.context())
        if r is None:
            return None
        self.sources[r.source] = self.sources.get(r.source, 0) + 1
        meta = {"intent": intent.type, "src": r.source, **meta}
        if r.tid:
            meta["tid"] = r.tid
        if r.fallback:
            meta["fallback"] = r.fallback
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

    def _exchanges(self, said: List[tuple], n: int, game_over: bool) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for k, (it, line) in enumerate(said):
            if self.exchanges() >= MAX_EXCHANGES:
                break
            who = self._responder(it, n)
            if who is None:
                continue
            c, role = who
            trig = EXCHANGE_TRIGGERS[it.type]
            forced = game_over and trig == "gameover" and self.exchanges() == 0  # every game has an exchange
            if rate.capped(self.chat) and not forced:  # the soft cap: no more exchanges
                continue
            rng = voice_rng(RATE_STREAM, self.seed, n, 20 + k)
            if not forced and rng.random() >= min(1.0, P_EXCHANGE[trig] * self.profiles[c].chattiness):
                continue
            pub = self._pub
            ex = self.extractor.exchange(pub, c, it, role, 2)
            l2 = self._realize(ex, n, 200 + k, step=2, to_line=line["id"])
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
        for k, it in enumerate(rate.select(cands, n, self.seed, self.seats, self.profiles, self.chat)):
            line = self._realize(it, n, k)
            if line:
                said.append((it, line))
        return [line for _, line in said] + self._exchanges(said, n, game_over)

    def start(self, pub: Dict[str, Any]) -> List[Dict[str, Any]]:
        """A brand-new game (version 0): greetings from at most 2 of the 3 bots."""
        self._pub = pub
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
                events: List[Dict[str, Any]], winner: Optional[str], live: bool) -> List[Dict[str, Any]]:
        cands = self.extractor.step(pre, post, act, events, winner)
        self.last_candidates = cands
        self._pub = post
        return self._speak(cands, n, game_over=winner is not None) if live else []

    # ------------------------------------------------------------------ the human
    def human(self, n: int, text: str, pub: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Store the human's line and add at most one bot reply (the local reply model when it is ready,
        otherwise a template)."""
        self._pub = pub
        k = sum(1 for x in self.chat if x["kind"] == "human")
        out = [self._add(n, self.listener, "human", text)]
        named = [c for c in self.bots if re.search(rf"\b{c.lower()}\b", text.lower())]
        if named:
            speaker = named[0]
        else:
            speaker = self.bots[int(voice_rng(REPLY_STREAM, self.seed, n, k).integers(len(self.bots)))]
        intent = self.extractor.reply(pub, speaker, text)
        self.last_candidates = [intent]
        line = None
        if self.replier is not None:
            line = self._model_reply(intent, n)
        if line is None:
            line = self._realize(intent, n, 1 + k)
        if line:
            out.append(line)
        return out

    def _model_reply(self, intent: Intent, n: int) -> Optional[Dict[str, Any]]:
        sp = intent.speaker
        k = sum(1 for x in self.chat if x["kind"] == "human")
        recent = [x["text"] for x in self.chat if x["kind"] == "bot"][-ECHO_LINES:]
        r = self.replier(intent, self.profiles[sp], self.extractor.recent, self.chat[-7:-1],
                         accept=lambda tid, text: (self.memory.ok(sp, None, text) and not echoes(text, recent)
                                                   and not names_self(text, sp)),
                         seed=line_seed((self.seed, n, self.seats[sp], 1 + k)))
        if r is None:
            return None
        self.sources[r.source] = self.sources.get(r.source, 0) + 1
        meta = {"intent": "reply", "src": r.source}
        if r.fallback:
            meta["fallback"] = r.fallback
        return self._add(n, sp, "bot", r.text, **meta)

    def nudge(self, n: int, level: int, turn: int, pub: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """An idle nudge at ``level`` (1, then 2 from a different bot), at most ``MAX_NUDGES`` per turn; the saved
        chat is the only record, so the limits hold across restarts. None when not allowed."""
        self._pub = pub
        this_turn = [x for x in self.chat if x.get("intent") == "idle_nudge" and x.get("turn") == turn]
        if level != len(this_turn) + 1 or len(this_turn) >= MAX_NUDGES:
            return None
        bots = [c for c in self.bots if c not in {x["color"] for x in this_turn}]
        sp = bots[int(voice_rng(NUDGE_STREAM, self.seed, turn, level).integers(len(bots)))]
        intent = self.extractor.nudge(pub, sp, level)
        self.last_candidates = [intent]
        return self._realize(intent, n, 500 + level, turn=int(turn), level=int(level))
