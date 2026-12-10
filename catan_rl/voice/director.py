"""Per-game voice state (Spec VA0): profiles, intent extraction, talk rate and the stored chat.

The session calls ``observe`` after EVERY applied action (``live=False`` while replaying a saved game,
so trackers are rebuilt but no line is generated), ``start`` once for a new game, and ``human`` for
chat messages. Lines are persisted in ``chat`` and never regenerated on resume. Chat lines are
``{id, n, color, kind: bot|human, text}``; ``n`` is the game version (action count) when said.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from catan_rl.voice import rate
from catan_rl.voice.intents import Intent, IntentExtractor
from catan_rl.voice.profile import REPLY_STREAM, VoiceProfile, sample_profile, voice_rng
from catan_rl.voice.shared import StaticBoard

CHAT_KEEP = 1000  # stored lines per game (the payload shows the last 60)
SLOT_TRIES, SLOT_STRIDE = 3, 100_000  # re-draw slots for a duplicate line (reply slots are 1 + message index)


class VoiceDirector:
    def __init__(self, seed: int, order: List[str], listener: str, board: StaticBoard, backend,
                 profiles: Optional[Dict[str, Dict[str, Any]]] = None, chat: Optional[List[Dict[str, Any]]] = None):
        self.seed, self.order, self.listener, self.backend = int(seed), list(order), listener, backend
        self.seats = {c: i for i, c in enumerate(self.order)}
        self.bots = [c for c in self.order if c != listener]
        self.profiles: Dict[str, VoiceProfile] = (
            {c: VoiceProfile.from_dict(profiles[c]) for c in self.bots} if profiles
            else {c: sample_profile(self.seed, self.seats[c]) for c in self.bots})
        self.chat: List[Dict[str, Any]] = list(chat or [])
        self._next_id = max((int(x["id"]) for x in self.chat), default=0) + 1
        self.extractor = IntentExtractor(self.order, listener, board)
        self.last_candidates: List[Intent] = []
        self.sources: Dict[str, int] = {}

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        return {"profiles": {c: p.to_dict() for c, p in self.profiles.items()}, "chat": self.chat}

    def voices(self) -> Dict[str, Dict[str, Any]]:
        return {c: self.profiles[c].summary() for c in self.bots}

    def recent(self, k: int = 60) -> List[Dict[str, Any]]:
        return [{key: x[key] for key in ("id", "n", "color", "kind", "text")} for x in self.chat[-k:]]

    # ------------------------------------------------------------------ lines
    def _add(self, n: int, color: str, kind: str, text: str, **meta) -> Dict[str, Any]:
        line = {"id": self._next_id, "n": int(n), "color": color, "kind": kind, "text": text, **meta}
        self._next_id += 1
        self.chat.append(line)
        del self.chat[:-CHAT_KEEP]
        return line

    def _realize(self, intent: Intent, n: int, slot: int, avoid=()) -> Optional[Dict[str, Any]]:
        """Realize and store one line; re-draws (next slots) if it repeats a line said at this action."""
        if self.backend is None:
            return None
        for k in range(SLOT_TRIES):
            r = self.backend.realize(intent, self.profiles[intent.speaker],
                                     (self.seed, n, self.seats[intent.speaker], slot + k * SLOT_STRIDE))
            if r is None:
                return None
            if r.text not in avoid:
                break
        self.sources[r.source] = self.sources.get(r.source, 0) + 1
        meta = {"intent": intent.type, "src": r.source}
        if r.fallback:
            meta["fallback"] = r.fallback
        return self._add(n, intent.speaker, "bot", r.text, **meta)

    def _speak(self, cands: List[Intent], n: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for it in rate.select(cands, n, self.seed, self.seats, self.profiles, self.chat):
            line = self._realize(it, n, 0, avoid={x["text"] for x in out})
            if line:
                out.append(line)
        return out

    def start(self, pub: Dict[str, Any]) -> List[Dict[str, Any]]:
        """A brand-new game (version 0): greetings."""
        cands = self.extractor.greetings(pub)
        self.last_candidates = cands
        return self._speak(cands, 0)

    def observe(self, n: int, pre: Dict[str, Any], post: Dict[str, Any], act: Dict[str, Any],
                events: List[Dict[str, Any]], winner: Optional[str], live: bool) -> List[Dict[str, Any]]:
        cands = self.extractor.step(pre, post, act, events, winner)
        self.last_candidates = cands
        return self._speak(cands, n) if live else []

    def human(self, n: int, text: str, pub: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Store the human's line and add at most one bot reply."""
        k = sum(1 for x in self.chat if x["kind"] == "human")
        out = [self._add(n, self.listener, "human", text)]
        low = f" {text.lower()} "
        named = [c for c in self.bots if f" {c.lower()}" in low.replace(",", " ").replace("?", " ").replace("!", " ")]
        if named:
            speaker = named[0]
        else:
            speaker = self.bots[int(voice_rng(REPLY_STREAM, self.seed, n, k).integers(len(self.bots)))]
        intent = self.extractor.reply(pub, speaker, text)
        self.last_candidates = [intent]
        line = self._realize(intent, n, 1 + k)
        if line:
            out.append(line)
        return out
