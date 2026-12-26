"""Table talk and typed-reply lines from the fine-tuned chat model, with code in charge of every fact.

The prompts here are the ones the model was trained on (scripts/chat_data builds its data from these functions), so live
play and training cannot drift apart. The model only *writes the line*: the focus note (what happened, who leads, what the
decision is) is computed by code and put into the reply as a prefix the model continues from, and every line is checked
(``chat_filter.check`` plus a yes/no check against the decision) before it is spoken. Anything that fails returns None and
the caller serves a template line.

A ``writer`` is any callable ``writer(prompt, prefix, max_new=..., greedy=...) -> str`` returning the text that follows
``prefix`` (tests pass a stub; ``mlx_writer`` is the real one, loaded in a background thread by the web server).
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from catan_rl.voice import chat_filter, notebook, notice
from catan_rl.voice import reading as R
from catan_rl.voice.fill import values

MOVES_KEPT = 8
INSTRUCTION = "Write one short line of Catan table talk for this player. Start with a focus note, then the line."
FOCUS_KIND = {"hidden_points": "hidden_points", "leader_close": "near_win", "robber_on_me": "robber_on",
              "last_robber": "robber_on", "cut_road": "longest_road", "army_race": "army_race"}
DECISION_TEXT = {
    ("accept", "promise"): "I trust them, so yes", ("decline", "distrust"): "they robbed me since I last trusted them, so no",
    ("accept", "behind"): "they really are behind, so yes", ("decline", "lie_behind"): "they lead, so their claim is false: no",
    ("accept", "broke"): "they really hold few cards, so yes", ("decline", "lie_broke"): "they hold plenty of cards: no",
    ("accept", "plea"): "they are not a threat, so yes", ("decline", "weak"): "not convinced: no",
    ("accept", "offer"): "the offer is good for me now: yes", ("decline", "offer"): "the offer is still not good for me: no",
    ("decline", "dropped"): "they dropped it: fine", ("accept", "deal"): "deal",
    ("accept", "target"): "that player is a threat: I agree", ("decline", "target"): "that player is not the problem: I disagree",
    ("none", "leader"): "they lead", ("none", "other"): "they do not lead", ("none", "bot_ahead"): "nothing changes",
}


# ---------------------------------------------------------------------------------------------------- the situation
def move_text(act: Dict[str, Any], board) -> str:
    """A public action as a short plain line (colours in lower case)."""
    who, t = act["actor"].lower(), act["type"]
    if t == "ROLL":
        return f"{who} rolled a {sum(act['dice'])}"
    if t == "BUILD_SETTLEMENT":
        return f"{who} built a settlement"
    if t == "BUILD_CITY":
        return f"{who} built a city"
    if t == "BUILD_ROAD":
        return f"{who} built a road"
    if t == "MOVE_ROBBER":
        tile = board.tiles.get(tuple(act["coord"])) if act.get("coord") is not None else None
        spot = f" onto the {tile['number']} ({tile['resource']})" if tile and tile["number"] else ""
        rob = f" and robbed {act['victim'].lower()}" if act.get("victim") else ""
        return f"{who} moved the robber{spot}{rob}"
    if t == "BUY_DEVELOPMENT_CARD":
        return f"{who} bought a dev card"
    if t.startswith("PLAY_"):
        return f"{who} played {t[5:].lower().replace('_', ' ')}"
    if t == "MARITIME_TRADE":
        return f"{who} traded {act['n']} {act['give']} to the bank for {act['get']}"
    if t == "DISCARD_RESOURCE":
        return f"{who} discarded"
    if t == "OFFER_TRADE":
        return f"{who} offered a trade"
    return f"{who} {t.lower().replace('_', ' ')}"


def eligible(rec: Dict[str, Any]) -> List[str]:
    """Which seed situations (data/chat_seeds/seeds.jsonl) apply, from public facts only."""
    me, vps, facts = rec["speaker"], rec["vps"], rec["facts"]
    if rec.get("winner"):  # the game is over: only the end-of-game situations apply
        return ["won"] if rec["winner"] == me else ["lost", "other_won"]
    others = {c: v for c, v in vps.items() if c != me}
    out = []
    kinds = lambda k: [f for f in facts if f["kind"] == k and f["who"] != me]
    if kinds("hidden_points"):
        out.append("hidden_points")
    if kinds("near_win"):
        out.append("leader_close")
    if vps[me] > max(others.values()):
        out.append("i_lead")
        if any(7 <= v <= 8 for v in others.values()):
            out.append("deflect_when_ahead")
    human = rec.get("human")
    if vps[me] < min(others.values()) and rec["cards"][me] <= 3:
        if any(f["kind"] == "robber_on" and me in f["data"]["owners"] for f in facts):
            out.append("last_robber")
        elif human and human != me and vps[human] < max(vps.values()):  # the human is not leading
            out.append("last_fair_trade")
    if rec["moves"] and rec["moves"][-1].endswith("rolled a 7") and rec["cards"][me] > 7:
        out.append("discard")
    if rec["moves"] and rec["moves"][-1].startswith(f"{me.lower()} moved the robber") and " and robbed " in rec["moves"][-1]:
        out.append("robbed_with_reason")
    for f in kinds("longest_road"):  # cutting only makes sense when whoever takes the title next could not pass the holder
        rest = [v for c, v in vps.items() if c != f["who"]]
        if vps[f["who"]] > min(vps.values()) and vps[f["who"]] >= max(rest) + 4:
            out.append("cut_road")
    for f in kinds("army_race"):  # someone with dev cards (not the player racing) could still stop it
        if any(n >= 1 for c, n in rec["devs"].items() if c != f["who"]):
            out.append("army_race")
    return out


def records(s, moves: Sequence[str], game: int = 0, step: int = 0, winner: str = "") -> List[Dict[str, Any]]:
    """One situation record per bot, from a ``GameSession`` ``s`` and the plain-text move list so far."""
    d, pub = s.voice, s._vpub
    board = d.extractor.board
    vps = {c: int(p["victory_points"]) for c, p in pub["players"].items()}
    cards = {c: int(p["num_resources"]) for c, p in pub["players"].items()}
    facts = notice.notable(pub, board, d.devs)
    out = []
    for bot in d.bots:
        mem = notebook.notebook(d.marks, d.chat, d.listener, bot, s.version)
        rec = {"game": game, "step": step, "turn": int(pub["turn"]), "speaker": bot, "vps": vps, "cards": cards,
               "board": notice.board_text(pub, board), "facts": facts[:8],
               "table_talk": notice.table_talk(pub, board, bot, history=d.devs), "memory": mem,
               "moves": list(moves)[-MOVES_KEPT:], "human": s.human, "winner": winner,
               "devs": {c: int(p["num_dev_cards"]) for c, p in pub["players"].items()}}
        rec["eligible"] = eligible(rec)
        out.append(rec)
    return out


# ---------------------------------------------------------------------------------------------------- prompts
def prompt(rec: Dict[str, Any], sid: str = "") -> str:
    """The table-talk prompt: board, last moves, notable facts, the bot's own view, memory."""
    facts = "\n".join("- " + f["text"] for f in rec["facts"][:5]) or "- (nothing special)"
    talk = "\n".join("- " + t["text"] for t in rec["table_talk"]) or "- (nothing)"
    mem = notebook.render(rec["memory"]) or "(nothing yet)"
    return (f"{INSTRUCTION}\nYou are {rec['speaker'].lower()}.\nBoard:\n{rec['board']}\n"
            "What just happened:\n" + "\n".join("- " + m for m in rec["moves"]) +
            f"\nNotable:\n{facts}\nYour own view:\n{talk}\nMemory:\n{mem}" + extra(rec, sid))


def extra(rec: Dict[str, Any], sid: str) -> str:
    """What the prompt must say so that the focus note and the line can be read from it (the model cannot guess it)."""
    out = ""
    if rec.get("winner"):
        out += f"\nGame over: {rec['winner'].lower()} won."
    if sid == "robbed_with_reason":
        out += f"\nSay you needed the {values('robbed_with_reason', rec).get('res', 'wood')}."
    return out


def focus(sid: str, rec: Dict[str, Any]) -> str:
    """The focus note for a situation: plain public facts, computed here and never written by the model."""
    want = FOCUS_KIND.get(sid)
    for f in rec["facts"]:
        if f["kind"] == want and f["who"] != rec["speaker"]:
            return f["text"]
    me = rec["speaker"]
    if sid in ("won", "lost", "other_won"):
        return f"{rec['winner'].lower()} won the game"
    if sid == "robbed_with_reason":
        return rec["moves"][-1]
    if sid == "i_lead":
        return f"{me.lower()} leads on {rec['vps'][me]}"
    if sid == "discard":
        return f"a 7 was rolled and {me.lower()} holds {rec['cards'][me]} cards"
    if sid == "deflect_when_ahead":
        return f"{me.lower()} leads on {rec['vps'][me]}, others are close"
    return rec["facts"][0]["text"] if rec["facts"] else "nothing special"


def points(rec: Dict[str, Any]) -> str:
    return ", ".join(f"{c.lower()} {v}" for c, v in rec["vps"].items())


def head(rec: Dict[str, Any], bot: str, human: str, said: Optional[str], typed: str, task: str) -> str:
    out = ("Read what the other player just typed and write its meaning as JSON.\n" if task == "read" else
           "Write one short line of Catan table talk answering the other player. Start with a focus note, then the line.\n")
    out += (f"You are {bot.lower()}. The other player is {human.lower()}.\nPoints: {points(rec)}. "
            f"{human.lower()} holds {rec['cards'][human]} cards.\n")
    out += (f'You just said: "{said}"\n' if said else "You have not said anything to them yet.\n")
    return out + f'They typed: "{typed}"'


def dumps(r: Dict[str, Any]) -> str:
    return json.dumps(r, sort_keys=True, separators=(",", ":"))


def read_prompt(rec, bot, human, said, typed) -> str:
    return head(rec, bot, human, said, typed, "read")


def reply_prompt(rec, bot, human, said, typed, reading: Dict[str, Any], dec: str, why: str) -> str:
    return (head(rec, bot, human, said, typed, "reply") + f"\nMeaning (checked by code): {dumps(reading)}"
            f"\nDecision (set by code): {dec}" + (f", {why}" if dec != "none" else ""))


def reply_focus(reading: Dict[str, Any], dec: str, why: str) -> str:
    return R.meaning(reading) + "; " + DECISION_TEXT.get((dec, why), "no decision needed")


# ---------------------------------------------------------------------------------------------------- checks
YES = re.compile(r"\b(deal|ok done|alright|ok fair|fair enough|sure|yes|yeah|fine|take it|you got it|u got it)\b")
NO = re.compile(r"\b(no|nope|nah|pass|not convinced|no shot|not enough|not falling|not worth)\b")


def decision_ok(line: str, dec: str, why: str = "") -> bool:
    """The spoken line may not say the opposite of the code's decision (a dropped deal is a polite "no deal": exempt)."""
    low = line.lower()
    if dec == "accept":
        return not NO.search(low)
    if dec == "decline" and why != "dropped":
        return not YES.search(low)
    return True


def _first_line(text: str) -> str:
    t = (text or "").strip()
    t = t.split("\n")[0].strip()
    return re.sub(r"^say:\s*", "", t).strip()


Writer = Callable[..., str]

# Wordings the model still misreads as insults (validation run 2026-12-26); fixed here until it is retrained with more of them.
FIXES = ((re.compile(r"^\W*(wtf |why |bro |omg )*why (me|always me)\b|\bwhy (are|r) (you|u) (robbing|blocking|targeting|hitting) me\b"),
          {"act": "accuse", "about": "robbed_me"}),
         (re.compile(r"\b(you|u) (dont|do not|dont even|really dont) need (that|it|this)\b"), {"act": "accuse", "about": "lying"}))


class Talker:
    """The model's three jobs, each guarded: write a table-talk line, read what the human typed, write the answer."""

    def __init__(self, writer: Writer):
        self.writer = writer

    def table_line(self, rec: Dict[str, Any], sid: str, seen: Sequence[str] = ()) -> Optional[str]:
        """A table-talk line for situation ``sid`` (one of ``rec['eligible']``), or None when the model's line fails a check."""
        if sid not in rec.get("eligible", ()):
            return None
        pre = f"focus: {focus(sid, rec)}\nsay:"
        try:
            raw = self.writer(prompt(rec, sid), pre, max_new=48, greedy=False)
        except Exception:  # noqa: BLE001 - no model output means a template line
            return None
        line = _first_line(raw)
        if chat_filter.check(line, rec, seen):
            return None
        return line

    def read(self, rec: Dict[str, Any], bot: str, human: str, said: Optional[str], typed: str) -> Dict[str, Any]:
        """The reading of what the human typed; anything malformed is ``other`` (the bot then makes small talk)."""
        try:
            raw = self.writer(read_prompt(rec, bot, human, said, typed), "", max_new=64, greedy=True)
            r = json.loads(raw.strip().split("\n")[0])
        except Exception:  # noqa: BLE001
            return {"act": "other"}
        if not R.valid(r):
            return {"act": "other"}
        if r["act"] in ("insult", "other"):
            low = re.sub(r"[']", "", typed.lower())
            for pat, fixed in FIXES:
                if pat.search(low):
                    return dict(fixed)
        return r

    def reply(self, rec: Dict[str, Any], bot: str, human: str, said: Optional[str], typed: str,
              reading: Dict[str, Any], dec: str, why: str, seen: Sequence[str] = ()) -> Optional[str]:
        """The bot's line for a typed message. ``dec``/``why`` come from ``reading.decide``; the line may not contradict them."""
        pre = f"focus: {reply_focus(reading, dec, why)}\nsay:"
        try:
            raw = self.writer(reply_prompt(rec, bot, human, said, typed, reading, dec, why), pre, max_new=48, greedy=False)
        except Exception:  # noqa: BLE001
            return None
        line = _first_line(raw)
        if chat_filter.check(line, rec, seen) or not decision_ok(line, dec, why):
            return None
        return line


# ---------------------------------------------------------------------------------------------------- the real writer
def mlx_writer(model_name: str, adapter_dir: str) -> Writer:
    """A writer on MLX (the Mac's GPU) with the converted LoRA adapter (scripts/convert_adapter_mlx.py). Loading is
    heavy: call it from a background thread, never from a test."""
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(model_name, adapter_path=adapter_dir)

    def write(prompt_text: str, prefix: str, *, max_new: int = 48, greedy: bool = False) -> str:
        chat = tok.apply_chat_template([{"role": "user", "content": prompt_text}], add_generation_prompt=True, tokenize=False)
        sampler = make_sampler(0.0 if greedy else 0.7, top_p=1.0 if greedy else 0.9)
        out = generate(model, tok, prompt=chat + prefix, max_tokens=max_new, sampler=sampler)
        return out.split("<|im_end|>")[0]
    return write


# ---------------------------------------------------------------------------------------------------- the live talker
import logging  # noqa: E402
import os  # noqa: E402
import threading  # noqa: E402

log = logging.getLogger(__name__)
DEFAULT_BASE = "mlx-community/Qwen2.5-1.5B-Instruct-bf16"  # the adapter was trained on Qwen/Qwen2.5-1.5B-Instruct
GEN_WAIT_S = 3.0  # a reply that has to wait longer than this for the model is served by the template path instead


class LiveTalker(Talker):
    """A ``Talker`` on the real model, loaded in a background thread (``ready`` is set when it can answer)."""

    def __init__(self, base: str, adapter: str):
        super().__init__(self._write)
        self.base, self.adapter = base, adapter
        self.ready = threading.Event()
        self.error: Optional[str] = None
        self.lock = threading.Lock()  # one generation at a time
        self._real: Optional[Writer] = None

    def start(self) -> "LiveTalker":
        threading.Thread(target=self._load, name="table-talker", daemon=True).start()
        return self

    def _load(self) -> None:
        try:
            self._real = mlx_writer(self.base, self.adapter)
            self._real("Say hi.", "focus: warm-up\nsay:", max_new=4, greedy=True)
            self.ready.set()
            log.warning("table talker ready (%s + %s)", self.base, self.adapter)
        except Exception as e:  # noqa: BLE001 - no model means template lines, never a broken game
            self.error = f"{type(e).__name__}: {e}"
            log.warning("table talker unavailable (%s); template lines", self.error)

    def _write(self, prompt_text: str, prefix: str, **kw) -> str:
        if self._real is None or not self.lock.acquire(timeout=GEN_WAIT_S):
            raise RuntimeError("talker busy or not loaded")
        try:
            return self._real(prompt_text, prefix, **kw)
        finally:
            self.lock.release()


_TALKER: Optional[LiveTalker] = None


def start_talker() -> Optional[LiveTalker]:
    """Start loading the chat model in the background (web server start). Off unless ``CATAN_TALKER_ADAPTER`` names a
    converted adapter folder (scripts/convert_adapter_mlx.py); ``CATAN_TALKER_MODEL`` overrides the base model."""
    global _TALKER
    adapter = os.environ.get("CATAN_TALKER_ADAPTER", "").strip()
    if not adapter or adapter.lower() == "off":
        return None
    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        log.warning("MLX not installed: template lines")
        return None
    if _TALKER is None:
        _TALKER = LiveTalker(os.environ.get("CATAN_TALKER_MODEL", DEFAULT_BASE), adapter).start()
    return _TALKER


def get_talker() -> Optional[LiveTalker]:
    return _TALKER if _TALKER is not None and _TALKER.ready.is_set() else None
