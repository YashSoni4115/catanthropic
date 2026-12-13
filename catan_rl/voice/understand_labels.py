"""Spec VA5b labelled understanding set: loading, the fixed-hash dev / held-out split and the gate scoring.

Written and committed with ``labels/va5b_messages.jsonl`` before any understanding code existed, so neither the
split nor the scoring can follow the code. The table: the human is white, the bots red, blue and orange (as in
Yash's play-test game). Each message is labelled with:

- ``act``: recruit (asks the table to act against a player: rob, block, target, stop, gang up, don't trade with),
  accuse (says a player is winning, too strong or hiding points, without asking for an action), defend (the writer
  says he is not the threat, or asks to be left alone or not robbed, blaming whoever targets him), taunt (trash talk
  at a player or the table), question (asks something: who is winning, why a player did something, a player's
  plans or state), agree (agrees or concedes), apology, smalltalk (greetings, gg, gl, lol, chatter) or other
  (anything else: off-topic, instructions to the bots, non-offer trade talk).
- ``targets``: the players the message is about as adversaries (accused, recruited against, taunted, blamed, or
  asked about), never the writer; "leader" for "whoever's winning" / "the leader" / "whoever is in first". A
  pronoun ("him", "he", "this guy", or "u" when no bot is addressed) means the player in focus
  (``context.focus``; none: no target). A pure address (a vocative, an apology or a gg to a player) is not a
  target. Empty if none.
- ``addressee``: the bot explicitly addressed at the start of the message ("@red", "red,", "yo red", "hey red", or
  "red" followed by a second-person word or an imperative); otherwise none, and the planner picks the bots the
  message concerns. A colour later in the message, or a colour that is the subject ("red is winning"), is never the
  addressee.

``kind``: "trap" (a colour where a naive "the first colour named is the addressee" reading goes wrong: a target after
get / rob / block / this guy, a subject, an address followed by a different target, a vocative at the end) or
"plain". ``real``: Yash's own messages from his play-test (2026-12-12).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional

PATH = os.path.join(os.path.dirname(__file__), "labels", "va5b_messages.jsonl")
KINDS = ("trap", "plain")
ACTS = ("recruit", "accuse", "defend", "taunt", "question", "agree", "apology", "smalltalk", "other")
HUMAN, BOTS = "white", ("red", "blue", "orange")
GATE = {"act": 0.90, "target": 0.90, "trap": 0.95}  # held-out, scored once


def load(path: str = PATH) -> List[Dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """50/50 within each kind by a fixed hash: messages sorted by sha256 of their text, the first half (rounded down)
    is dev, the rest held-out."""
    out: Dict[str, List[Dict[str, Any]]] = {"dev": [], "heldout": []}
    for kind in KINDS:
        rs = sorted((r for r in rows if r["kind"] == kind), key=lambda r: text_hash(r["text"]))
        out["dev"] += rs[: len(rs) // 2]
        out["heldout"] += rs[len(rs) // 2:]
    return out


def canonical(u: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A reading as compared: the act, the targets as a sorted lowercase list, the addressee lowercase or None."""
    u = u or {}
    addr = u.get("addressee")
    return {"act": u.get("act") or "other", "targets": sorted({str(t).lower() for t in (u.get("targets") or [])}),
            "addressee": str(addr).lower() if addr else None}


def score(understand: Callable[[str, Optional[str]], Dict[str, Any]], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """``understand(text, focus)`` -> {act, targets, addressee}. Act accuracy over every message; target accuracy
    (the exact set) over messages whose label has a target; trap accuracy (targets AND addressee exact) over the
    traps. Reported too: addressee accuracy, false targets on messages without one, and the misses."""
    got = [(r, canonical(understand(r["text"], (r.get("context") or {}).get("focus")))) for r in rows]
    lab = {r["id"]: canonical(r["label"]) for r in rows}
    mean = lambda xs: sum(xs) / len(xs) if xs else 1.0
    tg = [(r, g) for r, g in got if lab[r["id"]]["targets"]]
    traps = [(r, g) for r, g in got if r["kind"] == "trap"]
    none = [(r, g) for r, g in got if not lab[r["id"]]["targets"]]
    out: Dict[str, Any] = {
        "n": len(got), "act": mean([g["act"] == lab[r["id"]]["act"] for r, g in got]),
        "target_n": len(tg), "target": mean([g["targets"] == lab[r["id"]]["targets"] for r, g in tg]),
        "trap_n": len(traps), "trap": mean([g["targets"] == lab[r["id"]]["targets"]
                                            and g["addressee"] == lab[r["id"]]["addressee"] for r, g in traps]),
        "addressee": mean([g["addressee"] == lab[r["id"]]["addressee"] for r, g in got]),
        "false_targets": mean([bool(g["targets"]) for r, g in none]),
        "misses": [(r["text"], g, lab[r["id"]]) for r, g in got if g != lab[r["id"]]],
    }
    out["gate"] = out["act"] >= GATE["act"] and out["target"] >= GATE["target"] and out["trap"] >= GATE["trap"]
    return out
