"""Spec VA5 labelled parser set: loading, the fixed-hash dev / held-out split and the gate scoring.

Written and committed with ``labels/va5_offers.jsonl`` before any parser existed, so neither the split nor the
scoring can follow the parser. Each message is labelled from the typing human's side: ``give`` is what you give,
``get`` what you get, ``to`` the colour you address (``None``: everyone); a ``None`` label means "not an offer".
Kinds: ``clear`` (offers with exact labels, gated), ``none`` (non-offers, many of them trade talk, gated), ``hard``
(fuzzy or ambiguous messages, reported, never gated).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional

PATH = os.path.join(os.path.dirname(__file__), "labels", "va5_offers.jsonl")
KINDS = ("clear", "none", "hard")
RES = ("wood", "brick", "sheep", "wheat", "ore")
COLOURS = ("red", "blue", "white", "orange")
GATE = {"clear_exact": 0.95, "false_offers": 0.02}  # held-out: exact match on clear offers, offers parsed from non-offers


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


def canonical(offer: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """An offer as compared: positive counts only, colours lowercase; None (not an offer) stays None."""
    if offer is None:
        return None
    side = lambda d: {r: int(n) for r, n in sorted((d or {}).items()) if int(n) > 0}
    to = offer.get("to")
    return {"give": side(offer.get("give")), "get": side(offer.get("get")), "to": to.lower() if to else None}


def score(parse: Callable[[str], Optional[Dict[str, Any]]], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """``parse(text)`` -> an offer {give, get, to} or None. Clear offers: exact match of give, get and target.
    Non-offers: the share parsed as an offer at all (a false offer). Hard cases: exact match of the label (an offer
    or None), reported only. Misses are listed for the report."""
    out: Dict[str, Any] = {}
    for kind in KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        got = [(r, canonical(parse(r["text"]))) for r in rs]
        if kind == "none":
            bad = [(r["text"], g) for r, g in got if g is not None]
            out["false_offers"] = len(bad) / max(1, len(rs))
        else:
            bad = [(r["text"], g) for r, g in got if g != canonical(r["label"])]
            out[f"{kind}_exact"] = 1 - len(bad) / max(1, len(rs))
        out[f"{kind}_n"] = len(rs)
        out[f"{kind}_misses"] = bad
    out["gate"] = out["clear_exact"] >= GATE["clear_exact"] and out["false_offers"] <= GATE["false_offers"]
    return out
