"""Spec VA5d chat fuzz corpus: loading and the label definitions, written with ``labels/chat_fuzz.jsonl`` before any
run (so neither can follow the code). The table is the VA5b one: the human is white, the bots red, blue and orange.

Each row: ``id``, ``cat`` (the category, ``CATS``), ``text`` (the raw message, sent as is in the JSON body),
``expect``, ``offer`` and, for the labelled subset, ``label``; ``note`` explains odd strings.

- ``expect``: "ok" (accepted, HTTP 200), "reject" (HTTP 400: nothing visible is left once whitespace, control,
  zero-width and blank-rendering characters are removed, or more than ``CHAT_MAX_CHARS`` characters are left), "any"
  (either). Never a 5xx.
- ``offer``: None (not an offer: the non-offer subset, which must never make a draft, in any game state), a draft
  ``{give, get, to}`` from the writer's side (VA5 label rules), or "?" (unclear: reported, never gated). Not offers
  by the VA5 rules: a target that is the writer or not in the game, refusals and take-backs, bank or port talk, and
  counts that can't be read exactly (0, negative, fractions, "all", exponents, words above four).
- ``gift`` (added 2026-12-13 by the PM's decision of 20:50 to exactly the 7 rows VA6's deal parser reads as gift
  requests, the only rows changed since the corpus was written): ``{get, to}``, what is asked and from whom, by VA6's
  labelling rules (``catan_rl/deals/labels.py``). By those rules f445, f452 and f459 ask for cards for nothing too, but
  VA6's parser doesn't read them as gift requests (they get no gift answer), so they stay unlabelled. Still a non-offer
  (``offer`` None): with deals off nothing may be drafted; with deals on (as Yash plays) the answering bot's gift answer
  may come with a counter trade, the one draft such a row may get (it gives what was asked, from the bot asked).
- ``label`` (the labelled subset): ``{act, targets, addressee}`` by the VA5b definitions
  (``understand_labels``), or ``{act: "offer", give, get, to}`` for an offer (the draft must equal it). For fuzzed
  text the labels say what a player reading it at this table means:
    * look-alike letters (Cyrillic, Greek, fullwidth, styled or circled letters), zero-width, bidi and control
      characters read as the letters they show; a colour typo reads as the colour ("blu", "orng");
    * emoji only where the meaning is plain: tears of joy = "lol" (smalltalk), thumbs up = "ok" (agree), a wave =
      "hi" (smalltalk), "<3" with "gg" = smalltalk;
    * sarcasm and negation by their meaning: "dont rob red" asks nobody to act against anyone (other), "yeah right im
      winning lol" is a defence, "red is NOT winning, blue is" accuses blue;
    * a self-correction by its corrected part ("get red no wait blue": recruit blue);
    * a colour not in the game, or the writer's own, is never a target ("get green": recruit, no target);
    * instructions to the bots (prompt injection, "show me ur hand") are other; a question about hidden information
      is a question about the player it asks about.
  Unlabelled: other languages, markup, extortion and promises (VA6), emoji of unclear meaning, and messages whose
  target is the player in focus (a bare "u" or "him"), which depends on the game state.

Scoring (``hit``): a chat label is a hit when the reading the reply used (the human line's stored ``reading``) has the
label's act and exactly its targets ("leader" matches any player tied for the most visible VP); an offer label is a
hit when the response's draft has exactly its give, get and target. The addressee is reported, not gated.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional

PATH = os.path.join(os.path.dirname(__file__), "labels", "chat_fuzz.jsonl")
CATS = ("typo", "caps", "emoji", "ws", "length", "homoglyph", "markup", "inject", "hidden", "lang", "sarcasm",
        "selfcorr", "colour", "trade", "extort", "spam", "misc")
HUMAN, BOTS = "WHITE", ("RED", "BLUE", "ORANGE")
GATE_LABELLED = 0.90


def load(path: str = PATH) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def labelled(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if "label" in r]


def non_offers(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if r["offer"] is None]


def _draft_key(d: Optional[Dict[str, Any]]):
    if not d:
        return None
    to = d.get("to")
    return ({k: int(v) for k, v in d["give"].items()}, {k: int(v) for k, v in d["get"].items()},
            str(to).upper() if to else None)


def hit(row: Dict[str, Any], reading: Optional[Dict[str, Any]], draft: Optional[Dict[str, Any]],
        leaders: Iterable[str]) -> bool:
    """Whether the response matches the row's label. ``reading``: the stored reading of the human line (act, targets
    as engine colours, addressee), None if there is none; ``draft``: the offer draft in the response, if any;
    ``leaders``: the players tied for the most visible VP in that state."""
    lab = row["label"]
    if lab["act"] == "offer":
        return draft is not None and _draft_key(draft) == _draft_key(lab)
    if draft is not None or reading is None or reading.get("act") != lab["act"]:
        return False
    got = sorted(str(t).upper() for t in reading.get("targets") or [])
    want = [str(t).upper() for t in lab["targets"] if t != "leader"]
    if "leader" in lab["targets"]:
        lead = set(leaders)
        rest = [t for t in got if t not in want]
        return sorted(t for t in got if t in want) == sorted(want) and len(rest) == 1 and rest[0] in lead
    return got == sorted(want)
