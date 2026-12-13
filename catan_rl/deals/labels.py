"""Spec VA6 parser gate: the labelled deal set, its fixed dev / held-out split and its scoring.

``labels/va6_deals.jsonl`` was written before any deal parser existed and is frozen by its sha256 (test_va6). Every
row: ``id``, ``kind``, ``text`` and ``label``. Labels read from the writer's side (you are white, the bots red, blue
and orange): ``give`` is what you give, ``get`` what you get, ``to`` the bot you address (None: everyone), and
``promise`` ``{type: no_rob | no_block, by: me | you}``: ``me`` when you promise (you extort: "... or the robber's on
u"), ``you`` when the bot you deal with promises (you pay for protection: "... if u keep the robber off me").
Deal kinds: rob_me, rob_you, block_me, block_you. Non-deal kinds (label None): gift (a request for cards for nothing;
``gift`` holds what is asked and from whom, scored but not gated), trade (a plain offer with no promise), threat (a bare
threat or promise with no trade) and ambiguous (no single clear deal: an unclear direction or count, alternatives, the
past, a hedge, a take-back).

A sensible reader's direction rules the labels follow: role words decide ("gimme", "ur", "my", "ill give", "take",
"u get"); without them the promiser gets the better side of a lopsided trade ("2 wheat for a sheep or the robber's on u":
you get 2 wheat); an equal trade with no role word in a deal is ambiguous.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PATH = Path(__file__).resolve().parent / "labels" / "va6_deals.jsonl"
DEAL_KINDS = ("rob_me", "rob_you", "block_me", "block_you")
NONE_KINDS = ("gift", "trade", "threat", "ambiguous")
KINDS = DEAL_KINDS + NONE_KINDS


def load(path: Path = PATH) -> List[Dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def split(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Within each kind, rows sorted by the sha256 of their text: the first half is dev, the rest held-out."""
    out: Dict[str, List[Dict[str, Any]]] = {"dev": [], "heldout": []}
    for k in KINDS:
        rs = sorted((r for r in rows if r["kind"] == k), key=lambda r: hashlib.sha256(r["text"].encode()).hexdigest())
        h = len(rs) // 2
        out["dev"] += rs[:h]
        out["heldout"] += rs[h:]
    return out


def is_deal(out: Optional[Dict[str, Any]]) -> bool:
    return isinstance(out, dict) and isinstance(out.get("promise"), dict)


def same_deal(out: Optional[Dict[str, Any]], lab: Dict[str, Any]) -> bool:
    """Joint match: trade (both sides with counts), promise (type and who promises) and target."""
    if not is_deal(out):
        return False
    p = out["promise"]
    return (out.get("give") == lab["give"] and out.get("get") == lab["get"] and out.get("to") == lab["to"]
            and p.get("type") == lab["promise"]["type"] and p.get("by") == lab["promise"]["by"])


def score(rows: List[Dict[str, Any]], parse: Callable[[str], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    """Gate numbers: the joint accuracy over deals, false deals among non-deals; reported: gift requests read as gifts
    (what is asked and from whom), and the misses."""
    deals = [r for r in rows if r["kind"] in DEAL_KINDS]
    nones = [r for r in rows if r["kind"] in NONE_KINDS]
    gifts = [r for r in rows if r["kind"] == "gift"]
    got = {r["id"]: parse(r["text"]) for r in rows}
    ok = [r for r in deals if same_deal(got[r["id"]], r["label"])]
    false = [r for r in nones if is_deal(got[r["id"]])]
    gift_ok = [r for r in gifts if isinstance(got[r["id"]], dict) and got[r["id"]].get("gift")
               and got[r["id"]].get("get") == r["gift"]["get"] and got[r["id"]].get("to") == r["gift"]["to"]]
    by_type = {t: sum(1 for r in deals if r["label"]["promise"]["type"] == t) for t in ("no_rob", "no_block")}
    by_dir = {b: sum(1 for r in deals if r["label"]["promise"]["by"] == b) for b in ("me", "you")}
    return {"deals": len(deals), "deals_ok": len(ok), "deal_acc": len(ok) / len(deals) if deals else None,
            "nondeals": len(nones), "false_deals": len(false), "gifts": len(gifts), "gifts_ok": len(gift_ok),
            "by_type": by_type, "by_dir": by_dir,
            "misses": [{"id": r["id"], "text": r["text"], "got": got[r["id"]]} for r in deals if r not in ok],
            "false": [{"id": r["id"], "text": r["text"], "got": got[r["id"]]} for r in false]}
