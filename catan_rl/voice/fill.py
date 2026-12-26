"""Fill a seed line's placeholders ({p}, {vp}, {devs}, {n}, {len}) with true public facts from a sampled situation.

``fill(seed_id, line, rec)`` -> the finished line, or None when a placeholder has no true value here. Because code
picks every colour and number, the finished line is correct by construction; a model may only reword it.
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, Optional


RES = ('wood', 'brick', 'sheep', 'wheat', 'ore')


def values(seed_id: str, rec: Dict[str, Any]) -> Dict[str, Any]:
    me, vps, facts = rec["speaker"], rec["vps"], rec["facts"]
    out: Dict[str, Any] = {"n": rec["cards"][me]}
    fact = lambda k: next((f for f in facts if f["kind"] == k and f["who"] and f["who"] != me), None)
    if seed_id == "hidden_points" and fact("hidden_points"):
        f = fact("hidden_points")
        out.update(p=f["who"].lower(), vp=f["data"]["vp"], devs=f["data"]["devs"], top=min(f["data"]["top"], 9))
    elif seed_id == "leader_close" and fact("near_win"):
        f = fact("near_win")
        out.update(p=f["who"].lower(), vp=f["data"]["vp"])
    elif seed_id == "deflect_when_ahead":
        close = [(v, c) for c, v in vps.items() if c != me and 7 <= v <= 8]
        if close:
            v, c = max(close)
            out.update(p=c.lower(), vp=v)
    elif seed_id == "cut_road" and fact("longest_road"):
        f = fact("longest_road")
        out.update(p=f["who"].lower(), len=f["data"]["length"])
    elif seed_id == "robbed_with_reason":
        mv = rec["moves"][-1] if rec["moves"] else ""
        m = re.search(r"and robbed (\w+)$", mv)
        if m:  # a stated need may be a lie about the speaker's own hand; the choice is fixed by the situation
            out.update(p=m.group(1), res=random.Random(f"{rec['game']}{rec['step']}{me}").choice(RES))
    elif seed_id == "army_race" and fact("army_race"):
        out.update(p=fact("army_race")["who"].lower())
    elif seed_id in ("lost", "other_won") and rec.get("winner"):
        out.update(p=rec["winner"].lower())
    return out


def fill(seed_id: str, line: str, rec: Dict[str, Any]) -> Optional[str]:
    vals = values(seed_id, rec)
    names = re.findall(r"\{(\w+)\}", line)
    if any(n not in vals for n in names):
        return None
    return line.format(**vals)
