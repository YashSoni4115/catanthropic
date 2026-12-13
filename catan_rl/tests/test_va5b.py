"""Spec VA5b gates: replies that listen (understand the message, plan the responders and stances, then phrase).

Seeds (docs/baselines.md): VA5b test-only 301200-301299. The labelled understanding set
(catan_rl/voice/labels/va5b_messages.jsonl) uses no seeds; it was written and committed before any understanding code,
and the test below freezes it.
"""
from __future__ import annotations

import hashlib

from catan_rl.voice import understand_labels as U

LABELS_SHA256 = "7d210b4d1c09f0dd058a133fb06dd02da3f058b2514fa19f599eec02203368ec"  # the committed set, never edited


def test_labelled_set_is_frozen_and_split_50_50():
    with open(U.PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == LABELS_SHA256
    rows = U.load()
    assert len(rows) >= 160 and sum(r["kind"] == "trap" for r in rows) >= 30, len(rows)
    assert len({r["text"] for r in rows}) == len(rows) and len({r["id"] for r in rows}) == len(rows)
    real = {r["text"] for r in rows if r["real"]}
    assert real == {"get this guy orange bro", "chill Im not winning"}
    sp = U.split(rows)
    assert not {r["id"] for r in sp["dev"]} & {r["id"] for r in sp["heldout"]}
    for k in U.KINDS:
        d, h = (sum(r["kind"] == k for r in sp[s]) for s in ("dev", "heldout"))
        assert d + h == sum(r["kind"] == k for r in rows) and abs(d - h) <= 1, (k, d, h)
    for r in rows:
        lab = r["label"]
        assert lab["act"] in U.ACTS, r
        assert set(lab["targets"]) <= set(U.BOTS) | {"leader"} and U.HUMAN not in lab["targets"], r
        assert lab["addressee"] in (None,) + U.BOTS, r
        assert (r.get("context") or {}).get("focus") in (None,) + U.BOTS, r
