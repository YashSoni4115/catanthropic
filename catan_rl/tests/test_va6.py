"""Spec VA6 gates: deals and extortion (docs/voice.md).

Seeds (docs/baselines.md): VA6 test-only 301500-301599. The labelled deal set (catan_rl/deals/labels/va6_deals.jsonl)
uses no seeds; it was written and committed before any parser code, and the test below freezes it.
"""
from __future__ import annotations

import hashlib

from catan_rl.deals import labels as DL

LABELS_SHA256 = "f3eb8169c18f729cd64a74c9136205f2f0a6b732a2942fde460c43c499abb190"  # the committed set, never edited


def test_va6_labelled_set_is_frozen_and_split():
    with open(DL.PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == LABELS_SHA256
    rows = DL.load()
    assert len(rows) >= 80 and len({r["text"] for r in rows}) == len(rows) == len({r["id"] for r in rows})
    assert {r["kind"] for r in rows} == set(DL.KINDS)
    sp = DL.split(rows)
    assert not {r["id"] for r in sp["dev"]} & {r["id"] for r in sp["heldout"]}
    held = sp["heldout"]
    deals = [r for r in held if r["kind"] in DL.DEAL_KINDS]
    assert len(held) >= 30 and len(held) - len(deals) >= 10
    for t in ("no_rob", "no_block"):
        assert sum(r["label"]["promise"]["type"] == t for r in deals) >= 8, t
    assert {r["label"]["promise"]["by"] for r in deals} == {"me", "you"}
    for r in rows:
        assert (r["label"] is not None) == (r["kind"] in DL.DEAL_KINDS), r
        if r["kind"] == "gift":
            assert r["gift"]["get"], r
