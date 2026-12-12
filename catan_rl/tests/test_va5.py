"""Spec VA5 gates: chat to trades (typed offers become pre-filled trade drafts; nothing executes from chat).

Seeds (docs/baselines.md): VA5 test-only 301100-301199. The labelled parser set
(catan_rl/voice/labels/va5_offers.jsonl) uses no seeds; it was written and committed before any parser code, and the
test below freezes it.
"""
from __future__ import annotations

import hashlib

from catan_rl.voice import trade_labels as T

LABELS_SHA256 = "bbd7a090b8b2f314f5b4d7f348388cdf8490a665c53241a81025154eb8d98e02"  # the committed set, never edited


def test_labelled_set_is_frozen_and_split_50_50():
    with open(T.PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == LABELS_SHA256
    rows = T.load()
    n = {k: sum(r["kind"] == k for r in rows) for k in T.KINDS}
    assert n["clear"] >= 120 and n["none"] >= 50 and n["hard"] >= 30 and len(rows) >= 200, n
    assert len({r["text"] for r in rows}) == len(rows) and len({r["id"] for r in rows}) == len(rows)
    sp = T.split(rows)
    assert not {r["id"] for r in sp["dev"]} & {r["id"] for r in sp["heldout"]}
    for k in T.KINDS:
        d, h = (sum(r["kind"] == k for r in sp[s]) for s in ("dev", "heldout"))
        assert d + h == n[k] and abs(d - h) <= 1, (k, d, h)
    for r in rows:
        lab = r["label"]
        assert (lab is not None) == (r["kind"] == "clear") or r["kind"] == "hard", r
        if lab:
            assert set(lab["give"]) | set(lab["get"]) <= set(T.RES) and not set(lab["give"]) & set(lab["get"]), r
            assert all(v >= 1 for v in list(lab["give"].values()) + list(lab["get"].values())), r
            assert lab["to"] in (None,) + T.COLOURS, r
