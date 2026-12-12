"""Spec VA4 gates: table politics grounded in the playing model (talk only).

Seeds (docs/baselines.md): gates on 301000-301049 (50 simulated L2 games, template backend, no human chat), tuning on
301050-301099 (never run here). Quiet mode replays the same moves live in quiet mode: voice never changes a move (the
no-regress test in test_voice.py proves it), so the quiet chat of a replay is the quiet chat of the same game played
quiet. The gate definitions were recorded in docs/voice.md ("VA4 tuning and gate definitions") before any run here.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from catan_rl.tests.test_voice import cap_violations, mk, play, profile, va2_stats
from catan_rl.voice import director, rate, templates
from catan_rl.voice.backends import TemplateBackend
from catan_rl.voice.intents import DROUGHT_PLEA, KINGMAKER_V, NEAR_WIN, VP_TARGET, WAIT_ROLLS, colour_of, name_for
from catan_rl.voice.validator import playful, swear_level
from catan_rl.web.app import create_app
from catan_rl.web.session import GameSession

ROOT = Path(__file__).resolve().parents[2]
GATE_SEEDS = range(301000, 301050)
L2 = ["L2"] * 3
POLITICS = ("leader_target", "robber_deflect")
THREAT = ("leader_target", "robber_deflect", "robbed_not_leader")
BUILDS = ("BUILD_ROAD", "BUILD_SETTLEMENT", "BUILD_CITY")


# ---------------------------------------------------------------- traced games
def tracer(s: GameSession) -> None:
    """Record, per action n: every player's visible VP, the public action, production, title holders and whose move it
    is; at actions where lines came, every bot's own signals after the action (and before it, where the session froze
    them); and every served line with the intent it realized (as extracted, before any bluff)."""
    tr: Dict[str, Any] = {"vp": {}, "act": {}, "prod": {}, "titles": {}, "turn": {}, "sig": {}, "pre": {}, "said": []}
    d = s.voice
    observe, realize = d.observe, d._realize

    def obs(n, pre, post, act, events, winner, live, sig=None, pre_sig=None, why=None):
        tr["vp"][n] = {c: int(p["victory_points"]) for c, p in post["players"].items()}
        tr["act"][n] = act
        tr["prod"][n] = {e["player"]: e["cards"] for e in events if e["kind"] == "production"}
        tr["titles"][n] = {f: next((c for c, p in post["players"].items() if p.get(f)), None) for f in ("has_road", "has_army")}
        cur = post["current_player"]
        tr["turn"][n] = (cur, bool(post["players"][cur].get("has_rolled")))
        k = len(d.chat)
        out = observe(n, pre, post, act, events, winner, live, sig=sig, pre_sig=pre_sig, why=why)
        if len(d.chat) > k and sig is not None:  # still this action's state: the next one has not been applied
            tr["sig"][n] = {c: sig(c).to_dict() for c in d.bots}
            if pre_sig is not None:
                tr["pre"][n] = {c: pre_sig(c).to_dict() for c in d.bots}
        return out

    def rl(intent, n, slot, **meta):
        line = realize(intent, n, slot, **meta)
        if line is not None:
            tr["said"].append((intent, line))
        return line

    d.observe, d._realize = obs, rl
    s.trace = tr


def quiet_replay(seed: int, opp: List[str], actions: List[Any]) -> GameSession:
    """The same game, live in quiet mode (template backend, no reply model)."""
    q = GameSession("q", seed, seed % 4, list(opp), voice_backend=TemplateBackend(), replier=None, quiet=True)
    tracer(q)
    for e in actions:
        q._apply(e)
    return q


def game_row(s: GameSession, q: GameSession) -> Dict[str, Any]:
    """One full-mode game (traced) and its quiet replay, as plain numbers and the offending texts (if any)."""
    bot = [x for x in s.voice.chat if x["kind"] == "bot"]
    vp, last = s.trace["vp"], max(s.trace["vp"])
    prof = {c: s.voice.profiles[c].profanity for c in s.voice.bots}
    levels = [swear_level(x["text"]) for x in bot]
    stated: Dict[str, List[int]] = collections.defaultdict(lambda: [0, 0])
    wrong = []
    for x in bot:
        if x.get("bluffable"):
            stated[x["color"]][0] += 1
            stated[x["color"]][1] += bool(x["bluff"])
            if not x["bluff"] and x["said"] != x["truth"]:
                wrong.append(x["text"])
    return {
        "seed": s.seed, "lines": len(bot),
        "quiet_lines": sum(1 for x in q.voice.chat if x["kind"] == "bot" and x.get("intent") not in rate.PROMPTED),
        "politics_due": max(max(v.values()) for v in vp.values()) >= VP_TARGET,
        "politics": any(x.get("intent") in POLITICS for x in bot),
        # an optional line from a bot at 8+ visible VP (game over, replies, nudges and the game-over exchange may speak)
        "near_win": [x["text"] for x in bot if x["n"] in vp and vp[x["n"]][x["color"]] >= NEAR_WIN
                     and x.get("intent") not in rate.MUST_SAY + rate.PROMPTED
                     and not (x.get("intent") == "exchange" and x["n"] == last)],
        "none_swears": [x["text"] for x, lv in zip(bot, levels) if lv and prof[x["color"]] == "none"],
        "strong_cold": [x["text"] for x, lv in zip(bot, levels) if lv == 2 and not x.get("heated")],
        "playful": sum(1 for x in bot if playful(x["text"])),
        "swear": sum(1 for lv in levels if lv), "strong": sum(1 for lv in levels if lv == 2),
        # per bot: (seat, bluffable statements, bluffs, bluff index)
        "bluff": {c: (s.voice.seats[c], n, b, s.voice.profiles[c].bluff) for c, (n, b) in stated.items()},
        "threat_wrong": wrong,
        "intents": dict(collections.Counter(x.get("intent") for x in bot)),
        "quiet_intents": dict(collections.Counter(x.get("intent") for x in q.voice.chat if x["kind"] == "bot")),
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = [r["lines"] for r in rows]
    total = sum(n)
    due = [r for r in rows if r["politics_due"]]
    st = [v for r in rows for v in r["bluff"].values()]
    said, bluffs = sum(v[1] for v in st), sum(v[2] for v in st)
    seat: Dict[int, List[float]] = collections.defaultdict(lambda: [0, 0, 0.0])
    for k, m, b, idx in st:
        seat[k][0] += m
        seat[k][1] += b
        seat[k][2] += m * idx
    intents: collections.Counter = collections.Counter()
    for r in rows:
        intents.update(r["intents"])
    return {
        "games": len(rows), "mean": float(np.mean(n)), "min": min(n), "max": max(n), "over30": sum(x > 30 for x in n),
        "quiet_mean": float(np.mean([r["quiet_lines"] for r in rows])), "quiet_max": max(r["quiet_lines"] for r in rows),
        "politics_rate": sum(r["politics"] for r in due) / max(1, len(due)), "politics_games": len(due),
        "near_win": sum(len(r["near_win"]) for r in rows),
        "none_swears": sum(len(r["none_swears"]) for r in rows), "strong_cold": sum(len(r["strong_cold"]) for r in rows),
        "playful_max": max(r["playful"] for r in rows), "playful": sum(r["playful"] for r in rows),
        "swear": sum(r["swear"] for r in rows) / total, "strong": sum(r["strong"] for r in rows) / total,
        "statements": said, "bluff_rate": bluffs / max(1, said),
        "bluff_index": sum(m * idx for _, m, _, idx in st) / max(1, said),
        "bluff_seat_gap": max((abs(b / m - w / m) for m, b, w in seat.values() if m), default=0.0),
        "bluff_game_gap": max((abs(b - m * idx) for _, m, b, idx in st), default=0.0),
        "threat_wrong": sum(len(r["threat_wrong"]) for r in rows),
        "intents": dict(sorted(intents.items(), key=lambda kv: -kv[1])),
    }


@pytest.fixture(scope="module")
def gate():
    games = []
    for seed in GATE_SEEDS:
        s = play(seed, L2, backend=TemplateBackend(), hook=tracer)
        games.append((s, quiet_replay(seed, L2, list(s.actions))))
    return games


@pytest.fixture(scope="module")
def stats(gate):
    out = summarize([game_row(s, q) for s, q in gate])
    print("\nVA4 gate games: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()
                                            if k != "intents"}))
    return out


def served(gate, *types):
    """(game, intent as extracted, line) for every served line of these types."""
    return [(s, it, line) for s, _ in gate for it, line in s.trace["said"] if it.type in types]


# ---------------------------------------------------------------- amount, quiet, politics, near win, swearing
def test_va4_amount_repeats_and_style(gate, stats):
    assert 15 <= stats["mean"] <= 25 and stats["max"] <= 30, stats
    rows, st = va2_stats([s for s, _ in gate])
    assert all(r["rep_lines"] == 0 and r["rep_sents"] == 0 and r["rep_tids"] == 0 for r in rows), rows
    assert all(1 <= r["exchanges"] <= 6 for r in rows), [r["exchanges"] for r in rows]
    assert [cap_violations(s.voice.chat) for s, _ in gate] == [[]] * len(gate)
    assert max(rate.fights_after_cap(s.voice.chat) for s, _ in gate) <= rate.MAX_AFTER_CAP
    assert st["marker"] <= 0.12 and st["two_markers"] == 0 and st["tags"] == [], st


def test_va4_quiet_mode(gate, stats):
    """Quiet: at most 5 unprompted lines a game on average, and only game over and talk about trades with you (no
    greetings, no exchanges)."""
    assert stats["quiet_mean"] <= 5, stats
    for s, q in gate:
        assert q.voice.quiet and not s.voice.quiet
        for it, line in q.trace["said"]:
            assert rate.quiet_ok(it), (it.type, line["text"])
        assert not any(x.get("n") == 0 or x.get("intent") == "exchange" for x in q.voice.chat if x["kind"] == "bot")


def test_va4_politics(stats):
    assert stats["politics_games"] >= 40 and stats["politics_rate"] >= 0.80, stats


def test_va4_near_win_bots_stay_quiet(stats):
    assert stats["near_win"] == 0, stats


def test_va4_swearing(stats):
    assert stats["none_swears"] == 0 and stats["strong_cold"] == 0, stats
    assert stats["playful_max"] <= 2 and stats["playful"] >= 1, stats
    assert stats["swear"] <= 0.12 and stats["strong"] <= 0.06, stats


# ---------------------------------------------------------------- truth: threat lines and bluffing
def test_va4_threat_lines_name_the_top_threat_unless_bluffed(gate, stats):
    """A threat line names the speaker's own top threat (its signals at that action), or, when it bluffs, another
    player it ranks; never itself, never the robber or blocker it answers; the speaker is not the bigger threat."""
    seen = collections.Counter()
    for s, it, line in served(gate, *THREAT):
        sig = s.trace["sig"][line["n"]][line["color"]]
        top = sig["ranking"][0]
        assert line["bluffable"] == "threat" and line["truth"] == top, (it.type, line)
        assert line["said"] == top if not line["bluff"] else line["said"] in sig["ranking"][1:], line
        assert line["said"] != line["color"] and sig["threat"][top] > sig["own"], line
        who = it.facts.get("mover") or it.facts.get("blocker")
        if it.type != "leader_target":
            assert line["said"] != colour_of(who, line["color"], s.human), line
        e = templates.ENTRY_BY_TID[line["tid"]]
        if "{target}" in e.text and line["said"] != s.human:
            assert line["said"].lower() in line["text"].lower(), line
        seen[(it.type, line["bluff"])] += 1
    assert stats["threat_wrong"] == 0
    assert all(seen[(t, False)] > 0 for t in THREAT) and sum(seen[(t, True)] for t in THREAT) > 0, seen


def test_va4_bluff_rate_matches_the_index(stats):
    """Pooled over the gate games, realized bluffs per bluffable statement sit within 0.10 of the statement-weighted
    index (all bots, and each seat as a bot); per bot and game the schedule keeps |bluffs - statements x index| < 1."""
    assert stats["statements"] >= 100, stats
    assert abs(stats["bluff_rate"] - stats["bluff_index"]) <= 0.10, stats
    assert stats["bluff_seat_gap"] <= 0.10 and stats["bluff_game_gap"] < 1.0, stats


def test_va4_leader_target_fires_on_the_targets_own_moment(gate):
    """A gang-up call follows its target's build, new title or 7+ visible VP, from a bot that ranks it first."""
    n_seen = 0
    for s, it, line in served(gate, "leader_target"):
        n, actor = line["n"], colour_of(it.facts["actor"], line["color"], s.human)
        assert actor == line["truth"], line
        act, ev = s.trace["act"][n], it.facts["event"]
        if ev == "build":
            assert act["type"] in BUILDS and act["actor"] == actor, (act, line)
        elif ev == "title":
            prev = s.trace["titles"][max(m for m in s.trace["titles"] if m < n)]
            now = s.trace["titles"][n]
            assert any(now[f] == actor != prev[f] for f in now), (line, prev, now)
        else:
            assert s.trace["vp"][n][actor] >= VP_TARGET, line
        n_seen += 1
    assert n_seen > 0


def test_va4_deflect_follows_someone_elses_seven_or_knight(gate):
    n_seen = 0
    for s, it, line in served(gate, "robber_deflect"):
        act = s.trace["act"][line["n"]]
        mover = colour_of(it.facts["mover"], line["color"], s.human)
        assert act["actor"] == mover != line["color"], (act, line)
        assert (act["type"] == "ROLL" and sum(act["dice"]) == 7) or act["type"] == "PLAY_KNIGHT_CARD", (act, line)
        n_seen += 1
    assert n_seen > 0


def test_va4_robbed_or_blocked_while_someone_else_leads(gate):
    n_seen = 0
    for s, it, line in served(gate, "robbed_not_leader"):
        act = s.trace["act"][line["n"]]
        who = colour_of(it.facts.get("mover") or it.facts.get("blocker"), line["color"], s.human)
        assert act["actor"] == who and line["truth"] != who, (act, line)
        if it.facts["what"] == "rob":
            assert act["type"] == "MOVE_ROBBER" and act["victim"] == line["color"], (act, line)
        else:
            assert act["type"] in BUILDS, (act, line)
        n_seen += 1
    assert n_seen > 0


# ---------------------------------------------------------------- truth: one test per condition
def test_va4_discard_line_only_when_the_bot_discards(gate):
    n_seen = 0
    for s, it, line in served(gate, "discard_mine"):
        act = s.trace["act"][line["n"]]
        assert act["type"] == "DISCARD_RESOURCE" and act["actor"] == line["color"], (act, line)
        n_seen += 1
    assert n_seen > 0


def _received(tr, c, n):
    """Resources ``c`` got in the open at action ``n``: production, a trade, a port, year of plenty, monopoly."""
    a, got = tr["act"][n], set()
    if a["type"] == "ROLL":
        got |= {r for r, k in tr["prod"][n].get(c, {}).items() if k}
    elif a["type"] == "CONFIRM_TRADE" and c in (a.get("offerer"), a.get("partner")):
        got |= {r for r, k in (a["get"] if c == a["offerer"] else a["give"]).items() if k}
    elif a["actor"] == c and a["type"] == "MARITIME_TRADE":
        got.add(a["get"])
    elif a["actor"] == c and a["type"] == "PLAY_YEAR_OF_PLENTY":
        got |= set(a["cards"])
    elif a["actor"] == c and a["type"] == "PLAY_MONOPOLY":
        got.add(a["resource"])
    return got


def test_va4_finally_some_only_after_waiting_for_a_needed_card(gate):
    """"finally some X": X is one of the bot's top needs before the action (or it asked for X in 2+ of its own offers),
    it got X in the open at that action, and before it went WAIT_ROLLS+ rolls without getting X in the open."""
    n_seen = 0
    for s, it, line in served(gate, "got_need"):
        tr, n, c, r = s.trace, line["n"], line["color"], it.facts["resource"]
        assert r in _received(tr, c, n), line
        asked = sum(1 for m, a in tr["act"].items() if m < n and a["type"] == "OFFER_TRADE" and a["actor"] == c
                    and isinstance(a.get("get"), dict) and a["get"].get(r))
        assert r in tr["pre"][n][c]["needs"] or asked >= 2, (line, tr["pre"][n][c]["needs"], asked)
        w = 0
        for m in sorted(m for m in tr["act"] if m < n):
            if tr["act"][m]["type"] == "ROLL":
                w = 1 if r in _received(tr, c, m) else w + 1
            elif r in _received(tr, c, m):
                w = 0
        assert w >= WAIT_ROLLS, (line, w)
        n_seen += 1
    assert n_seen > 0


def test_va4_roll_plea_only_before_its_own_roll_after_a_drought(gate):
    n_seen = 0
    for s, it, line in served(gate, "roll_plea"):
        tr, n, c = s.trace, line["n"], line["color"]
        assert tr["act"][n]["type"] == "END_TURN" and tr["turn"][n] == (c, False), line
        d = 0
        for m in sorted(m for m in tr["act"] if m <= n):
            if tr["act"][m]["type"] == "ROLL":
                d = 0 if tr["prod"][m].get(c) else d + 1
        assert d >= DROUGHT_PLEA, (line, d)
        sig = tr["sig"][n][c]
        assert line["bluffable"] == "need" and line["truth"] == sig["number"] and it.facts["number"] == sig["number"]
        assert line["said"] == (sig["decoy"] if line["bluff"] else sig["number"]), line
        assert str(line["said"]) in line["text"] or str(line["said"]) == "8" and "eight" in line["text"], line
        n_seen += 1
    assert n_seen > 0


def test_va4_apology_only_when_the_victim_is_not_the_top_threat(gate):
    """The robber's line: "had to do it my bad" (sorry_*) only when the victim is not the robber's top threat (its
    ranking before the move); "had it coming" (top_*) only when it is."""
    kinds = collections.Counter()
    for s, it, line in served(gate, "robber_by_me"):
        cond = templates.ENTRY_BY_TID[line["tid"]].cond
        if not cond or not cond.startswith(("sorry", "top")):
            continue
        victim = colour_of(it.facts["victim"], line["color"], s.human)
        rank = s.trace["pre"][line["n"]][line["color"]]["ranking"].index(victim) + 1
        assert (rank > 1) if cond.startswith("sorry") else (rank == 1), (line, rank)
        kinds[cond[:3]] += 1
    assert kinds["sor"] > 0, kinds


def test_va4_kingmaker_only_when_out_of_it_and_the_leader_is_close(gate):
    seen = collections.Counter()
    for s, it, line in served(gate, "kingmaker"):
        sig = s.trace["sig"][line["n"]][line["color"]]
        top, runner = sig["ranking"][:2]
        assert sig["own"] < KINGMAKER_V and s.trace["vp"][line["n"]][top] >= NEAR_WIN, (line, sig)
        assert colour_of(it.facts["leader"], line["color"], s.human) == top
        assert colour_of(it.facts["runner"], line["color"], s.human) == runner
        seen[(s.seed, line["color"])] += 1
    assert seen and max(seen.values()) == 1, seen  # at most once per bot and game


def test_va4_title_jab_only_when_taking_it_from_a_bot():
    """"haha fuck you <previous>" is written only for a title taken from a bot, for salty bots; never from nobody or
    from you (the template conditions; the served-line checks are in the swearing gate)."""
    hot = profile("cocky", "General American", "salty")
    for typ, flag, key in (("lr_mine", "longest_road", "length"), ("la_mine", "largest_army", "knights")):
        def jabs(prev, p=hot):
            it = mk(typ, {"subject": "me", "holder": "me", "previous": prev, flag: "me", key: 5, "building": "road"})
            return [e.text for e in templates.entries(it, p.tone, p.profanity) if "fuck you" in e.text]
        assert jabs("Red") and not jabs(None) and not jabs("you")
        assert not jabs("Red", profile("cocky", "General American", "mild"))


def test_va4_apology_templates_need_a_known_rank():
    """No apology or "had it coming" line without the robber's own ranking (no signals: silence instead)."""
    tile = {"resource": "ore", "number": 8}
    for rank, sorry, top in ((None, False, False), (1, False, True), (2, True, False), (3, True, False)):
        f = {"subject": "me", "mover": "me", "victim": "Red", "tile": tile, "blocked": ["Red"], "stolen": None}
        if rank is not None:
            f["victim_rank"] = rank
        conds = {e.cond for e in templates.entries(mk("robber_by_me", f), "cocky", "none")}
        assert any(c.startswith("sorry") for c in conds) == sorry and any(c.startswith("top") for c in conds) == top


# ---------------------------------------------------------------- quiet mode, the hidden index, determinism
def test_va4_quiet_mode_toggles_and_persists():
    s = GameSession("q", 301000, 0, L2, voice_backend=TemplateBackend(), replier=None, quiet=True)
    assert s.voice.quiet and s.payload()["voice_quiet"] is True
    assert not any(x["kind"] == "bot" for x in s.voice.chat)  # no greetings in quiet mode
    s.set_quiet(False)
    d = s.to_dict()
    assert d["voice"]["quiet"] is False
    assert GameSession.from_dict({**d, "voice": {**d["voice"], "quiet": True}}).voice.quiet
    assert not GameSession.from_dict(d).voice.quiet
    full = GameSession("f", 301000, 0, L2, voice_backend=TemplateBackend(), replier=None)
    assert any(x["kind"] == "bot" and x["n"] == 0 for x in full.voice.chat) and not full.voice.quiet


def test_va4_bluff_index_never_reaches_the_browser(tmp_path):
    """The bluff index and every line's bluff record stay on the server: the saved game has them, the payload not."""
    import random
    from catan_rl.tests.test_web import advance, new
    c = create_app(tmp_path / "s", tmp_path / "d").test_client()
    p = advance(c, new(c, 301000, 0, L2), random.Random(301000))
    assert p["done"]
    saved = json.loads(next((tmp_path / "s").glob("*.json")).read_text())
    assert all("bluff" in v for v in saved["voice"]["profiles"].values())
    assert any(x.get("bluffable") for x in saved["voice"]["chat"]), "no bluffable line in this game: probe is vacuous"
    q = c.get(f"/api/games/{p['id']}").get_json()
    for payload in (p, q):
        assert all(set(x) == {"id", "n", "color", "kind", "text"} for x in payload["chat"])
        assert all(set(v) == {"accent", "family", "tone", "rate"} for v in payload["voices"].values())
        blob = json.dumps({k: v for k, v in payload.items() if k != "chat"})
        assert "bluff" not in blob and "truth" not in blob


def test_va4_template_lines_identical_across_hash_seeds():
    code = ("import json,sys;sys.path.insert(0,'.');from catan_rl.tests.test_voice import play;"
            "from catan_rl.voice.backends import TemplateBackend;"
            "s=play(301000,['L2','L2','L2'],backend=TemplateBackend());"
            "print(json.dumps({'chat':s.voice.chat,'actions':s.actions},sort_keys=True))")
    outs = []
    for h in ("0", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=h)
        outs.append(subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                                   check=True).stdout)
    assert outs[0] == outs[1]
    chat = json.loads(outs[0])["chat"]
    assert any(x.get("bluffable") for x in chat) and any(x.get("intent") in POLITICS for x in chat)


def test_va4_exchange_answers_what_was_said(monkeypatch):
    """A bluffed gang-up call (the bot ranks one player first and names another) is answered about the player it
    named: an exchange reads the line as said, never the hidden truth."""
    s = GameSession("x", 301000, 0, L2, voice_backend=TemplateBackend(), replier=None)
    d = s.voice
    sp, truth, alt = d.bots
    for c in d.bots:
        d.profiles[c] = dataclasses.replace(d.profiles[c], chattiness=1.5, bluff=1.0 if c == sp else 0.0)
    monkeypatch.setitem(rate.LEADER_TARGET, "vp", 1.0)
    monkeypatch.setitem(director.P_EXCHANGE, "callout", 1.0)
    pub = s._vpub
    vp = int(pub["players"][truth]["victory_points"])
    nm = name_for(truth, sp, s.human)
    f = {"subject": nm, "target": nm, "actor": nm, "leader": nm, "event": "vp", "vp": vp, "target_vp": vp}
    it = d.extractor._mk("leader_target", sp, "all", f, pub,
                         meta={"bluff_kind": "threat", "field": "target", "truth": truth, "alts": [alt], "sig": {}})
    got = []
    real = d._realize

    def rl(intent, n, slot, **meta):
        line = real(intent, n, slot, **meta)
        if line is not None:
            got.append((intent, line))
        return line
    d._realize = rl
    d._speak([it], 5)
    call = next(line for i, line in got if i.type == "leader_target")
    assert call["bluff"] and call["said"] == alt and call["truth"] == truth
    ex = [i for i, _ in got if i.type == "exchange"]
    assert ex and all(colour_of(i.facts["leader"], i.speaker, s.human) == alt for i in ex), [i.facts for i in ex]


# ---------------------------------------------------------------- the per-bot leak rule in talk selection
def _cands_for(c: str, rnd) -> List[Any]:
    """A random set of VA4-style candidates for bot ``c`` (facts as rate.py reads them)."""
    tile = {"resource": "ore", "number": 8}
    pool = [mk("leader_target", {"subject": "Red", "target": "Red", "actor": "Red", "event": e, "vp": 7}) for e in ("vp", "title", "build")]
    pool += [mk("robber_plea", {"subject": "me", "mover": "you"}, "you"),
             mk("robber_deflect", {"subject": "Red", "mover": "you", "target": "Red"}, "you"),
             mk("robber_on_me", {"subject": "Red", "mover": "Red", "victim": "me", "tile": tile, "again": rnd.random() < 0.5}),
             mk("robbed_not_leader", {"subject": "Red", "what": "rob", "mover": "Red", "target": "White"}),
             mk("got_need", {"subject": "me", "resource": "ore", "via": "roll"}), mk("kingmaker", {"subject": "Red", "leader": "Red"}),
             mk("drought", {"subject": "me", "rolls": 6}), mk("big_production", {"subject": "me", "sum": 6, "count": 3})]
    picked = [i for i in pool if rnd.random() < 0.35]
    calls = [i for i in picked if i.type == "leader_target"]
    picked = [i for i in picked if i.type != "leader_target"] + calls[:1]  # the extractor makes at most one call a bot
    return [dataclasses.replace(i, speaker=c) for i in picked]


def test_va4_talk_selection_decides_each_bot_alone():
    """Reviewer (VA4): one bot's wish (what it wants to say) depends only on its own candidates and public state:
    adding or removing another bot's candidates never changes it. And a wish that does not realize takes no slot, so
    a bot's served line and its slot are the same as if the other bot had wanted nothing."""
    import random
    rnd = random.Random(301097)
    seats = {"ORANGE": 0, "BLUE": 1, "RED": 2, "WHITE": 3}
    profiles = {c: dataclasses.replace(profile("hype", "General American", "none"), chattiness=0.7 + 0.3 * k)
                for k, c in enumerate(("BLUE", "RED", "WHITE"))}
    chat: List[Dict[str, Any]] = []
    checked = 0
    for n in range(1, 3000):
        mine = _cands_for("BLUE", rnd)
        others = _cands_for("RED", rnd) + _cands_for("WHITE", rnd)
        full = rate.plan(mine + others, n, 301097, seats, profiles, chat)
        alone = rate.plan(mine, n, 301097, seats, profiles, chat)
        assert [i for i in full if i.speaker == "BLUE"] == alone, n
        # serve the full plan where nothing but BLUE's line realizes, and BLUE's plan alone: the same slot and outcome
        for plan_ in (full, alone):
            budget, got = rate.Budget(chat), []
            for i in plan_:
                if budget.admits(i) and i.speaker == "BLUE":
                    got.append((i, budget.lines))
                    budget.served(i)
            if plan_ is full:
                with_others = got
        assert with_others == got, n
        checked += bool(alone)
    assert checked > 1000


def test_va4_budget_counts_only_served_lines_and_reserves_the_forced_exchange():
    line = lambda k, intent="drought", c="BLUE": {"id": k, "n": k, "kind": "bot", "color": c, "text": "x", "intent": intent}
    call = mk("leader_target", {"subject": "Red", "target": "Red", "actor": "Red", "event": "vp", "vp": 7})
    plea = mk("robber_plea", {"subject": "me", "mover": "you"}, "you")
    b = rate.Budget([])
    assert b.admits(call) and b.admits(plea)
    b.served(call)
    assert not b.admits(call) and b.admits(plea)  # one gang-up call an action
    b.served(plea)
    assert not b.admits(plea)  # two lines an action
    capped = [line(k) for k in range(rate.SOFT_CAP)]
    fight = mk("you_robbed_me", {"subject": "you", "mover": "you", "victim": "me"}, "you")
    assert rate.Budget(capped).room == rate.MAX_AFTER_CAP - 1  # no exchange yet: the forced game-over one takes a slot
    assert rate.Budget(capped[:-1] + [line(99, "exchange")]).room == rate.MAX_AFTER_CAP
    win = mk("win_other", {"subject": "Red", "winner": "Red"})
    full = capped + [line(100, "you_robbed_me")]
    assert not rate.Budget(full).admits(fight) and rate.Budget(full).admits(win)


def test_va4_no_bot_at_8_nudges_while_another_can():
    import copy
    s = GameSession("n", 301099, 0, L2, voice_backend=TemplateBackend(), replier=None)
    d = s.voice
    hot = d.bots[0]
    pub = copy.deepcopy(s._vpub)
    pub["players"][hot]["victory_points"] = 8
    got = [d.nudge(t, 1, t, pub) for t in range(1, 13)]
    assert [x for x in got if x] and all(x["color"] != hot for x in got if x)
    pub2 = copy.deepcopy(pub)
    for c in d.bots:
        pub2["players"][c]["victory_points"] = 8
    assert d.nudge(50, 1, 50, pub2) is not None  # everyone at 8: someone still nudges


def test_va4_chat_trim_keeps_the_bots_own_lines():
    """Past CHAT_KEEP lines the oldest messages, replies and nudges go first; the bots' unprompted lines (which carry
    the bluff schedule, the cap and the limits) stay."""
    s = GameSession("t", 301099, 0, L2, voice_backend=TemplateBackend(), replier=None)
    d = s.voice
    c = d.bots[0]
    for k in range(5):
        d._add(k + 1, c, "bot", f"line {k}", intent="leader_target", bluffable="threat", truth="RED", said="RED", bluff=False)
    d._add(6, c, "bot", "gg fuckers", intent="win_mine", playful=True)
    before = (d.statements(c), d.playful_lines(), len(rate.unprompted(d.chat)))
    for k in range(director.CHAT_KEEP + 100):
        d._add(10 + k, s.human, "human", f"spam {k}")
    assert len(d.chat) == director.CHAT_KEEP
    assert (d.statements(c), d.playful_lines(), len(rate.unprompted(d.chat))) == before


# ---------------------------------------------------------------- the model signals themselves
def _mid_game(seed: int, opp: List[str], steps: int = 260) -> GameSession:
    s = play(seed, opp, backend=TemplateBackend(), max_steps=steps)
    assert s.awaiting() != "over"
    return s


def test_va4_signals_sources_rows_and_batching():
    """L2 seats use the value head (one batch for all of them, so every access order gives bit-identical values),
    other seats the public heuristic; an L2 bot's own odds, marginal rows (one more card: its own count and hand total
    both go up) and threat rows (another player's public view, hand and dev columns replaced by the trade valuer's
    public estimates) are the values the spec names."""
    from catan_rl.trade import rules as R
    from catan_rl.trade.valuer import HAND_TOTAL, OWN, OWN_DEV
    from catan_rl.winprob.features import public_features
    from catanatron.models.player import Color
    s = _mid_game(301097, ["L2", "L2", "weighted_random"])
    s._sig = None
    src_a, src_b = s._signal_source(), s._signal_source()
    bots = [c for c in s._order if c != s.human]
    a = {c: src_a.get(c) for c in bots}
    b = {c: src_b.get(c) for c in reversed(bots)}
    assert a == b  # bit-identical, whichever bot is asked first
    kinds = s.seat_kind
    assert {c: a[c].source for c in bots} == {c: "l2" if kinds[c] == "L2" else "public" for c in bots}
    values = s._values
    st, g = s.env.game.state, s.env.game
    for c in bots:
        if kinds[c] != "L2":
            continue
        me = Color(c)
        x0 = public_features(g, me)
        assert abs(a[c].own - values(x0[None])[0]) < 1e-5
        for r in range(5):
            x = x0.copy()
            x[OWN[r]] += 1
            x[HAND_TOTAL[0]] += 1
            assert abs(a[c].marginal[r] - (values(x[None])[0] - a[c].own)) < 1e-5
        for p, v in a[c].threat:
            xp = public_features(g, Color(p))
            xp[OWN_DEV] = R.dev_estimate(st, Color(p), me)
            xp[OWN] = R.public_estimate(st, Color(p))
            assert abs(v - values(xp[None])[0]) < 1e-5, (c, p)
        assert set(a[c].ranking) == set(bots + [s.human]) - {c}


def test_va4_needs_number_and_decoy():
    from catan_rl.voice import signals as S
    from catanatron.models.player import Color
    s = _mid_game(301096, L2)
    st = s.env.game.state
    seen = 0
    for c in (x for x in s._order if x != s.human):
        sg = s._signal_source().get(c)
        w = [max(x, 0.0) for x in sg.marginal]
        pos = sorted((i for i in range(5) if sg.marginal[i] > 0), key=lambda i: (-sg.marginal[i], i))[:2]
        assert sg.needs == tuple(S.RES[i] for i in pos)
        sc = S.number_score(st, Color(c), w)
        if sg.number is not None:
            assert sc[sg.number] == max(sc.values()) > 0
            seen += 1
        free = [n for n in S.NUMBERS if n != sg.number and sc.get(n, 0.0) == 0]
        if free:
            assert sg.decoy in free and S.pips(sg.decoy) == max(S.pips(n) for n in free)
    assert seen > 0
