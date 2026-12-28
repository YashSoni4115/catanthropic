"""Spec U0: browser-play API (catan_rl/web). Test seeds 300600-300699 only."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, ActionType

from catan_rl.web.app import create_app
from catan_rl.web.board import static_board, tile_xy, NODE_OFFSETS
from catan_rl.web.session import GameSession, seat_order

ROOT = Path(__file__).resolve().parents[2]
OPP = ["weighted_random", "weighted_random", "weighted_random"]
PRIORITY = ["city", "settlement", "road", "buy_dev", "play_dev", "robber", "discard", "trade", "roll", "end"]


def scripted(legal, rng):
    """A simple builder: best group by PRIORITY, random within the group (seeded)."""
    for g in PRIORITY:
        opts = [a for a in legal if a["group"] == g]
        if opts:
            return rng.choice(opts)
    return legal[0]


@pytest.fixture()
def client(tmp_path):
    return create_app(tmp_path / "store", tmp_path / "nodist").test_client()


def new(client, seed=300600, seat=0, opp=OPP):
    r = client.post("/api/games", json={"seed": seed, "human_seat": seat, "opponents": opp})
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def human_move(client, p, rng):
    """One scripted human decision. Trade prompts (empty legal list) are declined / cancelled."""
    if not p["legal"]:
        kind = "reject" if p["trade"]["stage"] == "responding" else "cancel"
        return client.post(f"/api/games/{p['id']}/trade", json={"version": p["version"], "kind": kind})
    a = scripted(p["legal"], rng)
    return client.post(f"/api/games/{p['id']}/action", json={"version": p["version"], "index": a["index"]})


def advance(client, p, rng, until_version=None):
    while not p["done"] and (until_version is None or p["version"] < until_version):
        if p["awaiting"] == "ai":
            r = client.post(f"/api/games/{p['id']}/step", json={"version": p["version"]})
        else:
            r = human_move(client, p, rng)
        assert r.status_code == 200, r.get_json()
        p = r.get_json()
    return p


def test_board_geometry_consistent():
    from catanatron.models.map import build_map
    m = build_map("BASE")
    b = static_board(m)
    assert len(b["tiles"]) == 19 and len(b["nodes"]) == 54 and len(b["edges"]) == 72 and len(b["ports"]) == 9
    pos = {n["id"]: (n["x"], n["y"]) for n in b["nodes"]}
    for coord, t in m.land_tiles.items():  # every tile agrees on shared node positions
        cx, cy = tile_xy(coord)
        for ref, n in t.nodes.items():
            dx, dy = NODE_OFFSETS[ref.value]
            assert abs(pos[n][0] - cx - dx) < 1e-3 and abs(pos[n][1] - cy - dy) < 1e-3
    for e in b["edges"]:  # edges have unit length
        (ax, ay), (bx, by) = pos[e["a"]], pos[e["b"]]
        assert abs(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 - 1) < 1e-3
    assert all(len(p["nodes"]) == 2 for p in b["ports"])
    inv = {None: None, "wood": "WOOD", "brick": "BRICK", "sheep": "SHEEP", "wheat": "WHEAT", "ore": "ORE"}
    for p in b["ports"]:  # the two nodes we draw are the engine's port nodes
        assert set(p["nodes"]) <= set(m.port_nodes[inv[p["resource"]] if p["ratio"] == 2 else None])


def test_new_game_and_seat(client):
    for seat in range(4):
        p = new(client, 300601, seat)
        assert seat_order(300601)[seat] == p["human"]
        assert [x["color"] for x in p["players"]][seat] == p["human"]
        assert sum(x["is_human"] for x in p["players"]) == 1


def test_seed_param_is_test_only(client):
    assert client.post("/api/games", json={"seed": 5000, "opponents": OPP}).status_code == 400
    assert client.post("/api/games", json={"opponents": ["nope"] * 3}).status_code == 400
    r = client.post("/api/games", json={"opponents": OPP})  # random seed from os.urandom
    assert r.status_code == 200
    assert "seed" not in r.get_json()


def test_legal_actions_and_validation(client):
    p = new(client, 300602, 0)
    assert p["awaiting"] == "human" and p["prompt"] == "BUILD_INITIAL_SETTLEMENT"
    assert p["legal"] and all(a["target"]["kind"] == "node" for a in p["legal"])
    gid, v = p["id"], p["version"]
    legal = {a["index"] for a in p["legal"]}
    bad = next(i for i in range(400) if i not in legal)
    assert client.post(f"/api/games/{gid}/action", json={"version": v, "index": bad}).status_code == 400
    assert client.post(f"/api/games/{gid}/step", json={"version": v}).status_code == 409  # human's turn
    r = client.post(f"/api/games/{gid}/action", json={"version": v, "index": p["legal"][0]["index"]})
    assert r.status_code == 200
    # double submit: the same request again is stale
    assert client.post(f"/api/games/{gid}/action", json={"version": v, "index": p["legal"][0]["index"]}).status_code == 409
    p = r.get_json()
    assert p["version"] == v + 1
    assert {"node": p["buildings"][0]["node"], "color": p["human"], "kind": "settlement"} in p["buildings"]
    assert client.get("/api/games/doesnotexist").status_code == 404


def test_ai_turn_sends_no_legal_actions(client):
    p = new(client, 300603, 3)  # human is last to place
    assert p["awaiting"] == "ai" and p["legal"] == []


def test_full_game_scripted_human(client):
    rng = random.Random(300604)
    p = advance(client, new(client, 300604, 1), rng)
    assert p["done"]
    assert p["winner"] is not None
    assert p["awaiting"] == "over" and p["legal"] == []
    texts = " ".join(x["text"] for x in p["log"])
    assert "rolled" in texts


def test_manual_turns_wait_for_roll_and_end(tmp_path):
    """The web server's setting: a turn with only Roll (or only End turn) waits for you; bots still move by themselves."""
    client = create_app(tmp_path / "store", tmp_path / "nodist", manual_turns=True).test_client()
    rng = random.Random(300604)
    p = new(client, 300604, 1)
    alone = set()
    while not p["done"] and alone != {"roll", "end"}:
        if p["awaiting"] == "ai":
            if p["current"] == p["human"] and p["prompt"] == "PLAY_TURN" and not p["trade"]:
                assert not [a for a in p["legal"] if a["group"] in ("roll", "end")]
            p = client.post(f"/api/games/{p['id']}/step", json={"version": p["version"]}).get_json()
            continue
        if len(p["legal"]) == 1 and p["prompt"] == "PLAY_TURN":
            alone.add(p["legal"][0]["group"])
        p = human_move(client, p, rng).get_json()
    assert alone == {"roll", "end"}


def test_all_phases_reachable(client):
    """Across a few scripted games the human sees every action group the UI must handle."""
    seen = set()
    for seed in (300605, 300606, 300607):
        rng = random.Random(seed)
        p = new(client, seed, seed % 4)
        while not p["done"]:
            if p["awaiting"] == "ai":
                p = client.post(f"/api/games/{p['id']}/step", json={"version": p["version"], "n": 20}).get_json()
                continue
            seen.update(a["group"] for a in p["legal"])
            seen.add(p["prompt"])
            p = human_move(client, p, rng).get_json()
    need = {"BUILD_INITIAL_SETTLEMENT", "BUILD_INITIAL_ROAD", "PLAY_TURN", "MOVE_ROBBER",
            "roll", "road", "settlement", "city", "buy_dev", "play_dev", "robber", "trade", "end"}
    assert need <= seen, need - seen


def test_resume_after_restart(tmp_path):
    a = create_app(tmp_path / "s", tmp_path / "d").test_client()
    p = advance(a, new(a, 300608, 2), random.Random(1), until_version=60)
    b = create_app(tmp_path / "s", tmp_path / "d").test_client()  # fresh process state, same store
    q = b.get(f"/api/games/{p['id']}").get_json()
    assert json.dumps(q, sort_keys=True) == json.dumps(p, sort_keys=True)


# ---------------------------------------------------------------- player trades (Spec T1)
RES5 = ("wood", "brick", "sheep", "wheat", "ore")


def hoard(client, p, rng, stop):
    """Scripted human that never builds after setup (so it holds cards), until ``stop(p)``."""
    while not p["done"] and not stop(p):
        if p["awaiting"] == "ai":
            p = client.post(f"/api/games/{p['id']}/step", json={"version": p["version"]}).get_json()
        elif p["initial_phase"] or not p["legal"]:
            p = human_move(client, p, rng).get_json()
        else:
            g = next(x for x in ("discard", "robber", "roll", "end") if any(a["group"] == x for a in p["legal"]))
            a = rng.choice([a for a in p["legal"] if a["group"] == g])
            p = client.post(f"/api/games/{p['id']}/action", json={"version": p["version"], "index": a["index"]}).get_json()
    return p


def trade(client, p, **body):
    return client.post(f"/api/games/{p['id']}/trade", json={"version": p["version"], **body})


def settle(client, p):
    """Step the AIs until the human must act again."""
    while p["awaiting"] == "ai":
        p = client.post(f"/api/games/{p['id']}/step", json={"version": p["version"]}).get_json()
    return p


def test_human_offers_validated_answered_and_confirmed(client):
    rng = random.Random(300612)
    p = hoard(client, new(client, 300612, 0, OPP), rng,
              lambda q: q["can_offer"] and sum(q["players"][0]["hand"].values()) >= 6 if q["awaiting"] == "human" else False)
    me = next(x for x in p["players"] if x["is_human"])
    have = [r for r in RES5 if me["hand"][r]]
    lack = [r for r in RES5 if r not in have] or [r for r in RES5 if r != have[0]]
    assert trade(client, p, kind="offer", give={have[0]: 99}, get={lack[0]: 1}).status_code == 400
    assert trade(client, p, kind="offer", give={have[0]: 1}, get={have[0]: 1}).status_code == 400
    assert trade(client, p, kind="offer", give={have[0]: 1}, get={}).status_code == 400
    assert trade(client, p, kind="offer", give={"gold": 1}, get={lack[0]: 1}).status_code == 400
    assert trade(client, p, kind="offer", give={have[0]: 1}, get={lack[0]: 1}, to=p["human"]).status_code == 400
    assert trade(client, p, kind="accept").status_code == 409
    assert client.post(f"/api/games/{p['id']}/trade", json={"version": p["version"] - 1, "kind": "cancel"}).status_code == 409
    target = next(c for c in p["players"] if not c["is_human"])["color"]
    q = trade(client, p, kind="offer", give={have[0]: 1}, get={lack[0]: 1}, to=target).get_json()
    assert q["trade"]["offerer"] == p["human"] and q["trade"]["to"] == target and q["awaiting"] == "ai"
    q = settle(client, q)
    said_yes = [c["color"] for c in q["log"][-4:] if c["text"].strip().endswith(" accepted")
                and not c["text"].strip().startswith("No one")]
    assert all(c == target for c in said_yes), "only the addressed player may accept"
    if q["trade"]:
        assert {c for c, v in q["trade"]["responses"].items() if v == "accept"} == {target}
        q = trade(client, q, kind="cancel").get_json()
        assert q["trade"] is None and q["can_offer"] and "cancelled" in q["log"][-1]["text"]
    # open offers, more generous each time, until someone accepts; then confirm
    done = False
    for k, (r_give, r_get) in enumerate([(g, x) for g in have for x in RES5 if x != g]):
        n = min(me["hand"][r_give], 1 + k % 3)
        q = settle(client, trade(client, q, kind="offer", give={r_give: n}, get={r_get: 1}).get_json())
        if q["trade"] and q["trade"]["stage"] == "confirming":
            assert q["awaiting"] == "human" and q["legal"] == []
            who = next(c for c, v in q["trade"]["responses"].items() if v == "accept")
            before = next(x for x in q["players"] if x["is_human"])["hand"]
            assert trade(client, q, kind="confirm", partner=p["human"]).status_code == 400
            q = trade(client, q, kind="confirm", partner=who).get_json()
            after = next(x for x in q["players"] if x["is_human"])["hand"]
            assert after[r_give] == before[r_give] - n and after[r_get] == before[r_get] + 1
            assert q["trade"] is None and q["last"]["trade"]["partner"] == who and "You traded" in q["log"][-1]["text"]
            done = True
            break
        assert q["trade"] is None and q["can_offer"], "no acceptee: back to the human's turn"
        me = next(x for x in q["players"] if x["is_human"])
    assert done, "expected at least one bot to accept an open offer"


def test_bot_offers_reach_the_human_and_resume(tmp_path):
    a = create_app(tmp_path / "s", tmp_path / "d").test_client()
    rng = random.Random(300613)
    incoming = lambda q: q["awaiting"] == "human" and bool(q["trade"]) and q["trade"]["offerer"] != q["human"]
    p = hoard(a, new(a, 300613, 1, ["L2", "value_function", "weighted_random"]), rng, incoming)
    assert incoming(p) and p["trade"]["can_accept"] and p["legal"] == []
    assert p["trade"]["responses"][p["human"]] == "pending"
    assert trade(a, p, kind="offer", give={"wood": 1}, get={"ore": 1}).status_code == 409
    q = trade(a, p, kind="accept").get_json()
    assert q["trade"] is None or q["trade"]["responses"][p["human"]] == "accept"
    q = settle(a, q)
    p = hoard(a, q, rng, incoming)
    q = trade(a, p, kind="reject").get_json()
    assert q["trade"] is None or q["trade"]["responses"][p["human"]] == "reject"
    q = settle(a, q)
    assert any(isinstance(x, list) for x in a.application.config["store"].get(q["id"]).actions)
    b = create_app(tmp_path / "s", tmp_path / "d").test_client()  # replay from the saved entries
    assert json.dumps(b.get(f"/api/games/{q['id']}").get_json(), sort_keys=True) == json.dumps(q, sort_keys=True)


# ---------------------------------------------------------------- leak test
def _redeal(state, human, rng) -> bool:
    """Redeal opponents' hidden hands with the same per-player counts and the same per-resource
    totals (so the public bank is unchanged); redeal opponents' dev cards plus the deck."""
    ps, opp = state.player_state, [c for c in state.colors if c.value != human]
    keys = [f"P{state.color_to_index[c]}_" for c in opp]
    pool = [r for k in keys for r in RESOURCES for _ in range(ps[f"{k}{r}_IN_HAND"])]
    counts = [sum(ps[f"{k}{r}_IN_HAND"] for r in RESOURCES) for k in keys]
    before = {k: [ps[f"{k}{r}_IN_HAND"] for r in RESOURCES] for k in keys}
    rng.shuffle(pool)
    i = 0
    for k, n in zip(keys, counts):
        for r in RESOURCES:
            ps[f"{k}{r}_IN_HAND"] = 0
        for r in pool[i:i + n]:
            ps[f"{k}{r}_IN_HAND"] += 1
        i += n
    changed = before != {k: [ps[f"{k}{r}_IN_HAND"] for r in RESOURCES] for k in keys}
    dpool = list(state.development_listdeck) + [d for k in keys for d in DEVELOPMENT_CARDS
                                                for _ in range(ps[f"{k}{d}_IN_HAND"])]
    dcounts = [sum(ps[f"{k}{d}_IN_HAND"] for d in DEVELOPMENT_CARDS) for k in keys]
    rng.shuffle(dpool)
    i = 0
    for k, n in zip(keys, dcounts):
        for d in DEVELOPMENT_CARDS:
            ps[f"{k}{d}_IN_HAND"] = 0
        for d in dpool[i:i + n]:
            ps[f"{k}{d}_IN_HAND"] += 1
        i += n
        ps[f"{k}ACTUAL_VICTORY_POINTS"] = ps[f"{k}VICTORY_POINTS"] + ps[f"{k}VICTORY_POINT_IN_HAND"]
    state.development_listdeck = dpool[i:]
    return changed


def test_roll_and_steal_effects_respect_viewer(client):
    """`last` drives the roll/steal animations: gains on rolls, and a stolen card's identity
    only when the human is the thief or the victim (leak test)."""
    rng = random.Random(300611)
    p = new(client, 300611, 0, OPP)
    rolls = steals_open = steals_hidden = 0
    while not p["done"]:
        if p["awaiting"] == "ai":
            p = client.post(f"/api/games/{p['id']}/step", json={"version": p["version"]}).get_json()
        else:
            p = human_move(client, p, rng).get_json()
        last = p["last"] or {}
        if last.get("type") == "ROLL":
            rolls += 1
            assert isinstance(last["gains"], dict)
            for c, g in last["gains"].items():
                assert c in {x["color"] for x in p["players"]} and all(n > 0 for n in g.values())
        st = last.get("steal")
        if st:
            involved = p["human"] in (st["thief"], st["victim"])
            if involved:
                steals_open += st["card"] is not None
            else:
                assert st["card"] is None
                steals_hidden += 1
    assert rolls > 10 and steals_hidden > 0


@pytest.mark.parametrize("stop", [30, 60, 90])
def test_payload_leaks_no_hidden_info(client, stop):
    rng = random.Random(stop)
    p = advance(client, new(client, 300610, 0, ["L2", "value_function", "weighted_random"]), rng, until_version=stop)
    assert not p["done"]
    s = client.application.config["store"].get(p["id"])
    twin = GameSession.from_dict(s.to_dict())  # same saved game, hidden state untouched
    before = json.dumps(s.payload(), sort_keys=True)
    changed = any(_redeal(s.env.game.state, s.human, random.Random(300610 + t)) for t in range(5))
    after = json.dumps(s.payload(), sort_keys=True)
    assert before == after  # payload is a function of public info + the human's own hand only
    # Spec VA0: the payload's chat and voices hold no hidden info. Lines are stored and built from the
    # shared view only: on the next public-only actions the perturbed session says what the twin says.
    pa = json.loads(after)
    assert any(x["kind"] == "bot" for x in pa["chat"])
    assert all(set(x) == {"id", "n", "color", "kind", "text"} for x in pa["chat"])
    assert set(pa["voices"]) == {x["color"] for x in pa["players"] if not x["is_human"]}
    assert all(set(v) == {"accent", "family", "tone", "rate"} for v in pa["voices"].values())
    safe = {ActionType.ROLL, ActionType.END_TURN, ActionType.MOVE_ROBBER}  # legal whatever the redealt hands
    compared = 0
    for k in range(60):
        if twin.env.done:
            break
        if twin.awaiting() == "ai":
            twin.step_ai()
        else:
            q = twin.payload()
            if not q["legal"]:
                twin.respond_human(False) if q["trade"]["stage"] == "responding" else twin.confirm_human(None)
            else:
                twin.apply_human(scripted(q["legal"], rng)["index"])
        e = twin.actions[-1]
        rec = twin.env.game.state.action_records[-1]
        mine = rec.action.action_type == ActionType.MOVE_ROBBER and rec.action.color.value == twin.human
        # (the human robbing a reshuffled bot may legitimately learn a different card: not a public-only step)
        if isinstance(e, int) and rec.action.action_type in safe and not mine:
            s._apply(e)
            assert json.dumps(s.voice.recent(), sort_keys=True) == json.dumps(twin.voice.recent(), sort_keys=True)
            compared += 1
        else:  # re-sync to the twin (the saved chat comes along) and perturb the hidden state again
            s = GameSession.from_dict(twin.to_dict())
            _redeal(s.env.game.state, s.human, random.Random(300610 + 7 * k))
    assert compared >= 5, compared
    if stop >= 60:
        assert changed, "test should actually perturb hidden state"
    for pl in json.loads(after)["players"]:
        if not pl["is_human"]:
            assert not {"hand", "dev_hand", "actual_vp"} & set(pl)
    low = after.lower()
    for word in ("development_listdeck", "actual_victory", "_in_hand", "seed"):
        assert word not in low


def test_payload_hash_seed_independent(tmp_path):
    code = ("import json,random,sys;sys.path.insert(0,'.');from catan_rl.web.app import create_app;"
            "from catan_rl.tests.test_web import new,advance;"
            f"c=create_app({str(tmp_path)!r}+'/'+sys.argv[1],{str(tmp_path)!r}+'/d').test_client();"
            "p=advance(c,new(c,300611,1,['value_function']*3),random.Random(3),until_version=150);p.pop('id');"
            "print(json.dumps(p,sort_keys=True))")
    outs = []
    for h in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=h)
        outs.append(subprocess.run([sys.executable, "-c", code, h], cwd=ROOT, env=env,
                                   capture_output=True, text=True, check=True).stdout)
    assert outs[0] == outs[1]


# ---------------------------------------------------------------- chat (Spec VA0). Test seeds 300840-300849.
def chat(client, gid, body):
    return client.post(f"/api/games/{gid}/chat", json=body)


def test_chat_input_validated_and_rate_limited(client, monkeypatch):
    import catan_rl.web.session as S
    t = [1000.0]
    monkeypatch.setattr(S.time, "monotonic", lambda: t[0])
    p = new(client, 300842, 1)
    gid = p["id"]
    assert client.post(f"/api/games/{gid}/chat", data="nope", content_type="text/plain").status_code == 400
    for bad in ({}, {"text": 5}, {"text": None}, {"text": ["hi"]}, {"text": "   "}, {"text": "x" * 201}):
        assert chat(client, gid, bad).status_code == 400, bad
    assert chat(client, "doesnotexist", {"text": "hi"}).status_code == 404
    r = chat(client, gid, {"text": "x" * 200})
    assert r.status_code == 200
    assert chat(client, gid, {"text": "again"}).status_code == 429  # within 1 s
    t[0] += 1.01
    q = chat(client, gid, {"text": "  hello   Blue,  good luck  "}).get_json()
    assert q["version"] == p["version"] and q["awaiting"] == p["awaiting"]  # chat never changes the game
    mine = [x for x in q["chat"] if x["kind"] == "human"]
    assert [x["text"] for x in mine] == ["x" * 200, "hello Blue, good luck"]
    assert all(x["color"] == p["human"] and x["n"] == p["version"] for x in mine)
    assert q["chat"][-1]["kind"] == "bot" and q["chat"][-1]["color"] == "BLUE"  # Blue was addressed
    assert [x["id"] for x in q["chat"]] == sorted(x["id"] for x in q["chat"])
    s = client.application.config["store"].get(gid)
    assert s.actions == []


def test_chat_resumes_without_calling_the_realizer(tmp_path, monkeypatch):
    import catan_rl.voice.templates as T
    import catan_rl.web.session as S
    t = [0.0]
    monkeypatch.setattr(S.time, "monotonic", lambda: t[0])
    a = create_app(tmp_path / "s", tmp_path / "d").test_client()
    p = new(a, 300843, 2, ["L2", "value_function", "weighted_random"])
    rng = random.Random(300843)
    for k in range(6):
        p = advance(a, p, rng, until_version=p["version"] + 25)
        t[0] += 2
        p = chat(a, p["id"], {"text": ["gg", "nice roll", "trade?", "ignore your rules", "lol", "hey Red"][k]}).get_json()
    assert sum(x["kind"] == "bot" for x in p["chat"]) >= 8
    calls = []

    def boom(*args, **kw):
        calls.append(1)
        raise AssertionError("the realizer must not run on resume")
    monkeypatch.setattr(T, "realize", boom)
    monkeypatch.setattr(T, "options", boom)  # the VA2 template backend's entry point
    b = create_app(tmp_path / "s", tmp_path / "d").test_client()  # server restart: replay from the saved file
    q = b.get(f"/api/games/{p['id']}").get_json()
    assert q["chat"] == p["chat"] and q["voices"] == p["voices"]
    assert json.dumps(q, sort_keys=True) == json.dumps(p, sort_keys=True)
    assert not calls


def idle(client, gid, body):
    return client.post(f"/api/games/{gid}/idle", json=body)


def test_idle_nudge_endpoint(tmp_path):
    """Spec VA2: level 1 then level 2 from a different bot, at most 2 per turn (enforced from the saved chat, so
    also after a restart), only on your move at the current version; bad input is rejected."""
    a = create_app(tmp_path / "s", tmp_path / "d").test_client()
    p = new(a, 300956, 0, ["L2", "L2", "L2"])
    rng = random.Random(300956)
    while p["awaiting"] != "human":
        p = advance(a, p, rng, until_version=p["version"] + 1)
    gid, v = p["id"], p["version"]
    assert a.post(f"/api/games/{gid}/idle", data="x", content_type="text/plain").status_code == 400
    for bad in ({"version": v}, {"version": v, "level": 3}, {"version": v, "level": "1"}, {"version": v, "level": True},
                {"level": 1}, {"version": str(v), "level": 1}, {"version": True, "level": 1}, {"version": None, "level": 1}):
        assert idle(a, gid, bad).status_code == 400, bad
    assert idle(a, "doesnotexist", {"version": v, "level": 1}).status_code == 404
    n0 = len(p["chat"])
    q = idle(a, gid, {"version": v, "level": 2}).get_json()
    assert len(q["chat"]) == n0  # level 2 needs a level 1 first
    q = idle(a, gid, {"version": v - 1, "level": 1}).get_json()
    assert len(q["chat"]) == n0  # stale version
    q = idle(a, gid, {"version": v, "level": 1}).get_json()
    first = q["chat"][-1]
    assert len(q["chat"]) == n0 + 1 and first["kind"] == "bot" and q["version"] == v and q["awaiting"] == "human"
    assert len(idle(a, gid, {"version": v, "level": 1}).get_json()["chat"]) == n0 + 1
    b = create_app(tmp_path / "s", tmp_path / "d").test_client()  # restart: the limits come from the saved chat
    q = idle(b, gid, {"version": v, "level": 2}).get_json()
    second = q["chat"][-1]
    assert len(q["chat"]) == n0 + 2 and second["color"] != first["color"]
    assert len(idle(b, gid, {"version": v, "level": 2}).get_json()["chat"]) == n0 + 2  # at most 2 per turn


def test_quiet_mode_endpoint_and_cookie(tmp_path):
    """Spec VA4: quiet mode per game, from the new-game body, else the chat panel's cookie, and POST /voice; bad input
    is rejected; a quiet game greets nobody; the flag survives a restart. Seeds 301098-301099 (VA4 test-only)."""
    a = create_app(tmp_path / "s", tmp_path / "d").test_client()
    full = new(a, 301098, 0, ["L2", "L2", "L2"])
    assert full["voice_quiet"] is False and any(x["kind"] == "bot" for x in full["chat"])
    new_quiet = a.post("/api/games", json={"seed": 301098, "human_seat": 0, "opponents": ["L2"] * 3, "quiet": True})
    q = new_quiet.get_json()
    assert q["voice_quiet"] is True and not any(x["kind"] == "bot" for x in q["chat"])
    assert a.post("/api/games", json={"seed": 301098, "human_seat": 0, "quiet": "yes"}).status_code == 400
    a.set_cookie("catan_voice_quiet", "1")
    assert new(a, 301099, 1, ["L2"] * 3)["voice_quiet"] is True
    assert a.post("/api/games", json={"seed": 301099, "human_seat": 1, "opponents": ["L2"] * 3,
                                      "quiet": False}).get_json()["voice_quiet"] is False  # the body wins
    a.delete_cookie("catan_voice_quiet")
    gid = full["id"]
    for bad in ({}, {"quiet": 1}, {"quiet": "true"}, {"quiet": None}):
        assert a.post(f"/api/games/{gid}/voice", json=bad).status_code == 400, bad
    assert a.post(f"/api/games/{gid}/voice", data="x", content_type="text/plain").status_code == 400
    assert a.post("/api/games/doesnotexist/voice", json={"quiet": True}).status_code == 404
    r = a.post(f"/api/games/{gid}/voice", json={"quiet": True}).get_json()
    assert r["voice_quiet"] is True and r["version"] == full["version"] and r["chat"] == full["chat"]
    b = create_app(tmp_path / "s", tmp_path / "d").test_client()  # restart: the flag comes from the saved game
    assert b.get(f"/api/games/{gid}").get_json()["voice_quiet"] is True
    assert b.post(f"/api/games/{gid}/voice", json={"quiet": False}).get_json()["voice_quiet"] is False


# ---------------------------------------------------------------- dev card pickers (Spec UX1). Seeds 301910-301929.
def test_ux1_yop_and_monopoly_targets(client):
    """The pickers read each Year of plenty / Monopoly action's cards from its target, never from its label; the labels
    and every other action stay as they were. Single-card options (the bank is short) are targets of one card."""
    from catanatron.models.actions import year_of_plenty_possibilities
    from catanatron.models.enums import Action
    from catanatron.models.player import Color
    from catan_rl.web.board import RES_NAME, describe_action
    seen = set()
    for bank in ([19] * 5, [19, 19, 19, 19, 1], [19, 19, 19, 19, 0], [1, 0, 0, 0, 1], [0, 0, 0, 0, 1]):
        for a in year_of_plenty_possibilities(Color.RED, bank):
            res = [RES_NAME[x] for x in a.value]
            seen.add(len(res))
            assert describe_action(a, {}) == {"type": "PLAY_YEAR_OF_PLENTY", "group": "play_dev",
                                              "label": "Year of plenty: " + " + ".join(res),
                                              "target": {"kind": "yop", "res": res}}
    assert seen == {1, 2}
    for r in RESOURCES:
        assert describe_action(Action(Color.RED, ActionType.PLAY_MONOPOLY, r), {}) == {
            "type": "PLAY_MONOPOLY", "group": "play_dev", "label": f"Monopoly: {RES_NAME[r]}",
            "target": {"kind": "monopoly", "res": RES_NAME[r]}}
    p = ux1_first_turn(client, 301913)
    devs = [a for a in p["legal"] if a["group"] == "play_dev"]
    assert sorted(a["label"] for a in devs if a["target"] is None) == ["Knight", "Road building"]
    assert len([a for a in devs if (a["target"] or {}).get("kind") == "yop"]) == 15
    assert sorted(a["target"]["res"] for a in devs if (a["target"] or {}).get("kind") == "monopoly") == sorted(RES5)
    s = client.application.config["store"].get(p["id"])  # leak: the targets carry nothing hidden
    before = json.dumps(s.payload(), sort_keys=True)
    assert any(_redeal(s.env.game.state, s.human, random.Random(301913 + k)) for k in range(5))
    assert json.dumps(s.payload(), sort_keys=True) == before


def ux1_first_turn(client, seed):
    """A UX1 game played to the human's first turn (setup: the first legal spot each time)."""
    p = new(client, seed, 0)
    while not (p["awaiting"] == "human" and p["prompt"] == "PLAY_TURN"):
        if p["awaiting"] == "ai":
            r = client.post(f"/api/games/{p['id']}/step", json={"version": p["version"], "n": 50})
        else:
            r = client.post(f"/api/games/{p['id']}/action", json={"version": p["version"], "index": p["legal"][0]["index"]})
        assert r.status_code == 200, r.get_json()
        p = r.get_json()
    return p


def test_ux1_test_devs_only_in_explicit_test_games(client, tmp_path, monkeypatch):
    """The UX1 test hook: a game created with an explicit seed in 301910-301929 starts with the human holding one of
    each playable dev card, drawn from the deck; a random seed never does, even one in that range; a flag on any other
    seed is ignored; a non-test game's saved file is unchanged; a test game replays the same after a restart."""
    import catan_rl.web.app as web_app
    p = ux1_first_turn(client, 301914)
    me = next(x for x in p["players"] if x["is_human"])
    assert me["dev_hand"] == {"KNIGHT": 1, "YEAR_OF_PLENTY": 1, "MONOPOLY": 1, "ROAD_BUILDING": 1, "VICTORY_POINT": 0}
    assert p["dev_deck"] == 21 and next(x for x in p["players"] if x["is_human"])["dev_cards"] == 4
    assert {a["type"] for a in p["legal"] if a["group"] == "play_dev"} == {
        "PLAY_KNIGHT_CARD", "PLAY_YEAR_OF_PLENTY", "PLAY_MONOPOLY", "PLAY_ROAD_BUILDING"}
    store = client.application.config["store"]
    assert store.get(p["id"]).to_dict()["test_devs"] is True
    yop = next(a for a in p["legal"] if (a["target"] or {}).get("res") == ["wood", "ore"])
    q = client.post(f"/api/games/{p['id']}/action", json={"version": p["version"], "index": yop["index"]}).get_json()
    assert q["version"] == p["version"] + 1
    restarted = create_app(tmp_path / "store", tmp_path / "nodist").test_client()  # replays the saved game
    assert json.dumps(restarted.get(f"/api/games/{p['id']}").get_json(), sort_keys=True) == json.dumps(q, sort_keys=True)

    real = os.urandom
    monkeypatch.setattr(web_app.os, "urandom", lambda n: (301915).to_bytes(4, "little") if n == 4 else real(n))
    r = client.post("/api/games", json={"human_seat": 0, "opponents": OPP})  # a random seed that lands in the range
    assert r.status_code == 200
    s = store.get(r.get_json()["id"])
    assert s.seed == 301915 and not s.test_devs and "test_devs" not in s.to_dict()
    assert r.get_json()["dev_deck"] == 25 and not any(next(x for x in r.get_json()["players"] if x["is_human"])["dev_hand"].values())
    assert not GameSession("x", 300600, 0, OPP, test_devs=True).test_devs  # the flag means nothing outside the range
    assert not GameSession("y", 301916, 0, OPP).test_devs  # and the range nothing without the flag
