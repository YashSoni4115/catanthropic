"""The generated-line filter, and one tiny sampler run (one short game)."""
from catan_rl.voice.chat_filter import check

REC = {"speaker": "BLUE", "vps": {"RED": 6, "BLUE": 4, "WHITE": 3, "ORANGE": 9}, "cards": {"RED": 5, "BLUE": 3, "WHITE": 2, "ORANGE": 7},
       "facts": [{"kind": "near_win", "who": "ORANGE", "score": 7, "text": "", "data": {"vp": 9}}],
       "table_talk": [], "board": "orange: 9 pts", "moves": ["orange rolled a 8"], "memory": {"facts": [], "older": "", "recent": []}}


def test_a_good_line_passes_and_bad_ones_are_named():
    assert check("wtf block orange they have 9", REC) == []
    assert "names itself" in check("blue is fine", REC)
    assert "names a player not in the game" in check("block green", REC)
    assert "number not in the situation" in check("orange is on 11", REC)
    assert "gendered pronoun for a player" in check("block orange, he has 9", REC)
    assert "talks about a hidden hand" in check("show me your hand red", REC)
    assert "repeat" in check("Wtf block orange they have 9", REC, seen=["wtf block orange they have 9"])
    assert "empty or too long" in check("block orange " * 10, REC)


def test_the_sampler_runs_on_a_short_game():
    import io
    import json
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "chat_data" / "sample_situations.py"
    spec = importlib.util.spec_from_file_location("sample_situations", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    play_and_sample = mod.play_and_sample
    buf = io.StringIO()
    n = play_and_sample(300956, 0, 20, 60, buf)
    recs = [json.loads(x) for x in buf.getvalue().splitlines()]
    assert n == len(recs) and all(r["speaker"] and r["board"] and "memory" in r for r in recs)


def test_fill_uses_true_facts_and_rewrites_may_not_add_any():
    from catan_rl.voice.chat_filter import check_rewrite
    from catan_rl.voice.fill import fill
    assert fill("leader_close", "wtf block {p} they have {vp}", REC) == "wtf block orange they have 9"
    assert fill("leader_close", "{p} has {devs} devs", REC) is None  # no true value: skipped, never invented
    base = "wtf block orange they have 9"
    assert check_rewrite("yo someone stop orange, theyre on 9", base, REC) == []
    assert "colour not in the base line" in check_rewrite("block red they have 9", base, REC)
    assert "number not in the base line" in check_rewrite("block orange they have 6", base, REC)
    assert "stretched letters" in check_rewrite("BLOCKKKKK orange 9", base, REC)


def test_hidden_points_never_claims_ten():
    from catan_rl.voice.fill import fill
    rec = dict(REC, facts=[{"kind": "hidden_points", "who": "ORANGE", "score": 3, "text": "",
                            "data": {"vp": 7, "devs": 4, "top": 11}}])
    assert fill("hidden_points", "{p} is on {vp}, could be {top}", rec) == "orange is on 7, could be 9"


def test_new_situations_fill_from_the_moves_and_the_winner():
    from catan_rl.voice.fill import fill
    rec = dict(REC, game=1, step=2, moves=["blue moved the robber onto the 8 (ore) and robbed white"],
               winner="ORANGE")
    a = fill("robbed_with_reason", "sorry {p}, i needed {res}", rec)
    assert a.startswith("sorry white, i needed ") and a == fill("robbed_with_reason", "sorry {p}, i needed {res}", rec)
    assert fill("lost", "gg {p}", rec) == "gg orange"
    assert fill("army_race", "{p} one knight", rec) is None  # no such fact here: skipped, never invented
