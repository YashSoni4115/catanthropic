"""VA3 pipeline (docs/voice.md "VA3 pre-gate"): intent games with chat context, prompt v3, the sequential best of 3
with the overlap check, the pre-gate scores and the blind A/B file. No model is loaded (fake generators)."""
from __future__ import annotations

import collections
import json
import os
import subprocess

import pytest

from catan_rl.tests.test_voice import ROOT, mk, profile
from catan_rl.voice import va3
from catan_rl.voice.prompts import EVENTS, STUDENT_INSTRUCTION, TEACHER_SYSTEM_V3, student_prompt_v3, teacher_user_v3
from catan_rl.voice.teacher import Teacher
from catan_rl.voice.validator import swear_level


@pytest.mark.parametrize("line,tone,prof,leak", [
    ("grumpy orange: at least i traded", "grumpy", "none", True), ("grumpy: ugh", "grumpy", "none", True),
    ("grumpier tone: u know", "cocky", "none", True), ("ok nice. deadpan", "deadpan", "none", True),
    # the 4 kept smoke lines the first check missed: another tone's word, or a variant, opening or closing the line
    ("i'm cruisin' for another army now. deadpan", "cocky", "none", True),
    ("sarcasm yep, because having a knight is such a boost. let's make blue happy.", "sarcastic", "none", True),
    ("sarcasm yea, i just hemorrhaged resources to build your stupid road deadpan", "sarcastic", "none", True),
    ("sarcasm u had to go for the longest road tho, congrats.", "sarcastic", "none", True),
    ("so hyped rn", "hype", "none", True), ("not even sarcastically, gg", "sarcastic", "none", True),
    # PM 2026-12-11 16:15: the bot's own swearing setting as the first word (kept pre-gate attempt-1 lines)
    ("mild damn, orange really had to do that.", "sarcastic", "mild", True),
    ("salty nah, keeps it level.", "deadpan", "salty", True),
    ("dont be salty red", "grumpy", "salty", False), ("salty much, blue?", "hype", "mild", False),
    ("none of that matters", "deadpan", "none", False),
    ("why so grumpy red", "cocky", "none", False), ("that was a cocky move blue", "grumpy", "none", False),
    ("lol nice roll", "hype", "none", False)])
def test_persona_leak(line, tone, prof, leak):
    """Seen in the VA3 smoke and pre-gate: the teacher wrote its persona as a label or a word; such lines are never
    kept. Another tone's word mid-line, or another setting's, is natural table talk."""
    assert va3.persona_leak(line, tone, prof) is leak


def test_overlap_check_sentences_and_3grams():
    ov = va3.Overlap()
    assert ov.check("lol nice") == (False, 0.0)
    ov.add("ok thats war")
    assert ov.check("Ok, thats war!")[0]  # the same sentence after normalization
    rep, share = ov.check("wow ok thats war for real")  # 1 of 4 3-grams seen
    assert not rep and share == 0.25
    ov.add("red robbed me again")  # "red" at either end is a vocative: the sentence is "robbed me again"
    rep, share = ov.check("red robbed me again lol")  # 1 of 2 3-grams seen: not under 0.5
    assert not rep and share == 0.5
    assert ov.check("bro")[0] and ov.check("yo guys")[0]  # nothing left after vocatives: the memory would refuse it
    ov.add("lol ok nice one")
    rep, share = ov.check("lol. ok. nice one")  # 3-grams run across sentences: the whole line repeats
    assert not rep and share == 1.0


class FakeGen:
    """Scripted outputs per intent (the last one repeats); counts the calls."""

    def __init__(self, script):
        self.script, self.calls = script, collections.Counter()

    def __call__(self, rows, seed):
        out = []
        for r in rows:
            k = self.calls[r["uid"]]
            self.calls[r["uid"]] += 1
            out.append(self.script[r["uid"]][min(k, len(self.script[r["uid"]]) - 1)])
        return out


def _row(uid, typ, seed=300985):
    return {"seed": seed, "n": uid, "uid": uid, "intent": mk(typ, {"subject": "me"}).to_dict(),
            "profile": profile("hype", "General American", "none").to_dict(), "chat": []}


def test_best_of_three_is_sequential_and_checks_overlap_per_type(tmp_path):
    rows = [_row(0, "greeting"), _row(1, "greeting"), _row(2, "my_city"), _row(3, "greeting"), _row(4, "greeting"),
            _row(5, "my_city"), _row(6, "my_city"),
            {**_row(7, "my_city"), "profile": profile("hype", "General American", "mild").to_dict()}]
    gen = FakeGen({0: ["As an AI, I can't do that.", "good luck everyone, have fun"],  # a refusal, then kept
                   1: ["ok lets go"], 2: ["ok lets go"],  # the same line for another type is fine
                   3: ["wow ok lets go for real"],  # a quarter of its 3-grams seen: kept
                   4: ["ok lets go"],  # a repeat on every try: no kept line
                   5: ["fine.", "ok nice mate", "nice city lol"],  # a tone tag, a regional word, then kept
                   6: ["hype: wow look at that", "solid build ngl"],  # the persona as a label, then kept
                   7: ["damn what a build", "what a build ngl"]})  # v3.2: a swear (valid for a mild bot), then kept
    st = va3.best_of(gen, rows, str(tmp_path / "lines.jsonl"), batch=16, model="fake")
    out = {r["uid"]: r for r in map(json.loads, open(tmp_path / "lines.jsonl"))}
    assert {u: (r["kept"], r["tries"], r["first_ok"]) for u, r in out.items()} == {
        0: (True, 2, False), 1: (True, 1, True), 2: (True, 1, True), 3: (True, 1, True), 4: (False, 3, True),
        5: (True, 3, True), 6: (True, 2, True), 7: (True, 2, True)}
    assert out[0]["line"] == "good luck everyone, have fun" and out[0]["attempts"][0]["refusal"]
    assert out[4]["ok"] and out[4]["attempts"][-1]["repeat"] and out[4]["line"] == "ok lets go"  # scored: last try
    assert [(a["tag"], a["marker"]) for a in out[5]["attempts"]] == [(True, False), (False, True), (False, False)]
    assert [a["persona"] for a in out[6]["attempts"]] == [True, False]
    assert [(a["ok"], a["swear"]) for a in out[7]["attempts"]] == [(True, True), (True, False)]
    assert gen.calls == {0: 2, 1: 1, 2: 1, 3: 1, 4: 3, 5: 3, 6: 2, 7: 2}  # nothing is generated after a line is kept
    assert st["kept"] == 7 and st["intents"] == 8 and st["first_try_ok"] == 7 / 8
    assert st["by_type"]["greeting"] == {"intents": 4, "kept": 3, "keep_rate": 0.75, "tries_per_kept": 1.33}


def test_best_of_stops_a_slow_teacher_at_the_first_check_after_40_lines(tmp_path):
    rows = [_row(u, "greeting") for u in range(80)]
    gen = FakeGen({u: [f"gl all {_alpha(u)}"] for u in range(80)})  # all kept, one per intent
    t = iter(range(0, 10_000, 20))  # 20 s per clock read: 16 kept lines per 20 s chunk
    st = va3.best_of(gen, rows, str(tmp_path / "a.jsonl"), batch=16, stop_below=0.3, clock=lambda: next(t))
    assert not st["stopped_slow"] and st["intents"] == 80  # 48 kept by 60 s: 0.8 lines/s at the check
    t = iter(range(0, 100_000, 100))  # 100 s per chunk: 48 kept lines in 300 s is 0.16 lines/s
    st = va3.best_of(gen, rows, str(tmp_path / "b.jsonl"), batch=16, stop_below=0.3, clock=lambda: next(t))
    assert st["stopped_slow"] and st["intents"] == 48 and len(open(tmp_path / "b.jsonl").readlines()) == 48


def _alpha(u):
    return "".join(chr(97 + int(d)) for d in str(u))  # unique words without digits (numbers are fact claims)


def _scored(seed, k, ok=True, line="ok nice", kept=True, first_ok=True, tries=1, refusal=False, first_refusal=False,
            first_tag=False, first_marker=False, first_persona=False, first_swear=False):
    return {"seed": seed, "n": k, "ok": ok, "line": line, "kept": kept, "first_ok": first_ok, "tries": tries,
            "refusal": refusal, "reasons": [] if ok else ["format:too_long"],
            "attempts": [{"refusal": first_refusal, "tag": first_tag, "marker": first_marker, "persona": first_persona,
                          "swear": first_swear}]}


def test_pregate_scores_and_gates():
    rows = [_scored(300900 + g, k, ok=(g * 4 + k) % 10 != 0, kept=(g * 4 + k) % 20 != 0, first_ok=(g * 4 + k) % 4 != 0,
                    tries=1 + (k == 3), line="ok nice mate" if (g * 4 + k) % 25 == 0 else "ok nice",
                    first_refusal=k == 0 and g < 5, first_tag=k == 1 and g < 10, first_marker=k == 2 and g < 2,
                    first_persona=k == 3 and g < 4, first_swear=k == 0 and g >= 45)
            for g in range(50) for k in range(4)]
    res = va3.pregate(rows, seconds=500.0)
    assert res["design_ok"] and res["lines"] == 200 and res["games"] == 50 and res["max_lines_per_game"] == 4
    assert res["pass_rate"] == 0.9 and res["pass_rate_ci95"][0] < 0.9 < res["pass_rate_ci95"][1]
    assert res["single_sample_pass_rate"] == 0.75 and res["keep_rate"] == 0.95 and res["marker_rate"] == 0.04
    assert res["kept_per_s"] == 190 / 500 and res["QUALIFIES"] and res["first_try_refusal_rate"] == 0.025
    assert res["first_try_tag_rate"] == 0.05 and res["first_try_marker_rate"] == 0.01
    assert res["first_try_persona_rate"] == 0.02 and res["first_try_swear_rate"] == 0.025
    assert res["tries_histogram"] == {"1": sum(1 for r in rows if r["kept"] and r["tries"] == 1),
                                      "2": sum(1 for r in rows if r["kept"] and r["tries"] == 2), "3": 0}
    slow = va3.pregate(rows, seconds=1000.0)
    assert not slow["gates"]["kept_per_s"] and not slow["QUALIFIES"]
    assert not va3.pregate(rows[:196], seconds=10.0)["design_ok"]  # 49 games


def _cand(tag, n=60, types=("greeting", "my_city", "drought", "lr_mine", "exchange", "blocked")):
    return [{**_row(u, types[u % len(types)]), "kept": True, "line": f"line {u} take {tag}"} for u in range(n)]


@pytest.mark.parametrize("names", [("qwen25_7b", "gemma3_12b"), ("qwen25_7b", "qwen35_9b", "gemma3_12b")])
def test_blind_ab_file(tmp_path, names):
    lines = {m: _cand(i) for i, m in enumerate(names)}
    lines[names[0]][5]["kept"] = False  # an intent one candidate did not keep never appears in its pairs
    info = va3.build_ab(lines, str(tmp_path))
    md = open(tmp_path / "ab_pairs.md").read()
    key = json.load(open(tmp_path / "ab_key.json"))
    assert info["pairs"] == 20 and len(key["pairs"]) == 20
    assert not any(m in md for m in list(names) + list(va3.MODELS.values()))
    assert [p[2] for p in info["pairings"]] == ([20] if len(names) == 2 else [7, 7, 6])
    uids = [p["uid"] for p in key["pairs"]]
    assert len(set(uids)) == 20
    assert not any(p["uid"] == 5 and names[0] in (p["line_1"], p["line_2"]) for p in key["pairs"])
    by = {m: {r["uid"]: r["line"] for r in lines[m]} for m in names}
    for p in key["pairs"]:  # the key matches the file, and both lines are for the same intent
        assert p["line_1"] != p["line_2"]
        assert f"1. {by[p['line_1']][p['uid']]}\n2. {by[p['line_2']][p['uid']]}\n" in md
    assert len({lines[names[0]][u]["intent"]["type"] for u in uids}) == 6  # every type used


def test_blind_ab_spreads_intent_types_across_pairings(tmp_path, monkeypatch):
    """With three qualifiers, a type one pairing used is not reused while unused types last: five types have one
    intent each, which random picks would almost surely miss."""
    types = [f"t{u % 7}" for u in range(67)] + [f"t{k}" for k in range(7, 12)]
    for t in set(types):
        monkeypatch.setitem(va3.EVENTS, t, "an event")
    lines = {m: [{**r, "intent": {**r["intent"], "type": types[r["uid"]]}} for r in _cand(i, n=72)]
             for i, m in enumerate(("qwen25_7b", "qwen35_9b", "gemma3_12b"))}
    va3.build_ab(lines, str(tmp_path))
    pairs = json.load(open(tmp_path / "ab_key.json"))["pairs"]
    assert len({types[p["uid"]] for p in pairs}) == 12  # 7 types in the first pairing, the other 5 in the second


@pytest.mark.parametrize("env,ok", [({}, True), ({"SEED_BASE": "524500"}, False), ({"GAMES": "101"}, False),
                                    ({"SEED_BASE": "524650", "GAMES": "50"}, True)])  # attempts 1-2 ranges are spent
def test_va3_pregate_seed_guard(env, ok, tmp_path):
    r = subprocess.run(["bash", str(ROOT / "scripts" / "va3_pregate.sh")], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "OUT": str(tmp_path / "out"), "GUARDS_ONLY": "1", **env})
    expected = (0, "seed guards ok") if ok else (2, "seed guard:")
    assert r.returncode == expected[0] and expected[1] in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[-300:])


def test_prompt_v3_names_the_chat_from_the_speakers_side():
    it = mk("exchange", {"subject": "Red", "to": "Red", "trigger": "robbery", "role": "robber", "step": 2,
                         "mover": "me", "victim": "Red"}, "Red").to_dict()
    chat = [{"color": "ORANGE", "kind": "human", "text": "lol"}, {"color": "RED", "kind": "bot", "text": "ugh not again"},
            {"color": "BLUE", "kind": "bot", "text": "sorry"}]
    u = teacher_user_v3(it, profile("cocky", "New York", "mild").to_dict(), chat)
    assert "You are blue and your mood is cocky. You never swear." in u
    for prof in ("none", "mild", "salty"):  # v3.2: every bot writes clean lines; serving adds the profile's swearing
        p = teacher_user_v3(it, profile("cocky", "New York", prof).to_dict(), chat)
        assert "You never swear." in p and swear_level(p) == 0 and "salty" not in p and "mild" not in p
    assert swear_level(TEACHER_SYSTEM_V3) == 0 and not any(swear_level(v) for v in EVENTS.values())  # names none
    assert "Recent chat:\nyou: lol\nred: ugh not again\nme: sorry" in u
    assert "New York" not in u and "never mate" in TEACHER_SYSTEM_V3
    st = student_prompt_v3(it, profile("cocky", "New York", "mild").to_dict(), chat)
    assert st.rsplit("\n", 1)[0] == u.rsplit("\n", 1)[0] and st.endswith(STUDENT_INSTRUCTION)  # same situation


class _Tok:
    def apply_chat_template(self, msgs, add_generation_prompt=True, **kw):
        self.msgs, self.kw = msgs, kw
        return [1, 2, 3]


def test_teacher_v3_turns_thinking_off_and_va1_does_not():
    t3 = va3.TeacherV3.__new__(va3.TeacherV3)
    t3.tok, t3.system = _Tok(), TEACHER_SYSTEM_V3
    row = {**_row(0, "greeting"), "chat": [{"color": "RED", "kind": "bot", "text": "hi"}]}
    t3._row_ids(row)
    assert t3.tok.kw == {"enable_thinking": False} and "Recent chat:" in t3.tok.msgs[1]["content"]
    t1 = Teacher.__new__(Teacher)
    t1.tok, t1.system = _Tok(), "sys"
    t1._row_ids(row)
    assert t1.tok.kw == {} and "Recent chat:" not in t1.tok.msgs[1]["content"]


@pytest.fixture
def torch_threads():
    import torch
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)  # play_game sets 1 thread for its worker processes


def test_intent_game_records_public_chat_context(torch_threads):
    a = va3.play_game((300959, ("L2", "L2", "L2")))
    rows = a["rows"]
    assert rows and not any(r["intent"]["type"] in va3.SKIP_TYPES for r in rows)
    assert all(len(r["chat"]) <= va3.CONTEXT and all(set(x) == {"color", "kind", "text"} for x in r["chat"]) for r in rows)
    types = {r["intent"]["type"] for r in rows}
    assert {"greeting", "exchange"} <= types and any(r["said"] for r in rows) and any(not r["said"] for r in rows)
    for r in rows:
        if r["intent"]["type"] == "exchange" and r["intent"]["facts"]["step"] == 2:
            assert any(x["color"].lower() == r["intent"]["facts"]["to"].lower() for x in r["chat"])
    assert json.dumps(va3.play_game((300959, ("L2", "L2", "L2")))) == json.dumps(a)  # deterministic
