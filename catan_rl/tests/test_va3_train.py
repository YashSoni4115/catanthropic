"""VA3 overnight pieces (docs/voice.md Spec VA3): SFT data with the v3 student prompt, the held-out gates, Yash's G7
file, the student served with the recent chat, and the overnight script's seed guards. No model is loaded."""
from __future__ import annotations

import collections
import json
import os
import subprocess

import pytest

from catan_rl.tests.test_voice import ROOT, mk, play, profile
from catan_rl.voice import backends, templates, va3_train
from catan_rl.voice.backends import LLMBackend, Realized, TemplateBackend, prompt_version
from catan_rl.voice.profile import LINE_STREAM, VoiceProfile, voice_rng
from catan_rl.voice.rate import PROMPTED
from catan_rl.voice.templates import with_marker
from catan_rl.voice.teacher import prefix_for
from catan_rl.voice.template_pools import POOLS, WOW
from catan_rl.voice.validator import swear_level, validate


def _kept(uid, seed, typ="greeting", line="ok lets go", kept=True):
    return {"seed": seed, "n": uid, "uid": uid, "kept": kept, "line": line,
            "intent": mk(typ, {"subject": "me"}).to_dict(), "profile": profile("hype", "General American", "none").to_dict(),
            "chat": [{"color": "RED", "kind": "bot", "text": "gl all"}]}


def test_sft_data_keeps_kept_lines_with_the_v3_prompt_split_by_game(tmp_path):
    lines = [_kept(0, 300900), _kept(1, 300909, line="gl"), _kept(2, 300900, kept=False), _kept(0, 300900)]
    st = va3_train.sft_data(lines, str(tmp_path), seed_base=300900)  # labels: (seed - base) % 10 == 9 is valid
    train = [json.loads(x) for x in open(tmp_path / "train.jsonl")]
    valid = [json.loads(x) for x in open(tmp_path / "valid.jsonl")]
    assert st["duplicates_dropped"] == 1 and st["kept_in"] == 3 and (st["train"], st["valid"]) == (1, 1)
    assert valid[0]["seed"] == 300909 and "Recent chat:\nred: gl all" in train[0]["prompt"]
    assert train[0]["prompt"].endswith("Write one short line in this voice.") and train[0]["completion"] == "ok lets go"


def _student(seed, k, ok=True, line="ok lets go", lat=0.3, grounded=True, block=False):
    return {**_kept(k, seed, line=line), "ok": ok, "latency_s": lat, "grounded": grounded, "blocklist": block}


def test_gates_verdicts():
    student = [_student(g, k, line=f"line {g} {k} nice") for g in range(250) for k in range(8)]  # cluster labels
    games = [[{"text": f"w{g}a{i} w{g}b{i} w{g}c{i}", "src": "llm"} for i in range(20)] for g in range(50)]  # all distinct
    teacher = [f"teacher says {i} things now" for i in range(5000)]
    res = va3_train.gates(student, teacher, games)
    assert res["G1_G6"] == "PASS" and res["G4_variety"]["repeats"] == 0 and res["G5_latency"]["verdict"] == "PASS"
    assert va3_train._unmarked("dude lol ok mate") == "lol ok"
    same = [[{"text": "lol ok" + (" mate" if i < 3 else ""), "src": "llm"} for i in range(10)]]
    assert va3_train.gates(student, teacher, same)["G4_variety"]["distinct2_student"] == 0.1  # 0.154 if "mate" counted
    bad = [dict(r, ok=r["n"] != 0, line="wow ok. finally" if r["n"] == 1 else r["line"]) for r in student]
    rep = [g + [g[0]] for g in games]  # a repeated line in every game
    res = va3_train.gates(bad, teacher, rep)
    assert res["G1_validity"]["verdict"] == "FAIL" and res["G3_style"]["tone_tags"] == 250
    assert res["G3_style"]["verdict"] == "FAIL" and res["G4_variety"]["verdict"] == "FAIL" and res["G1_G6"] == "FAIL"


def test_would_be_fallback_rate_counts_what_serving_replaces():
    rows = [_student(300985, 0, line="lol ok"), _student(300985, 1, line="lol ok", lat=1.5),
            _student(300986, 2, line="hype: lol ok"), _student(300986, 3, line="lol ok deadpan")]  # 2 persona leaks
    res = va3_train.gates(rows, ["teacher says things"], [[{"text": "lol ok", "src": "llm"}]])
    assert res["would_be_fallback_rate_ungated"] == 0.75 and res["persona_leak_rate_ungated"] == 0.5


def test_as_served_checks_the_persona_before_the_regional_word():
    """Serving's order: a London bot's "lol ok deadpan" served as "lol ok deadpan mate" is still a leak."""
    p = profile("hype", "British (London)", "none")
    rows = [{**_kept(k, 300959, line="lol ok deadpan"), "profile": p.to_dict()} for k in range(200)]
    marked = [with_marker(r["line"], p, (300959, k, p.seat, 0)) for k, r in enumerate(rows)]
    assert any(m.endswith((" mate", " bruv")) for m in marked)  # the case is exercised
    assert all(validate(m, rows[0]["intent"], "none").ok for m in marked)  # only the persona check rejects them
    assert all(va3_train.as_served(r) is None for r in rows)
    ok = {**_kept(7, 300959, line="lol ok"), "profile": p.to_dict()}
    assert va3_train.as_served(ok) == with_marker("lol ok", p, (300959, 7, p.seat, 0))


def test_tone_tags():
    assert va3_train.tone_tag("finally") and va3_train.tone_tag("ok i built it. finally!")
    assert not va3_train.tone_tag("finally a win") and not va3_train.tone_tag("lol nice")


def _alpha(u: int) -> str:
    return "".join(chr(97 + int(d)) for d in str(u))  # a unique label without digits (numbers are fact claims)


def test_g7_file_is_blind_with_template_lines(tmp_path):
    types = ("greeting", "my_city", "drought", "lr_mine", "my_settlement", "your_city")  # all have bare-fact templates
    student = [{**_kept(u, 300985 + u // 8, types[u % len(types)], line=f"student line {_alpha(u)}"), "ok": u % 7 != 0,
                "type": types[u % len(types)]} for u in range(120)]
    for r in student:
        r["profile"]["seat"] = 1
    info = va3_train.g7_file(student, str(tmp_path))
    md, key = open(tmp_path / "g7_pairs.md").read(), json.load(open(tmp_path / "g7_key.json"))
    assert info["pairs"] == 30 and len(key["pairs"]) == 30 and key["pass_if_student_preferred_at_least"] == 18
    assert md.lower().count("student") == 30  # only the 30 synthetic student lines say it: nothing else leaks
    by = {r["uid"]: r for r in student}
    for p in key["pairs"]:
        r = by[p["uid"]]
        assert r["ok"]  # an invalid student line is never served, so never shown
        served = with_marker(r["line"], VoiceProfile.from_dict(r["profile"]), (r["seed"], r["n"], 1, 0))
        assert f"{p['student_line']}. {served}\n" in md  # as served: the template code's regional-word draw
    assert len({by[p["uid"]]["type"] for p in key["pairs"]}) == len(types)


class _CaptureGen:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, seed, max_tokens, deadline):
        self.prompts.append(prompt)
        return "lol ok"


def test_student_prompt_follows_the_adapter(tmp_path):
    it, p = mk("greeting", {"subject": "me"}), profile("hype", "General American", "none")
    chat = [{"color": "RED", "kind": "bot", "text": "gl all"}]
    v3 = tmp_path / "v3"
    v3.mkdir()
    (v3 / "voice_prompt.json").write_text(json.dumps({"prompt": "v3"}))
    assert prompt_version(str(v3)) == "v3" and prompt_version(str(tmp_path)) == "v1" and prompt_version(None) == "v1"
    for adapter, has_chat in ((str(v3), True), (str(tmp_path), False)):
        gen = _CaptureGen()
        r = LLMBackend(adapter, generator=gen).realize(it, p, (300959, 1, 1, 0), chat=chat)
        assert isinstance(r, Realized) and ("Recent chat:\nred: gl all" in gen.prompts[0]) == has_chat


class _ChatSpy(TemplateBackend):
    def __init__(self):
        self.seen = []

    def realize(self, intent, profile, seed_ints, accept=None, chat=None):
        self.seen.append(list(chat or []))
        return super().realize(intent, profile, seed_ints, accept)


def test_director_passes_the_last_six_bot_lines_never_the_humans_chat():
    """The student's context: the last 6 unprompted bot lines. The human's messages and the replies to them never
    reach it (no injection surface; the training games have no human chat either)."""
    spy = _ChatSpy()
    s = play(300959, ["L2"] * 3, backend=spy, chat_every=3)
    assert any(x["kind"] == "human" for x in s.voice.chat) and max(len(c) for c in spy.seen) == 6
    assert all(x in s.voice.chat and x["kind"] == "bot" and x.get("intent") not in PROMPTED for c in spy.seen for x in c)


def _llm(tmp_path, prompt):
    d = tmp_path / prompt
    d.mkdir(exist_ok=True)
    if prompt != "v1":
        (d / "voice_prompt.json").write_text(json.dumps({"prompt": prompt}))
    gen = _CaptureGen()
    return LLMBackend(str(d), generator=gen), gen


def test_v3_student_never_writes_replies_or_nudges(tmp_path):
    be, gen = _llm(tmp_path, "v3")
    p = profile("hype", "General American", "none")
    for typ, facts in (("reply", {"subject": "you"}), ("idle_nudge", {"subject": "you", "level": 1})):
        r = be.realize(mk(typ, facts, "you", message="hi" if typ == "reply" else None), p, (300959, 2, 1, 0))
        assert r is not None and r.source == "template" and not r.fallback
    assert gen.prompts == []
    assert be.realize(mk("greeting", {"subject": "me"}), p, (300959, 2, 1, 0)).source == "llm"


def test_v3_student_line_with_a_persona_label_falls_back(tmp_path):
    be, _ = _llm(tmp_path, "v3")
    be._gen = lambda prompt, seed, max_tokens, deadline: "hype: lol ok"  # passes the validator, not the persona check
    r = be.realize(mk("greeting", {"subject": "me"}), profile("hype", "General American", "none"), (300959, 3, 1, 0))
    assert r.source == "template" and r.fallback == "invalid"
    be._gen = lambda prompt, seed, max_tokens, deadline: "mild lol ok"  # its own swearing setting opens the line
    assert be.realize(mk("greeting", {"subject": "me"}), profile("hype", "General American", "mild"),
                      (300959, 3, 1, 0)).fallback == "invalid"
    assert be.realize(mk("greeting", {"subject": "me"}), profile("hype", "General American", "none"),
                      (300959, 4, 1, 0)).source == "llm"  # another setting's word is just a word


def test_v3_serving_checks_the_persona_before_the_regional_word(tmp_path):
    be, _ = _llm(tmp_path, "v3")
    be._gen = lambda prompt, seed, max_tokens, deadline: "lol ok deadpan"  # another tone's word closing the line
    it, p = mk("greeting", {"subject": "me"}), profile("hype", "British (London)", "none")
    assert any(with_marker("lol ok deadpan", p, (300959, k, 1, 0)).endswith((" mate", " bruv")) for k in range(200))
    assert all(be.realize(it, p, (300959, k, 1, 0)).fallback == "invalid" for k in range(200))


_AGAIN = {"subject": "you", "mover": "you", "victim": "me", "again": True}  # robbed twice in a row: escalation


@pytest.mark.parametrize("typ,facts,prof", [("robber_plea", {"subject": "me", "mover": "you"}, "mild"),  # {dmn}
                                            ("you_robbed_me", _AGAIN, "salty"),  # {wow}: strong
                                            ("win_other", {"subject": "Red", "winner": "Red", "close": True}, "none")])
def test_student_swearing_is_the_template_lines_own(typ, facts, prof):
    """PM 2026-12-11 16:55: a v3 student line carries the swearing the VA2 template line for the same intent, bot and
    line seed carries (its first option's entry decides), so the odds and escalation words are the templates'."""
    it, p = mk(typ, facts), profile("grumpy", "General American", prof)
    by_tid = {templates.tid(typ, e.text): e for e in POOLS[typ]}
    words = collections.Counter()
    for k in range(400):
        ints = (300959, k, 1, 0)
        w = templates.swear_flavour(it, p, ints)
        first = templates.options(it, p, voice_rng(LINE_STREAM, *ints))[0]
        e = by_tid[first.tid]
        if "{wow}" in e.text:
            assert w in WOW[("none", "mild", "salty").index(prof)] and w in first.text.lower()
        elif "{dmn}" in e.text and "damn" in first.text:
            assert w == "damn"
        else:
            assert w is None
        words[w] += 1
    assert sum(v for w, v in words.items() if w) > 0, words  # the case is exercised


def test_v3_serving_and_the_g7_file_add_the_same_swearing(tmp_path):
    be, _ = _llm(tmp_path, "v3")  # the fake student always says "lol ok"
    it, p = mk("you_robbed_me", _AGAIN), profile("grumpy", "British (London)", "salty")
    served = [be.realize(it, p, (300959, k, 1, 0)) for k in range(300)]
    rows = [{"seed": 300959, "n": k, "line": "lol ok", "intent": it.to_dict(), "profile": {**p.to_dict(), "seat": 1}}
            for k in range(300)]
    assert [r.text if r.source == "llm" else None for r in served] == [va3_train.as_served(r) for r in rows]
    assert any(swear_level(r.text) == 2 for r in served) and any(r.text == "lol ok" for r in served)


class _CleanStudent:
    """A fake v3 student that never swears and never repeats itself (so the director serves its lines)."""
    W = ("wild", "rough", "spicy", "sneaky", "bold", "quick", "weird", "solid", "shaky", "lucky", "sharp", "messy",
         "brave", "lazy", "fancy", "silly", "smooth", "tough", "calm", "loud")

    def __init__(self):
        self.n = 0

    def __call__(self, prompt, seed, max_tokens, deadline):
        self.n += 1
        return f"ok that was a {self.W[self.n % 20]} {self.W[self.n // 20 % 20]} {self.W[self.n // 400 % 20]} turn"


@pytest.fixture(scope="module")
def v3_games(tmp_path_factory):
    d = tmp_path_factory.mktemp("v3_adapter")
    (d / "voice_prompt.json").write_text(json.dumps({"prompt": "v3"}))
    be = LLMBackend(str(d), generator=_CleanStudent())
    return [play(seed, ["L2"] * 3, backend=be) for seed in range(300900, 300950)]  # the VA2 gate games


def test_served_swearing_on_v3_lines_in_50_games(v3_games):
    """PM 2026-12-11 16:55: the student writes clean lines and serving adds the profile's swearing, in the 50-game
    director simulation. The limits are VA4's since VA4 (swears <= 12%, strong <= 6%, strong only in heated moments;
    VA4 draws 30% salty bots, VA2 10%)."""
    chat = [x for s in v3_games for x in s.voice.chat if x["kind"] == "bot" and x.get("src") == "llm"]
    assert not [x["text"] for x in chat if swear_level(x["text"]) == 2 and not x.get("heated")]
    lines = [x["text"] for x in chat]
    lv = [swear_level(t) for t in lines]
    flavoured = [t for t in lines if any(w in t.lower() for w in {"damn"} | {w for ws in WOW for w in ws})]
    print(f"\nv3 served lines {len(lines)}: swears {sum(v >= 1 for v in lv) / len(lines):.3f}, strong "
          f"{sum(v == 2 for v in lv) / len(lines):.3f}, with the template swearing or escalation word {len(flavoured)}")
    assert len(lines) >= 500 and flavoured
    assert sum(v >= 1 for v in lv) / len(lines) <= 0.12 and sum(v == 2 for v in lv) / len(lines) <= 0.06


def test_v3_student_lines_get_the_template_regional_word_draw(tmp_path):
    it = mk("greeting", {"subject": "me"})
    p = profile("hype", "British (London)", "none")
    v3, _ = _llm(tmp_path, "v3")
    v1, _ = _llm(tmp_path, "v1")
    served = [v3.realize(it, p, (300959, k, 1, 0)).text for k in range(400)]
    assert served == [with_marker("lol ok", p, (300959, k, 1, 0)) for k in range(400)]
    rate = sum(x != "lol ok" for x in served) / len(served)
    assert 0.04 <= rate <= 0.13 and {x for x in served if x != "lol ok"} <= {"lol ok mate", "mate lol ok", "lol ok bruv"}
    assert all(v1.realize(it, p, (300959, k, 1, 0)).text == "lol ok" for k in range(50))  # VA1 adapters: as before


def test_prompt_version_rejects_bad_tags_and_serving_falls_back_to_templates(tmp_path, monkeypatch):
    pytest.importorskip("mlx_lm")  # without MLX, get_backend serves templates before it reads the tag
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "adapters.safetensors").write_bytes(b"")
    for text in ("{not json", json.dumps({"prompt": "v9"}), json.dumps(["v3"])):
        (bad / "voice_prompt.json").write_text(text)
        with pytest.raises(ValueError):
            prompt_version(str(bad))
    monkeypatch.setenv("CATAN_VOICE", "llm")
    monkeypatch.setenv("CATAN_VOICE_ADAPTER", str(bad))
    assert isinstance(backends.get_backend(), TemplateBackend)


def test_teacher_shares_a_prefix_only_over_plain_kv_caches():
    pytest.importorskip("mlx.core")
    from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
    a, b = [1, 2, 3, 4, 9, 9], [1, 2, 3, 4, 7]
    assert prefix_for([KVCache(), KVCache()], a, b) == [1, 2, 3]  # one token of margin
    assert prefix_for([KVCache(), RotatingKVCache(max_size=8)], a, b) == []  # gemma 3's sliding-window layers
    assert prefix_for([ArraysCache(size=2), KVCache()], a, b) == []  # Qwen3.5's linear-attention layers


VA1_LOG = ("Starting training..., iters: 1425\n"
           "  \x1b[38;5;244m   1\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m4.178\x1b[0m    \x1b[38;5;244m23.79s\x1b[0m\n"
           "  \x1b[38;5;244m 200\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m1.977\x1b[0m    \x1b[38;5;244m20.87s\x1b[0m\n"
           "  \x1b[38;5;244m 400\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m1.758\x1b[0m    \x1b[38;5;244m21.18s\x1b[0m\n"
           "  \x1b[38;5;244m 600\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m1.654\x1b[0m    \x1b[38;5;244m20.90s\x1b[0m\n"
           "  \x1b[38;5;244m 800\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m1.600\x1b[0m    \x1b[38;5;244m21.76s\x1b[0m\n"
           "  \x1b[38;5;244m1000\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m1.628\x1b[0m    \x1b[38;5;244m20.36s\x1b[0m\n")


def test_validation_losses_parse_from_the_real_mlx_lm_log():
    """mlx_lm 0.32 colours its table rows (lines copied from runs/VA1/overnight/train.log); the old "Iter N: Val loss"
    format still parses. VA1's regex matched neither and silently took the last adapter."""
    assert va3_train.parse_val_losses(VA1_LOG) == {1: 4.178, 200: 1.977, 400: 1.758, 600: 1.654, 800: 1.6, 1000: 1.628}
    assert va3_train.parse_val_losses("Iter 50: Val loss 2.500, Val took 3s") == {50: 2.5}


def test_pick_adapter_by_validation_loss(tmp_path):
    src = tmp_path / "adapter"
    src.mkdir()
    for name in ("0000200_adapters.safetensors", "0000800_adapters.safetensors", "adapters.safetensors",
                 "adapter_config.json"):
        (src / name).write_text(name)
    log = tmp_path / "train.log"
    log.write_text(VA1_LOG)
    sel = va3_train.pick_adapter(str(log), str(src), str(tmp_path / "best"), iters=1425)
    assert sel["chosen_iter"] == 800 and (tmp_path / "best" / "adapters.safetensors").read_text() == "0000800_adapters.safetensors"
    assert json.load(open(tmp_path / "best" / "voice_prompt.json")) == {"prompt": "v3"}
    log.write_text("no validation lines here\n")
    with pytest.raises(SystemExit):
        va3_train.pick_adapter(str(log), str(src), str(tmp_path / "best2"), iters=1425)
    assert va3_train.pick_adapter(str(log), str(src), str(tmp_path / "best3"), iters=1425, smoke=True)["chosen_iter"] == 1425


@pytest.mark.parametrize("env,ok", [
    ({"TEACHER": "qwen25_7b"}, True),  # the defaults
    ({"TEACHER": "qwen25_7b", "DATA_GAMES": "901"}, False),  # would reach the pre-gate seeds 523900+
    ({"TEACHER": "qwen25_7b", "HELD_SEED_BASE": "524250"}, False),  # the first attempt is judged on 524000-524249 only
    ({"TEACHER": "qwen25_7b", "G4_GAMES": "10"}, False),
    ({"TEACHER": "qwen25_7b", "SMOKE": "1", "DATA_GAMES": "20", "HELD_SEED_BASE": "523880", "HELD_GAMES": "10",
      "G4_GAMES": "2"}, True),
    ({"TEACHER": "qwen25_7b", "SMOKE": "1", "DATA_GAMES": "20", "HELD_SEED_BASE": "524000", "HELD_GAMES": "10",
      "G4_GAMES": "2"}, False),  # a smoke stand-in on held-out seeds
])
def test_va3_overnight_seed_guards(env, ok, tmp_path):
    r = subprocess.run(["bash", str(ROOT / "scripts" / "va3_overnight.sh")], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "OUT": str(tmp_path / "out"), "GUARDS_ONLY": "1", **env})
    expected = (0, "seed guards ok") if ok else (2, "seed guard:")
    assert r.returncode == expected[0] and expected[1] in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[-300:])
