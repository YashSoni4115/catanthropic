"""Spec VA8 tests: real voices with a local TTS model (catan_rl/voice/tts.py and the tts endpoint in catan_rl/web/app.py).

No test loads a model in the test process: the service runs on a fake engine (a tone as long as Kokoro would take),
and the web app gets it through ``create_app(tts=...)`` (the server's ``main`` is the only place that starts the real
one). The phase 1b sidecar tests run the fake engine in a sidecar process; one starts the real Kokoro MLX sidecar from
a clean subprocess when its weights are cached here. Seeds (docs/baselines.md): VA8 test-only 301600-301699: API games
301600-301607, sidecar games 301608-301609 and 301621, no-regress 301610-301617, the spoken-text game 301620, hash
seeds 301630-301633. The 10,000-game voice draw uses test-only voice streams 95 (profiles) and 96 (voices),
no game seeds.
"""
from __future__ import annotations

import collections
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from catan_rl.tests.test_voice import play
from catan_rl.voice import tts
from catan_rl.voice.backends import TemplateBackend
from catan_rl.voice.profile import FAMILY, draw_game_profiles, game_profiles, voice_rng
from catan_rl.web import session as web_session
from catan_rl.web.app import create_app

ROOT = Path(__file__).resolve().parents[2]
WR = ["weighted_random"] * 3
L2 = ["L2"] * 3


class Recording(tts.FakeEngine):
    """The fake engine, recording what it was asked to say (and optionally slow or failing)."""

    def __init__(self, delay_s: float = 0.0, fail: bool = False):
        super().__init__(delay_s)
        self.calls = []
        self.fail = fail

    def synth(self, text, voice):
        self.calls.append((text, voice))
        if self.fail:
            raise RuntimeError("synthesis failed")
        return super().synth(text, voice)


class Broken(tts.Engine):
    name = "broken"

    def load(self):
        raise RuntimeError("no model here")


def service(tmp_path: Path, engine=None, wait_s: float = 5.0) -> tts.TTSService:
    svc = tts.TTSService(engine if engine is not None else Recording(), tmp_path / "tts_cache").start()
    end = time.monotonic() + wait_s
    while not svc.ready.is_set() and svc.error is None and time.monotonic() < end:
        time.sleep(0.005)
    return svc


def drained(svc: tts.TTSService, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        with svc._cv:
            if not svc._jobs and not svc._urgent and not svc._queue:
                return
        time.sleep(0.01)
    raise AssertionError("the TTS queue did not drain")


def client(tmp_path: Path, svc):
    return create_app(tmp_path / "store", tmp_path / "nodist", tts=svc).test_client()


def bot_lines(state):
    return [x for x in state["chat"] if x["kind"] == "bot"]


def advance(c, g):
    """One move through the API: an AI step, your first legal action, or a no to an offer."""
    gid, v = g["id"], g["version"]
    if g["awaiting"] == "ai":
        return c.post(f"/api/games/{gid}/step", json={"version": v, "n": 1}).get_json()
    if g["legal"]:
        return c.post(f"/api/games/{gid}/action", json={"version": v, "index": g["legal"][0]["index"]}).get_json()
    kind = "reject" if g["trade"]["stage"] == "responding" else "cancel"
    return c.post(f"/api/games/{gid}/trade", json={"version": v, "kind": kind}).get_json()


# ---------------------------------------------------------------- speech text (a fixed, tested table)
EXPECTED_SPEECH = {  # what each texting form must sound like (literal: the table must match it)
    'u': 'you', 'ur': 'your', 'urself': 'yourself', 'r': 'are', 'yall': "y'all", 'im': "I'm", 'ive': "I've",
    'ill': "I'll", 'id': "I'd", 'ull': "you'll", 'youre': "you're", 'youll': "you'll", 'youve': "you've",
    'dont': "don't", 'doesnt': "doesn't", 'didnt': "didn't", 'cant': "can't", 'wont': "won't", 'isnt': "isn't",
    'wasnt': "wasn't", 'arent': "aren't", 'werent': "weren't", 'aint': "ain't", 'havent': "haven't",
    'hasnt': "hasn't", 'shouldnt': "shouldn't", 'couldnt': "couldn't", 'wouldnt': "wouldn't", 'thats': "that's",
    'whats': "what's", 'whos': "who's", 'theres': "there's", 'heres': "here's", 'hes': "he's", 'shes': "she's",
    'theyre': "they're", 'whyd': "why'd", 'whatd': 'what did', "what'd": 'what did', 'hows': "how's",
    'wheres': "where's", 'rn': 'right now', 'ngl': 'not gonna lie', 'tbh': 'to be honest', 'idk': "I don't know",
    'imo': 'in my opinion', 'fr': 'for real', 'btw': 'by the way', 'jk': 'just kidding', 'np': 'no problem',
    'pls': 'please', 'plz': 'please', 'ty': 'thanks', 'thx': 'thanks', 'nvm': 'never mind', 'omg': 'oh my god',
    'smh': 'shaking my head', 'tho': 'though', 'cuz': 'because', 'bc': 'because', 'ofc': 'of course',
    'cmon': 'come on', 'ight': 'alright', 'ez': 'easy', 'gl': 'good luck', 'glhf': 'good luck, have fun',
    'gg': 'good game', 'ggs': 'good games', 'wp': 'well played', 'lol': 'haha', 'lmao': 'haha', 'lmfao': 'haha',
    'rofl': 'haha', 'heyy': 'hey', 'hii': 'hi', 'hm': 'hmm', 'targetted': 'targeted', 'targetting': 'targeting',
}


def test_speech_table_is_the_expected_one():
    assert tts.SPEECH_TABLE == EXPECTED_SPEECH


@pytest.mark.parametrize("word,spoken", sorted(EXPECTED_SPEECH.items()))
def test_speech_table_entry(word, spoken):
    assert tts.speakable(word) == spoken
    assert tts.speakable(f"ok {word} then") == f"ok {spoken} then"
    assert tts.speakable(f"{word.capitalize()}, red") == f"{spoken}, red"


def test_speech_rules_stretch_caps_and_words_left_alone():
    s = tts.speakable
    assert s("lets gooo") == "lets go"
    assert s("nooo i was so close") == "no I was so close"
    assert s("hellooo???") == "hello???"
    assert s("heyyy") == "hey"
    # a stretch keeps two letters when that makes a word ("goood" is "good", not "god")
    assert s("goood roll, coool, sheeesh, woooood for sheeeep") == "good roll, cool, sheesh, wood for sheep"
    assert s("loool, yesss, brooo, pleeease") == "haha, yes, bro, please"
    assert s("TARGET RED RN") == "target red right now!"  # a shouted line: words, not letters, and an exclamation
    assert s("BRO LOOK AT GREEN HES AT 9.") == "bro look at green he's at 9!"
    assert s("GG") == "good game"  # two letters is not a shouted line
    # real words a texting form collides with stay, and swears are never expanded
    same = "its not me, lets go, we were close, well ok, what the hell, wtf red, lucky af, we love 6s"
    assert s(same) == same
    assert s("  put it on red   hes cooking ") == "put it on red he's cooking"
    assert s("") == ""


def test_spoken_text_is_a_function_of_the_served_text_only(tmp_path):
    """The speech text takes the line's text and nothing else, and in a live game every bot line reaches the engine as
    exactly speakable(its text), in its bot's game voice (the endpoint test below covers what can be requested)."""
    assert list(inspect.signature(tts.speakable).parameters) == ["text"]
    rec = Recording()
    svc = service(tmp_path, rec)
    s = play(301620, L2, backend=TemplateBackend(), hook=lambda g: svc.attach(g, new=True))
    drained(svc)
    voices = tts.game_voices(s.seed, s.voice.profiles)
    want = collections.Counter((tts.speakable(x["text"]), voices[x["color"]]) for x in s.voice.chat if x["kind"] == "bot")
    assert sum(want.values()) >= 10
    assert collections.Counter(rec.calls) == want


# ---------------------------------------------------------------- voices
def test_voices_gate_10000_games():
    """Gate: over 10,000 games the gender split is 50% +-2, the voice family matches the accent family 100%, and every
    game has 3 different voices (no two bots share even a blend component)."""
    female = bots = 0
    for g in range(10_000):
        profs = {str(s): p for s, p in draw_game_profiles(lambda k, g=g: voice_rng(95, g, k), [0, 1, 3]).items()}
        v = tts.assign_voices(voice_rng(96, g), profs)
        assert len({x.mix for x in v.values()}) == 3
        names = [n for x in v.values() for n in x.names]
        assert len(names) == len(set(names))
        for c, x in v.items():
            p = profs[c]
            assert x.family == FAMILY[p.accent_label] == p.family and x.gender == p.gender
            assert set(x.names) <= set(tts.VOICE_POOL[(p.family, p.gender)])
            assert all(n[0] == x.lang and n[1] == p.gender[0] for n in x.names)  # af_ / am_ / bf_ / bm_
            assert abs(sum(w for _, w in x.parts) - 1.0) < 1e-9
            female += p.gender == "female"
            bots += 1
    assert abs(female / bots - 0.5) <= 0.02


def test_a_saved_game_with_three_bots_in_one_group_still_gets_three_voices():
    """VA0 drew each bot alone, so a game saved then can have 3 British women (2 voices): the extra bot gets a blend."""
    base = game_profiles(301606, [1, 2, 3])
    for fam, gender in (("UK", "female"), ("UK", "male"), ("US", "male")):
        profs = {c: replace(base[k], family=fam, gender=gender, accent_label="British (London)" if fam == "UK"
                            else "General American") for c, k in (("RED", 1), ("BLUE", 2), ("ORANGE", 3))}
        for g in range(50):
            v = tts.assign_voices(voice_rng(96, g), profs)
            assert len({x.mix for x in v.values()}) == 3
            assert all(set(x.names) <= set(tts.VOICE_POOL[(fam, gender)]) for x in v.values())


def test_speed_follows_the_coarse_rate():
    p = game_profiles(301630, [1, 2, 3])[1]
    speeds = [tts.speed_for(replace(p, rate=r)) for r in np.arange(0.75, 1.3001, 0.01)]
    assert min(speeds) == tts.SPEED_MIN and max(speeds) == tts.SPEED_MAX
    assert speeds == sorted(speeds)
    # only the 0.05 step the browser already gets counts, so the pace adds nothing about the voice RNG
    assert tts.speed_for(replace(p, rate=0.991)) == tts.speed_for(replace(p, rate=1.012)) == 1.0


def test_speech_and_voices_identical_across_hash_seeds():
    code = ("from catan_rl.voice import tts; from catan_rl.voice.profile import game_profiles\n"
            "for seed in range(301630, 301634):\n"
            "    ps = game_profiles(seed, [0, 1, 2])\n"
            "    print(sorted((c, v.key) for c, v in tts.game_voices(seed, {str(k): p for k, p in ps.items()}).items()))\n"
            "print(tts.speakable('TARGET RED RN, ur cooked ngl lol'))\n")
    outs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": h}).stdout for h in ("1", "2")]
    assert outs[0] == outs[1] and outs[0].count("\n") == 5


# ---------------------------------------------------------------- audio
def test_finish_trims_normalizes_and_never_clips():
    sr, t = tts.SAMPLE_RATE, np.arange(tts.SAMPLE_RATE) / tts.SAMPLE_RATE
    gap = np.zeros(sr // 2, np.float32)
    for amp in (0.999, 0.01):
        x = tts.finish(np.concatenate([gap, amp * np.sin(2 * np.pi * 200 * t) * np.abs(np.sin(3 * np.pi * t)), gap]))
        r = tts.audio_report(x, sr)
        assert r["clipped"] == 0 and r["peak"] <= tts.PEAK + 1e-3
        assert abs(r["rms_dbfs"] - 20 * np.log10(tts.TARGET_RMS)) < 1.0
        assert len(x) < sr + 2 * int(sr * tts.PAD_S) + sr // 25  # the half-second silences are trimmed to the pad


# ---------------------------------------------------------------- serving
def test_endpoint_serves_audio_only_for_bot_lines_in_that_games_chat(tmp_path, monkeypatch):
    monkeypatch.setattr(web_session, "CHAT_MIN_INTERVAL_S", 0.0)
    rec = Recording()
    c = client(tmp_path, service(tmp_path, rec))
    a = c.post("/api/games", json={"seed": 301600, "human_seat": 0, "opponents": WR}).get_json()
    greet = bot_lines(a)
    assert greet
    r = c.get(f"/api/games/{a['id']}/tts/{greet[0]['id']}")
    assert r.status_code == 200 and r.mimetype == "audio/wav"
    x, sr = tts.read_wav(r.data)
    assert sr == tts.SAMPLE_RATE and len(x) > sr // 2
    assert (tts.speakable(greet[0]["text"]), tts.game_voices(301600, c.application.config["store"].get(a["id"])
                                                              .voice.profiles)[greet[0]["color"]]) in rec.calls
    # a second game with more lines: its line ids do not exist in the first game's chat
    b = c.post("/api/games", json={"seed": 301601, "human_seat": 0, "opponents": WR}).get_json()
    for text in ("hey red", "gg everyone", "who's winning?"):
        b = c.post(f"/api/games/{b['id']}/chat", json={"text": text}).get_json()
    top_a, top_b = max(x["id"] for x in a["chat"]), max(x["id"] for x in bot_lines(b))
    assert top_b > top_a
    assert c.get(f"/api/games/{b['id']}/tts/{top_b}").status_code == 200
    assert c.get(f"/api/games/{a['id']}/tts/{top_b}").status_code == 404
    human = [x for x in b["chat"] if x["kind"] == "human"][0]
    assert c.get(f"/api/games/{b['id']}/tts/{human['id']}").status_code == 404  # your own lines are never spoken
    for path in (f"{a['id']}/tts/{top_a + 1}", f"{a['id']}/tts/-1", f"{a['id']}/tts/abc", "nosuchgame/tts/1",
                 f"{a['id']}/tts/", f"{a['id']}/tts/1.5"):
        assert c.get(f"/api/games/{path}").status_code == 404, path


def test_lines_are_synthesized_right_after_they_are_created(tmp_path):
    """Prefetch: every bot line goes to the engine with no audio request; a resumed game's old lines are not redone."""
    rec = Recording()
    svc = service(tmp_path, rec)
    c = client(tmp_path, svc)
    g = c.post("/api/games", json={"seed": 301602, "human_seat": 0, "opponents": WR}).get_json()
    while len(bot_lines(g)) < 3 and not g["done"]:
        g = advance(c, g)
    drained(svc)
    said = [tts.speakable(x["text"]) for x in bot_lines(g)]
    assert len(said) >= 3 and sorted(t for t, _ in rec.calls) == sorted(said)
    # a server restart: the resumed game's stored lines are not synthesized again; its next lines are
    rec2 = Recording()
    svc2 = service(tmp_path / "second", rec2)
    c2 = client(tmp_path, svc2)
    g2 = c2.get(f"/api/games/{g['id']}").get_json()
    n0 = len(bot_lines(g2))
    while len(bot_lines(g2)) == n0 and not g2["done"]:
        g2 = advance(c2, g2)
    drained(svc2)
    assert sorted(t for t, _ in rec2.calls) == sorted(tts.speakable(x["text"]) for x in bot_lines(g2)[n0:])


def test_audio_is_cached_by_line_and_voice(tmp_path):
    rec = Recording()
    svc = service(tmp_path, rec)
    c = client(tmp_path, svc)
    g = c.post("/api/games", json={"seed": 301603, "human_seat": 0, "opponents": WR}).get_json()
    line = bot_lines(g)[0]
    url = f"/api/games/{g['id']}/tts/{line['id']}"
    first = c.get(url).data
    drained(svc)
    n = len(rec.calls)
    assert c.get(url).data == first and len(rec.calls) == n
    # a restarted server reads the same game's audio from the disk cache, without synthesizing it again
    rec2 = Recording()
    assert client(tmp_path, service(tmp_path, rec2)).get(url).data == first and rec2.calls == []
    v = tts.Voice("US", "female", (("af_heart", 1.0),), 1.0)
    keys = {svc.key("g", 1, "hi", v), svc.key("g", 1, "hi", replace(v, speed=1.05)), svc.key("g", 1, "hey", v),
            svc.key("g", 2, "hi", v), svc.key("h", 1, "hi", v)}
    assert len(keys) == 5


def test_endpoint_waits_at_most_two_seconds(tmp_path):
    svc = service(tmp_path, Recording(delay_s=2.6))
    c = client(tmp_path, svc)
    g = c.post("/api/games", json={"seed": 301604, "human_seat": 0, "opponents": WR}).get_json()
    url = f"/api/games/{g['id']}/tts/{bot_lines(g)[0]['id']}"
    t0 = time.monotonic()
    r = c.get(url)
    waited = time.monotonic() - t0
    assert r.status_code == 204 and tts.WAIT_S - 0.1 <= waited <= tts.WAIT_S + 0.5
    time.sleep(0.9)
    assert c.get(url).status_code == 200  # ready a moment later


def test_text_only_when_tts_is_off_broken_or_failing(tmp_path):
    for svc in (None, service(tmp_path / "broken", Broken()), service(tmp_path / "failing", Recording(fail=True))):
        c = client(tmp_path / str(id(svc)), svc)
        meta = c.get("/api/meta").get_json()
        g = c.post("/api/games", json={"seed": 301605, "human_seat": 0, "opponents": WR}).get_json()
        t0 = time.monotonic()
        assert c.get(f"/api/games/{g['id']}/tts/{bot_lines(g)[0]['id']}").status_code == 204
        if svc is None:
            assert meta["tts"] is None
        elif isinstance(svc.engine, Broken):
            assert meta["tts"]["error"] and time.monotonic() - t0 < 0.5
        else:
            assert svc.stats()["counts"]["error"] >= 1
        for _ in range(3):
            g = advance(c, g)
        assert g["version"] == 3  # the game goes on


def test_a_legacy_saved_game_plays_with_tts_on(tmp_path):
    """A game saved with 3 British women (as VA0 drew them) loads, plays and serves its lines' audio."""
    c = client(tmp_path, service(tmp_path))
    g = c.post("/api/games", json={"seed": 301606, "human_seat": 0, "opponents": WR}).get_json()
    path = tmp_path / "store" / f"{g['id']}.json"
    d = json.loads(path.read_text())
    for p in d["voice"]["profiles"].values():
        p.update(family="UK", gender="female", accent_label="British (London)")
    path.write_text(json.dumps(d))
    svc2 = service(tmp_path / "second")
    c2 = client(tmp_path, svc2)  # a restart: the game comes back from disk
    g2 = c2.get(f"/api/games/{g['id']}").get_json()
    assert g2["id"] == g["id"]
    store = c2.application.config["store"]
    assert len({v.mix for v in svc2.voices_for(store.get(g["id"])).values()}) == 3
    r = c2.get(f"/api/games/{g['id']}/tts/{bot_lines(g2)[0]['id']}")
    assert r.status_code == 200 and r.mimetype == "audio/wav"
    for _ in range(3):
        g2 = advance(c2, g2)
    assert g2["version"] == 3


def test_a_failing_attach_leaves_the_game_playable(tmp_path, monkeypatch):
    svc = service(tmp_path)

    def broken(s, new=False):
        raise RuntimeError("attach failed")

    monkeypatch.setattr(svc, "attach", broken)
    c = client(tmp_path, svc)
    g = c.post("/api/games", json={"seed": 301607, "human_seat": 0, "opponents": WR}).get_json()
    assert c.get(f"/api/games/{g['id']}").status_code == 200
    assert c.get(f"/api/games/{g['id']}/tts/{bot_lines(g)[0]['id']}").status_code in (200, 204)
    for _ in range(3):
        g = advance(c, g)
    assert g["version"] == 3


def test_engine_loads_after_the_reply_model_and_retries_an_import_race(tmp_path):
    class Loader:  # the reply model, still loading
        def __init__(self):
            self.ready, self.error = threading.Event(), None

    class Racy(Recording):
        def __init__(self):
            super().__init__()
            self.loads = []

        def load(self):
            self.loads.append(time.monotonic())
            if len(self.loads) == 1:
                raise ImportError("cannot import name 'AlbertModel' from 'transformers'")

    replier, eng = Loader(), Racy()
    svc = tts.TTSService(eng, tmp_path / "c", after=replier).start()
    time.sleep(0.3)
    assert eng.loads == [] and not svc.ready.is_set()  # waits for the reply model
    v = tts.Voice("UK", "male", (("bm_george", 1.0),), 1.0)
    t0 = time.monotonic()
    assert svc.audio("g", 1, "hello there", v) is None and time.monotonic() - t0 < 0.2  # loading: no 2 s wait
    replier.ready.set()
    assert svc.ready.wait(6) and svc.error is None and len(eng.loads) == 2  # retried once after the import race
    assert svc.audio("g", 1, "hello there", v) is not None


def test_mlx_engines_refuse_to_share_the_process_with_the_reply_model(monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "_TTS", None)
    monkeypatch.setenv("CATAN_TTS_CACHE", str(tmp_path))
    monkeypatch.setattr(tts.KokoroMLXEngine, "module", "json")  # "installed"
    assert tts.start_tts("kokoro-mlx", after=object()) is None  # the reply model is on
    monkeypatch.setenv("CATAN_VOICE", "llm")
    assert tts.start_tts("kokoro-mlx") is None  # the VA3 student voice is on
    assert tts.get_tts() is None


def test_prefetch_backlog_drops_the_oldest_and_a_request_still_gets_its_line(tmp_path):
    svc = service(tmp_path, Recording(delay_s=0.05))
    v = tts.Voice("UK", "male", (("bm_george", 1.0),), 1.0)
    for k in range(1, tts.MAX_PENDING + 12):
        svc.submit("g", k, f"line number {k}", v)
    assert svc.stats()["pending"] <= tts.MAX_PENDING
    assert svc.audio("g", 1, "line number 1", v) is not None  # dropped from the backlog, served on request
    assert svc.stats()["counts"]["dropped"] >= 1


@pytest.mark.parametrize("deals", ["off", "on"])
def test_moves_identical_with_tts_on_and_off(tmp_path, monkeypatch, deals):
    """Also with deals on (added at the merge into voice/va0-groundwork: the web app starts games with deals on, and the
    deal lines go through the same hook, so they get voices too)."""
    monkeypatch.setenv("CATAN_DEALS", deals)
    deal_lines = 0
    for seed in range(301610, 301618):
        off = play(seed, L2, backend=TemplateBackend())
        rec = Recording()
        svc = service(tmp_path / str(seed), rec)
        on = play(seed, L2, backend=TemplateBackend(), hook=lambda s: svc.attach(s, new=True))
        drained(svc)
        assert on.actions == off.actions and on.voice.chat == off.voice.chat
        assert rec.calls
        spoken = {text for text, _ in rec.calls}
        deal = [x for x in on.voice.chat if x["kind"] == "bot" and str(x.get("intent", "")).startswith("deal_")]
        assert all(tts.speakable(x["text"]) in spoken for x in deal), [x["text"] for x in deal]
        deal_lines += len(deal)
    assert (deal_lines > 0) == (deals == "on")


def test_start_tts_reads_the_env(monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "_TTS", None)
    monkeypatch.setenv("CATAN_TTS_CACHE", str(tmp_path))
    monkeypatch.delenv("CATAN_TTS", raising=False)
    assert tts.start_tts() is None  # off unless asked for (the VA8 gates' action)
    for off in ("off", "nonsense"):
        monkeypatch.setenv("CATAN_TTS", off)
        assert tts.start_tts() is None and tts.get_tts() is None
    monkeypatch.setattr(tts.KokoroEngine, "module", "no_such_tts_package")
    monkeypatch.setenv("CATAN_TTS", "kokoro")
    assert tts.start_tts() is None  # not installed (Docker): text only
    monkeypatch.setenv("CATAN_TTS", "fake")
    svc = tts.start_tts()
    assert svc is not None and svc.engine.name == "fake" and tts.get_tts() is svc and svc.cache_dir == tmp_path


# ---------------------------------------------------------------- phase 1b: the GPU engine in its own process
V1B = tts.Voice("US", "female", (("af_heart", 0.6), ("af_bella", 0.4)), 1.05)


def sidecar(**kw) -> tts.SidecarEngine:
    kw.setdefault("backend", "fake")
    kw.setdefault("restart_gap_s", 0.0)
    return tts.SidecarEngine(**kw)


def test_sidecar_audio_is_the_same_as_in_process(tmp_path):
    """The same engine in a sidecar and in the server process gives byte-identical WAVs: the same format (24 kHz,
    16-bit mono) and the same trimming and loudness normalization (tts.finish runs in the server either way)."""
    eng = sidecar()
    try:
        far, near = service(tmp_path / "far", eng, 30.0), service(tmp_path / "near", tts.FakeEngine())
        assert far.ready.is_set() and eng.info["engine"] == "fake" and eng.info["mlx"] is False
        for k, text in enumerate(["hey whats up", "not gonna lie this board looks cursed"], start=1):
            a, b = far.audio("g", k, text, V1B), near.audio("g", k, text, V1B)
            assert a is not None and a == b
            x, sr = tts.read_wav(a)
            assert sr == tts.SAMPLE_RATE and abs(tts.audio_report(x, sr)["rms_dbfs"] - 20 * np.log10(tts.TARGET_RMS)) < 0.5
    finally:
        eng.close()


def test_sidecar_missing_or_failing_to_load_leaves_the_chat_text_only(tmp_path):
    for eng, why in ((sidecar(python=str(tmp_path / "no_python")), "did not start"),
                     (sidecar(backend="nope"), "unknown sidecar backend")):
        svc = service(tmp_path / why.split()[0], eng, 30.0)
        assert svc.error and why in svc.error and eng.proc is None
        c = client(tmp_path / why.split()[0], svc)
        assert c.get("/api/meta").get_json()["tts"]["error"]
        g = c.post("/api/games", json={"seed": 301608, "human_seat": 0, "opponents": WR}).get_json()
        assert c.get(f"/api/games/{g['id']}/tts/{bot_lines(g)[0]['id']}").status_code == 204
        for _ in range(3):
            g = advance(c, g)
        assert g["version"] == 3  # the game goes on


def test_sidecar_that_dies_or_hangs_costs_one_line_then_restarts(tmp_path):
    eng = sidecar()
    engines = [eng]
    svc = service(tmp_path, eng, 30.0)
    try:
        assert svc.audio("g", 1, "first line", V1B) is not None
        eng.proc.kill()  # dies between lines: the next line starts a new sidecar
        eng.proc.wait()
        assert svc.audio("g", 2, "second line", V1B, wait_s=30.0) is not None and eng.spawns == 2
        slow = sidecar(env={**os.environ, "CATAN_TTS_FAKE_DELAY": "3"}, synth_timeout_s=0.5)
        engines.append(slow)
        slow.load()
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):  # hangs: killed after the timeout, that line has no audio
            slow.synth("a slow line", V1B)
        assert time.monotonic() - t0 < 2.5 and slow.proc is None
        dying = sidecar(env={**os.environ, "CATAN_TTS_FAKE_DELAY": "2"}, max_restarts=1)
        engines.append(dying)
        dying.load()
        threading.Timer(0.3, dying.proc.kill).start()
        with pytest.raises(RuntimeError):  # dies in the middle of a line
            dying.synth("a line it never finishes", V1B)
        assert dying.proc is None
        assert dying.synth("the next line", V1B).size > 0 and dying.spawns == 2  # one restart allowed
        dying.proc.kill()
        dying.proc.wait()
        with pytest.raises(tts.EngineDown):  # out of restarts: text from now on
            dying.synth("no more", V1B)
        assert dying.spawns == 2
        bad = sidecar(restart_gap_s=60.0)
        engines.append(bad)
        bad.load()
        bad.proc.kill()
        bad.proc.wait()
        with pytest.raises(RuntimeError, match="no audio for now"):  # one that just died is not restarted at once
            bad.synth("too soon", V1B)
    finally:
        for e in engines:
            e.close()


def test_a_sidecar_out_of_restarts_turns_the_chat_text_only_and_says_so_once(tmp_path, caplog):
    eng = sidecar(max_restarts=0)
    svc = service(tmp_path, eng, 30.0)
    try:
        c = client(tmp_path, svc)
        g = c.post("/api/games", json={"seed": 301609, "human_seat": 0, "opponents": WR}).get_json()
        drained(svc)
        lines = bot_lines(g)
        assert c.get(f"/api/games/{g['id']}/tts/{lines[0]['id']}").status_code == 200
        eng.proc.kill()  # gone for good (no restarts left)
        eng.proc.wait()
        caplog.set_level("WARNING", logger="catan_rl.voice.tts")
        for text in ("hey red whats up", "anyone got wood?"):
            c.post(f"/api/games/{g['id']}/chat", json={"text": text})
        end = time.monotonic() + 10
        while svc.error is None and time.monotonic() < end:
            time.sleep(0.02)
        assert svc.error and "no restarts left" in svc.error
        assert c.get("/api/meta").get_json()["tts"]["error"]
        g = c.get(f"/api/games/{g['id']}").get_json()
        new = [x for x in bot_lines(g) if x["id"] not in {y["id"] for y in lines}]
        assert new  # a bot answered
        for x in new:
            t0 = time.monotonic()
            assert c.get(f"/api/games/{g['id']}/tts/{x['id']}").status_code == 204 and time.monotonic() - t0 < 0.5
        downs = [r for r in caplog.records if "is down" in r.getMessage()]
        assert len(downs) == 1 and not any(r.exc_info for r in caplog.records if r.name == "catan_rl.voice.tts")
        v0 = g["version"]
        for _ in range(3):
            g = advance(c, g)
        assert g["version"] == v0 + 3  # the game goes on
    finally:
        eng.close()


ORPHAN = """
import sys
from catan_rl.voice import tts
eng = tts.SidecarEngine(backend="fake")
eng.load()
print(eng.proc.pid, flush=True)
eng.synth("a line that takes twenty seconds", tts.Voice("US", "female", (("af_heart", 1.0),), 1.0))
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_busy_sidecar_exits_when_its_server_dies(tmp_path):
    """SIGKILL the server in the middle of a line: no atexit, no stdin EOF seen by the busy child; it still goes."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CATAN_TTS_FAKE_DELAY": "20"}
    server = subprocess.Popen([sys.executable, "-c", ORPHAN], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    child = None
    try:
        child = int(server.stdout.readline())
        time.sleep(0.5)  # the line is under way
        server.kill()
        server.wait()
        end = time.monotonic() + 3.0
        while _alive(child) and time.monotonic() < end:
            time.sleep(0.05)
        assert not _alive(child)
    finally:
        if server.poll() is None:
            server.kill()
        if child is not None and _alive(child):
            os.kill(child, 9)


def test_the_sidecar_engine_runs_beside_the_reply_model(monkeypatch, tmp_path):
    """Unlike ``kokoro-mlx`` (refused above), the sidecar keeps MLX out of the server, so the reply model can stay on."""
    class FakeSidecar(tts.SidecarEngine):
        module = "json"  # "installed"

        def __init__(self):
            super().__init__(backend="fake")

    class Loaded:  # the reply model, loaded
        def __init__(self):
            self.ready, self.error = threading.Event(), None
            self.ready.set()

    monkeypatch.setattr(tts, "_TTS", None)
    monkeypatch.setenv("CATAN_TTS_CACHE", str(tmp_path))
    monkeypatch.setitem(tts.ENGINES, "kokoro-sidecar", FakeSidecar)
    svc = tts.start_tts("kokoro-sidecar", after=Loaded())
    assert svc is not None
    try:
        assert svc.ready.wait(30) and svc.error is None and svc.audio("g", 1, "hello there", V1B) is not None
    finally:
        svc.engine.close()


def _kokoro_mlx_cached() -> bool:
    if importlib.util.find_spec("mlx_audio") is None:
        return False
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(tts.KokoroMLXEngine.REPO, "kokoro-v1_0.safetensors"), str)


SIDECAR_REAL = """
import json, sys, time
from pathlib import Path
from catan_rl.voice import tts
from catan_rl.web.app import create_app
tmp = Path(sys.argv[1])
svc = tts.start_tts("kokoro-sidecar", cache_dir=tmp / "tts_cache")
t0 = time.monotonic()
while not svc.ready.is_set() and svc.error is None and time.monotonic() - t0 < 240:
    time.sleep(0.1)
c = create_app(tmp / "store", tmp / "nodist", tts=svc).test_client()
g = c.post("/api/games", json={"seed": 301621, "human_seat": 0, "opponents": ["weighted_random"] * 3}).get_json()
out = {"error": svc.error, "child": svc.engine.info, "reports": []}
for line in [x for x in g["chat"] if x["kind"] == "bot"][:2]:
    for _ in range(30):  # the endpoint waits 2 s at a time; the greetings queue one after another
        r = c.get(f"/api/games/{g['id']}/tts/{line['id']}")
        if r.status_code == 200:
            break
    x, sr = tts.read_wav(r.data)
    out["reports"].append(tts.audio_report(x, sr, tts.speakable(line["text"])))
out["mlx_in_server"] = sorted(m for m in sys.modules if m == "mlx" or m.startswith(("mlx.", "mlx_")))
svc.engine.close()
print(json.dumps(out))
"""


@pytest.mark.skipif(not _kokoro_mlx_cached(), reason="mlx-audio or the Kokoro MLX weights are not here")
def test_sidecar_real_kokoro_same_format_and_loudness_and_no_mlx_in_the_server(tmp_path):
    """The web app with the real sidecar engine (start_tts, create_app, the tts endpoint) in a fresh process with the
    reply model off: MLX loads in the sidecar only, and the WAVs have the game's format and loudness (24 kHz, -22 dBFS
    voiced, peak under -1 dBFS) at a speaking pace."""
    r = subprocess.run([sys.executable, "-c", SIDECAR_REAL, str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                       timeout=300, env={**os.environ, "PYTHONPATH": str(ROOT), "CATAN_REPLY_MODEL": "off"})
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["error"] is None and out["child"]["engine"] == "kokoro-mlx" and out["child"]["mlx"] is True
    assert out["mlx_in_server"] == []
    for rep in out["reports"]:
        assert rep["sample_rate"] == tts.SAMPLE_RATE and rep["clipped"] == 0 and rep["peak"] <= tts.PEAK + 1e-3
        assert abs(rep["rms_dbfs"] - 20 * np.log10(tts.TARGET_RMS)) < 0.5
        assert 1.0 < rep["duration_s"] < 4.0 and 100 < rep["words_per_min"] < 320
