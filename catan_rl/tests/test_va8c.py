"""Spec VA8c tests: the accents Yash picked (accent set v2: catan_rl/voice/profile.py, the voices in tts.py, MixedEngine).

Seeds (docs/baselines.md): VA8c test-only 301700-301799: the v1 fingerprint 301760-301799, the text gate's games
301710-301759, API and session games 301700-301709. The 10,000-game gate uses the test-only voice streams 93 (profiles)
and 94 (voices), no game seeds. No test loads a model in the test process; one starts the real accent engines (Piper in
process, MeloTTS in its sidecar) from a fresh process when they are here.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from catan_rl.tests.test_voice import profile, synthetic_intents
from catan_rl.voice import templates, tts
from catan_rl.voice.profile import (ACCENTS_V2, DRAW_V2, FAMILY, GENDER_V2, PROFANITY_LEVELS, SHARES_V2, SINGLE_V2, TONES,
                                    draw_game_profiles, game_profiles, voice_rng)
from catan_rl.voice.template_pools import MARKER_WORDS, MARKERS
from catan_rl.voice.validator import validate

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- accent set v2
def test_v2_draw_weights_give_the_pms_shares_exactly():
    """The redraws (mix rule, at most one New York, Canadian, Australian) applied to DRAW_V2 give each accent its share."""
    valid = [t for t in itertools.product(range(len(ACCENTS_V2)), repeat=3)
             if {FAMILY[ACCENTS_V2[i]] for i in t} == {"US", "UK"}
             and all(sum(ACCENTS_V2[i] == a for i in t) <= 1 for a in SINGLE_V2)]
    w = np.array(DRAW_V2) / sum(DRAW_V2)
    p = np.array([np.prod(w[list(t)]) for t in valid])
    p /= p.sum()
    share = np.zeros(len(ACCENTS_V2))
    for pt, t in zip(p, valid):
        for i in t:
            share[i] += pt / 3
    assert np.abs(share - np.array(SHARES_V2)).max() < 1e-4


def test_va8c_voices_gate_10000_games():
    """VA8c gate (docs/voice.md): 10,000 games of set v2 from the test-only voice streams 93 (profiles) and 94 (voices)."""
    assert tts.ACCENT_VOICES == {  # the tour voices Yash picked (8, 9, 12, 19)
        ("New York", "female"): ("piper", "en_GB-vctk-medium:p297"), ("Canadian", "male"): ("piper", "en_GB-vctk-medium:p302"),
        ("Australian", "male"): ("piper", "en_GB-vctk-medium:p326"), ("Australian", "female"): ("melo", "EN-AU")}
    bots, games_ok, women = [], 0, 0
    for g in range(10_000):
        ps = draw_game_profiles(lambda k, g=g: voice_rng(93, g, k), [0, 1, 3], "v2")
        prof = {f"C{s}": p for s, p in ps.items()}
        vs = tts.assign_voices(voice_rng(94, g), prof, "v2")
        acc = [p.accent_label for p in prof.values()]
        mix_ok = {FAMILY[a] for a in acc} == {"US", "UK"} and all(acc.count(a) <= 1 for a in SINGLE_V2)
        kokoro = [n for v in vs.values() for n in (v.fallback or v).names]
        distinct = len({v.key for v in vs.values()}) == 3 and len(kokoro) == len(set(kokoro))
        games_ok += mix_ok and distinct
        for c, p in prof.items():
            v = vs[c]
            bots.append(p.accent_label)
            women += p.gender == "female"
            want = tts.ACCENT_VOICES.get((p.accent_label, p.gender))
            if p.accent_label in GENDER_V2:
                assert p.gender == GENDER_V2[p.accent_label]
            if want is None:
                assert v.engine == "kokoro" and v.fallback is None, (p.accent_label, v)
                kv = v
            else:
                assert (v.engine, v.names) == (want[0], (want[1],)) and v.fallback is not None, (p.accent_label, v)
                kv = v.fallback
            assert kv.engine == "kokoro" and kv.family == p.family and kv.gender == p.gender
            assert set(kv.names) <= set(tts.VOICE_POOL[(p.family, p.gender)])
            assert p.family == ("US" if p.accent_label in ("General American", "New York", "Canadian") else "UK")
    for a, share in zip(ACCENTS_V2, SHARES_V2):
        assert abs(bots.count(a) / len(bots) - share) <= 0.02, (a, bots.count(a) / len(bots))
    assert games_ok == 10_000 and abs(women / len(bots) - 0.5) <= 0.02


# fingerprints the VA8 code gave (464d5d8; profile.py and tts.py are the same on the base f6084bd)
V1_FINGERPRINT = "a2f42103cd64c7ce17c5ffc7c74bbb9fd5c4eeeb296314f22e9ade045343e854"  # game seeds, 4 seatings each
V1_STREAMS_FINGERPRINT = "25890b370424954451fb384e79d54aa825d83cd027c7ab1decd76c53f95409b5"  # 500 voice-stream games


def _v1_row(prof, vs):
    assert all(v.engine == "kokoro" and v.fallback is None for v in vs.values())
    return [{c: p.to_dict() for c, p in prof.items()},
            {c: [v.family, v.gender, [list(q) for q in v.parts], v.speed, v.key] for c, v in vs.items()}]


def test_set_v1_profiles_and_voices_are_unchanged():
    """The library default stays v1: profiles and voices are those of the VA8 code, through the game path (game seeds
    301760-301799, four seatings each) and the draws under it (500 games of VA8's test-only voice streams 95 and 96)."""
    rows = []
    for seed in range(301760, 301800):
        for seats in ([0, 1, 3], [1, 2, 3], [0, 2, 3], [0, 1, 2]):
            prof = {f"C{s}": p for s, p in game_profiles(seed, seats).items()}
            rows.append([seed, seats, *_v1_row(prof, tts.game_voices(seed, prof))])
    assert hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == V1_FINGERPRINT
    rows = []
    for g in range(500):
        prof = {f"C{s}": p for s, p in draw_game_profiles(lambda k, g=g: voice_rng(95, g, k), [0, 1, 3]).items()}
        rows.append([g, *_v1_row(prof, tts.assign_voices(voice_rng(96, g), prof))])
    assert hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == V1_STREAMS_FINGERPRINT


def test_v2_genders_and_unknown_sets():
    ps = [p for g in range(2000) for p in draw_game_profiles(lambda k, g=g: voice_rng(93, g, k), [0, 2, 3], "v2").values()]
    assert {p.gender for p in ps if p.accent_label == "New York"} == {"female"}
    assert {p.gender for p in ps if p.accent_label == "Canadian"} == {"male"}
    assert {p.gender for p in ps if p.accent_label == "Australian"} == {"female", "male"}
    with pytest.raises(ValueError):
        game_profiles(301700, [0, 1, 3], "v3")


# ---------------------------------------------------------------- text
def test_every_australian_template_line_passes_the_validator():
    """VA8c gate: the VA2 sweep for Australian (every entry, no marker and each marker, mild word, escalation words)."""
    assert MARKERS["Australian"] == [("suffix", "mate"), ("prefix", "mate")]
    intents = synthetic_intents()
    seen, n = set(), 0
    for it in intents:
        for tone in TONES:
            for prof in PROFANITY_LEVELS:
                p = profile(tone, "Australian", prof)
                assert p.family == "UK"
                for force in templates.sweep_options(it, p):
                    line = templates.realize(it, p, None, force=force)
                    n += 1
                    if (line, it.type, prof) in seen:
                        continue
                    seen.add((line, it.type, prof))
                    v = validate(line, it, prof)
                    assert v.ok, (it.type, tone, prof, line, v.reasons)
                    # the regional word the template code adds is "mate"; a template's own words (one of Yash's
                    # lines, "yo target ...", says "yo" for every accent since VA2) are the same for every accent
                    base = templates.realize(it, p, None, force={**force, "marker": -1})
                    added = collections.Counter(w for w in re.findall(r"[a-z']+", line.lower()) if w in MARKER_WORDS)
                    added.subtract(w for w in re.findall(r"[a-z']+", base.lower()) if w in MARKER_WORDS)
                    assert {w for w, k in added.items() if k > 0} <= {"mate"}, (line, base)
    assert n > 10_000 and len(seen) > 1_000


# ---------------------------------------------------------------- engines and fallbacks
class Tone(tts.FakeEngine):
    """A fake accent engine at its own rate that records its calls (and can fail)."""

    def __init__(self, sample_rate: int = 22_050, fail=None):
        super().__init__(0.0)
        self.sample_rate, self.fail, self.calls = sample_rate, fail, []

    def synth(self, text, voice):
        self.calls.append((text, voice))
        if self.fail is not None:
            raise self.fail
        n = int(self.sample_rate * (0.6 + 0.058 * len(text)))
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        return (0.3 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)


class Missing(Tone):
    module = "no_such_tts_package"  # not installed (as in Docker)


class Kokoro(tts.FakeEngine):
    def __init__(self):
        super().__init__(0.0)
        self.calls = []

    def synth(self, text, voice):
        self.calls.append((text, voice))
        return super().synth(text, voice)


NY = tts.Voice("US", "female", (("en_GB-vctk-medium:p297", 1.0),), 1.0, engine="piper",
               fallback=tts.Voice("US", "female", (("af_heart", 1.0),), 1.0))
AUF = tts.Voice("UK", "female", (("EN-AU", 1.0),), 1.05, engine="melo",
                fallback=tts.Voice("UK", "female", (("bf_emma", 1.0),), 1.05))


def mixed_service(tmp_path, piper=None, melo=None, wait_s=30.0):
    k = Kokoro()
    eng = tts.MixedEngine(k, {"piper": piper if piper is not None else Tone(), "melo": melo if melo is not None else Tone(44_100)})
    svc = tts.TTSService(eng, tmp_path / "cache").start()
    end = time.monotonic() + wait_s
    while not svc.ready.is_set() and svc.error is None and time.monotonic() < end:
        time.sleep(0.01)
    return svc, eng, k


def test_accent_voices_go_to_their_engines_at_the_services_rate_and_loudness(tmp_path):
    piper, melo = Tone(22_050), Tone(44_100)
    svc, eng, k = mixed_service(tmp_path, piper, melo)
    text = "not gonna lie this board looks cursed"
    for i, (v, e) in enumerate(((NY, piper), (AUF, melo)), start=1):
        x, sr = tts.read_wav(svc.audio("g", i, text, v))
        assert e.calls[-1] == (text, v) and sr == tts.SAMPLE_RATE
        rep = tts.audio_report(x, sr)
        assert abs(rep["rms_dbfs"] - 20 * np.log10(tts.TARGET_RMS)) < 0.5 and rep["peak"] <= tts.PEAK + 1e-3
        n = int(e.sample_rate * (0.6 + 0.058 * len(text)))
        assert abs(len(x) / sr - n / e.sample_rate) < 0.25  # resampled, not sped up or slowed down
    assert k.calls == [] and eng.fallbacks == 0 and svc.stats()["accents"] == {"melo": "ready", "piper": "ready"}


def test_an_accent_engine_missing_or_failing_to_start_speaks_the_kokoro_fallback(tmp_path):
    missing = Missing()
    melo = tts.SidecarEngine(backend="nope", restart_gap_s=0.0)  # its sidecar can't start
    svc, eng, k = mixed_service(tmp_path, missing, melo)
    try:
        assert svc.ready.is_set() and svc.error is None  # the service is up: Kokoro works
        assert set(eng.down) == {"piper", "melo"} and "no_such_tts_package" in eng.down["piper"]
        for i, v in enumerate((NY, AUF), start=1):
            assert svc.audio("g", i, "hey whats up", v) is not None
        assert [c[1] for c in k.calls] == [NY.fallback, AUF.fallback] and missing.calls == []
    finally:
        eng.close()


def test_a_sidecar_down_for_good_or_a_failed_line_falls_back_and_the_service_stays_up(tmp_path):
    melo = tts.SidecarEngine(backend="fake", max_restarts=0, restart_gap_s=0.0)
    flaky = Tone(fail=OSError("onnx said no"))
    svc, eng, k = mixed_service(tmp_path, flaky, melo)
    try:
        assert svc.audio("g", 1, "first line", AUF) is not None and k.calls == []  # the sidecar spoke it
        melo.proc.kill()
        melo.proc.wait()
        assert svc.audio("g", 2, "second line", AUF) is not None  # out of restarts: the Kokoro voice, not silence
        assert "melo" in eng.down and svc.error is None and k.calls[-1][1] == AUF.fallback
        assert svc.audio("g", 3, "third line", AUF) is not None and k.calls[-1][1] == AUF.fallback
        assert svc.audio("g", 4, "a piper line", NY) is not None  # one failed line: the fallback for that line only
        assert k.calls[-1][1] == NY.fallback and "piper" not in eng.down
        flaky.fail = None
        assert svc.audio("g", 5, "the next piper line", NY) is not None and flaky.calls[-1][0] == "the next piper line"
        assert eng.fallbacks == 3 and svc.stats()["accents"]["melo"].startswith("down")
        on_disk = lambda i, t, v: svc._path(svc.key("g", i, tts.speakable(t), v)).is_file()  # noqa: E731
        assert on_disk(1, "first line", AUF) and on_disk(5, "the next piper line", NY)
        assert not any(on_disk(*x) for x in ((2, "second line", AUF), (3, "third line", AUF), (4, "a piper line", NY)))
    finally:
        eng.close()


def test_a_missing_piper_voice_file_falls_back_to_kokoro(tmp_path, monkeypatch):
    pytest.importorskip("piper")
    import huggingface_hub
    from catan_rl.voice.tts_engines import PiperEngine

    def gone(*a, **k):
        raise FileNotFoundError("en_GB-vctk-medium.onnx is not there")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", gone)
    piper = PiperEngine(preload=("en_GB-vctk-medium:p297",))
    svc, eng, k = mixed_service(tmp_path, piper)
    assert "piper" in eng.down and "not there" in eng.down["piper"]
    assert svc.audio("g", 1, "hey whats up", NY) is not None and k.calls[-1][1] == NY.fallback


def test_the_sidecar_takes_the_childs_sample_rate(tmp_path):
    eng = tts.SidecarEngine(backend="melo", python=str(tmp_path / "no_python"))
    assert eng.name == "melo-sidecar"
    with pytest.raises(RuntimeError, match="did not start"):
        eng.load()
    fake = tts.SidecarEngine(backend="fake")
    try:
        fake.load()
        assert fake.sample_rate == tts.SAMPLE_RATE == fake.info["sample_rate"]
    finally:
        fake.close()
    child = tmp_path / "child_at_22050"  # answers the ready message at 22.05 kHz, then idles until killed
    child.write_text(f"#!{sys.executable}\nimport json, struct, sys, time\n"
                     "p = json.dumps({'ready': True, 'sample_rate': 22050, 'engine': 'x', 'mlx': False}).encode()\n"
                     "sys.stdout.buffer.write(struct.pack('>I', len(p)) + p)\nsys.stdout.buffer.flush()\ntime.sleep(60)\n")
    child.chmod(0o755)
    for backend in ("kokoro-mlx", "melo"):
        eng = tts.SidecarEngine(backend=backend, python=str(child))
        try:
            if backend == "melo":
                eng.load()
                assert eng.sample_rate == 22_050
            else:  # Kokoro speaks at 24 kHz (VA8's check)
                with pytest.raises(RuntimeError, match="failed to load"):
                    eng.load()
        finally:
            eng.close()


def test_the_sidecar_ignores_a_ctrl_c_and_the_server_ends_it(tmp_path):
    """A Ctrl-C in the server's terminal reaches the sidecar too (one process group): it carries on, and the server ends
    it (SIGKILL from its exit hooks, as close() does here), so an MLX line is never cut by the sidecar's own exit."""
    eng = tts.SidecarEngine(backend="fake", restart_gap_s=0.0)
    try:
        eng.load()
        pid = eng.proc.pid
        os.kill(pid, signal.SIGINT)
        time.sleep(0.5)
        assert eng.proc.poll() is None
        v = tts.Voice("US", "female", (("af_heart", 1.0),), 1.0)
        assert len(eng.synth("still here", v)) and eng.proc.pid == pid  # the same process answered
    finally:
        eng.close()


# ---------------------------------------------------------------- the accent set in games and the web app
WR = ["weighted_random"] * 3


def _client(tmp_path, svc=None, accents=None):
    from catan_rl.web.app import create_app
    return create_app(tmp_path / "store", tmp_path / "nodist", tts=svc, accents=accents).test_client()


def test_the_library_default_is_v1_and_the_server_setting_gives_v2_saved_with_the_game(tmp_path):
    seats = [1, 2, 3]  # the human at seat 0
    c1 = _client(tmp_path / "lib")
    g1 = c1.post("/api/games", json={"seed": 301700, "human_seat": 0, "opponents": WR}).get_json()
    s1 = c1.application.config["store"].get(g1["id"])
    assert s1.voice.accents == "v1" and "accents" not in s1.voice.to_dict()  # v1 saves as before
    assert [p.to_dict() for p in s1.voice.profiles.values()] == [p.to_dict() for p in game_profiles(301700, seats).values()]
    c2 = _client(tmp_path / "srv", accents="v2")
    g2 = c2.post("/api/games", json={"seed": 301700, "human_seat": 0, "opponents": WR}).get_json()
    s2 = c2.application.config["store"].get(g2["id"])
    assert s2.voice.accents == "v2" and s2.voice.to_dict()["accents"] == "v2"
    assert ([p.to_dict() for p in s2.voice.profiles.values()]
            == [p.to_dict() for p in game_profiles(301700, seats, "v2").values()])
    saved = json.loads((tmp_path / "srv" / "store" / f"{g2['id']}.json").read_text())
    assert saved["voice"]["accents"] == "v2"
    # a restart serving v1 for new games: the saved game keeps its set, profiles and voices
    c3 = _client(tmp_path / "srv")
    s3 = c3.application.config["store"].get(g2["id"])
    assert s3.voice.accents == "v2" and s3.voice.profiles == s2.voice.profiles
    vs = tts.game_voices(s3.voice.seed, s3.voice.profiles, s3.voice.accents)
    assert {v.engine for v in vs.values()} == {"piper", "kokoro"}  # 301700: New York and Canadian (Piper), British
    # a game can ask for its set; anything else is refused
    g4 = c2.post("/api/games", json={"seed": 301701, "human_seat": 0, "opponents": WR, "accents": "v1"}).get_json()
    assert c2.application.config["store"].get(g4["id"]).voice.accents == "v1"
    for bad in ("v9", "", False, 0, ["v2"]):
        r = c2.post("/api/games", json={"seed": 301701, "human_seat": 0, "opponents": WR, "accents": bad})
        assert r.status_code == 400, bad


def test_the_server_main_starts_games_with_set_v2_and_its_tts_runs_the_same_set(monkeypatch):
    """``python -m catan_rl.web.app`` (what ``scripts/play.sh`` runs) starts new games with set v2 and gives its TTS
    service the same set; ``CATAN_ACCENTS`` overrides that and ``--accents`` overrides both; anything else stops it
    before it serves."""
    from types import SimpleNamespace

    from catan_rl.web import app as W
    got = []
    monkeypatch.setattr(W, "start_replier", lambda: None)
    monkeypatch.setattr(W, "start_tts", lambda after=None, accents=None: got.append(("tts", accents)))
    monkeypatch.setattr(W, "create_app", lambda store, dist, deals=None, accents=None, **kw: (  # VA6b: deal_rules too
        got.append(("app", accents)), SimpleNamespace(run=lambda **k: None))[1])

    def main(argv, env=None):
        monkeypatch.delenv("CATAN_ACCENTS", raising=False)
        if env is not None:
            monkeypatch.setenv("CATAN_ACCENTS", env)
        monkeypatch.setattr(sys, "argv", ["app.py", *argv])
        W.main()
        return got[-2:]

    assert main([]) == [("tts", "v2"), ("app", "v2")]
    assert main([], env="v1") == [("tts", "v1"), ("app", "v1")]
    assert main(["--accents", "v2"], env="v1") == [("tts", "v2"), ("app", "v2")]
    n = len(got)
    for argv, env in (([], "v3"), ([], ""), (["--accents", "uk"], "v2")):
        with pytest.raises(SystemExit) as e:
            main(argv, env)
        assert e.value.code == 2
    assert len(got) == n  # it never got as far as starting TTS or the app


def test_moves_are_the_same_with_either_accent_set():
    from catan_rl.tests.test_voice import play
    from catan_rl.voice.backends import TemplateBackend
    for seed in (301703, 301705):  # both have an Australian bot in set v2, not in v1
        v1 = play(seed, ["L2"] * 3, backend=TemplateBackend())
        v2 = play(seed, ["L2"] * 3, backend=TemplateBackend(), accents="v2")
        assert "Australian" in {p.accent_label for p in v2.voice.profiles.values()}
        assert "Australian" not in {p.accent_label for p in v1.voice.profiles.values()}
        assert v1.actions == v2.actions  # talk never changes play


class Recorder(tts.FakeEngine):
    def __init__(self, sample_rate=tts.SAMPLE_RATE):
        super().__init__(0.0)
        self.sample_rate, self.calls = sample_rate, []

    def synth(self, text, voice):
        self.calls.append((text, voice))
        return super().synth(text, voice)


def test_speech_text_and_voices_on_a_live_v2_game(tmp_path):
    """VA8's purity rule holds for the new engines: each engine gets exactly speakable(text), in the bot's game voice."""
    from catan_rl.tests.test_voice import play
    from catan_rl.voice.backends import TemplateBackend
    k, piper, melo = Recorder(), Recorder(22_050), Recorder(44_100)
    svc = tts.TTSService(tts.MixedEngine(k, {"piper": piper, "melo": melo}), tmp_path / "c").start()
    assert svc.ready.wait(10)
    s = play(301706, ["L2"] * 3, backend=TemplateBackend(), accents="v2", hook=lambda s: svc.attach(s, new=True))
    end = time.monotonic() + 60
    while time.monotonic() < end and (svc._jobs or svc._queue or svc._urgent):
        time.sleep(0.05)
    voices = tts.game_voices(s.voice.seed, s.voice.profiles, "v2")
    want = collections.Counter((tts.speakable(x["text"]), voices[x["color"]].key) for x in s.voice.chat
                               if x["kind"] == "bot" and tts.speakable(x["text"]))
    got = collections.Counter((t, v.key) for e in (k, piper, melo) for t, v in e.calls)
    assert got == want and melo.calls  # 301706 has an Australian woman: MeloTTS spoke
    assert all(v.engine == "melo" for _, v in melo.calls) and all(v.engine == "kokoro" for _, v in k.calls)


def test_a_v2_game_on_a_service_without_the_accent_engines_speaks_the_kokoro_fallbacks(tmp_path):
    """A v1 server's service (no MixedEngine) given a v2 game (asked for in the body, or resumed): its accent bots speak
    their Kokoro fallback voices, never a voice the engine lacks, never silence."""
    k = Recorder()
    svc = tts.TTSService(k, tmp_path / "c").start()
    assert svc.ready.wait(10)
    c = _client(tmp_path, svc)  # the server's set: v1
    g = c.post("/api/games", json={"seed": 301700, "human_seat": 0, "opponents": WR, "accents": "v2"}).get_json()
    s = c.application.config["store"].get(g["id"])
    v2 = tts.game_voices(s.voice.seed, s.voice.profiles, "v2")
    assert {v.engine for v in v2.values()} == {"piper", "kokoro"}  # 301700: New York and Canadian (Piper), British
    bots = [x for x in g["chat"] if x["kind"] == "bot"]
    assert {v2[x["color"]].engine for x in bots} == {"piper", "kokoro"}
    for x in bots:
        assert c.get(f"/api/games/{g['id']}/tts/{x['id']}").status_code == 200
    assert {v.key for _, v in k.calls} == {(v2[x["color"]].fallback or v2[x["color"]]).key for x in bots}
    assert all(v.engine == "kokoro" for _, v in k.calls)


def test_the_endpoint_serves_v2_audio_only_for_that_games_bot_lines(tmp_path):
    k, piper, melo = Recorder(), Recorder(22_050), Recorder(44_100)
    svc = tts.TTSService(tts.MixedEngine(k, {"piper": piper, "melo": melo}), tmp_path / "c").start()
    assert svc.ready.wait(10)
    c = _client(tmp_path, svc, accents="v2")
    g = c.post("/api/games", json={"seed": 301700, "human_seat": 0, "opponents": WR}).get_json()
    other = c.post("/api/games", json={"seed": 301706, "human_seat": 0, "opponents": WR}).get_json()
    c.post(f"/api/games/{g['id']}/chat", json={"text": "hey everyone"})
    g = c.get(f"/api/games/{g['id']}").get_json()
    bots = [x for x in g["chat"] if x["kind"] == "bot"]
    mine = [x for x in g["chat"] if x["kind"] != "bot"]
    assert bots and mine
    for x in bots:
        r = c.get(f"/api/games/{g['id']}/tts/{x['id']}")
        assert r.status_code == 200 and tts.read_wav(r.data)[1] == tts.SAMPLE_RATE
    top = max(x["id"] for x in g["chat"])
    for url in [f"/api/games/{g['id']}/tts/{mine[0]['id']}", f"/api/games/{g['id']}/tts/{top + 50}",
                f"/api/games/nope/tts/{bots[0]['id']}", f"/api/games/{g['id']}/tts/abc"]:
        assert c.get(url).status_code == 404, url
    theirs = [x["id"] for x in other["chat"] if x["kind"] == "bot" and x["id"] not in {y["id"] for y in g["chat"]}]
    for i in theirs:
        assert c.get(f"/api/games/{g['id']}/tts/{i}").status_code == 404
    assert piper.calls  # 301700's New York and Canadian bots spoke through Piper


def _accent_engines_here() -> bool:
    if importlib.util.find_spec("piper") is None or importlib.util.find_spec("mlx_audio") is None \
            or importlib.util.find_spec("g2p_en") is None:
        return False
    from huggingface_hub import try_to_load_from_cache
    return all(isinstance(try_to_load_from_cache(repo, f), str) for repo, f in (
        ("rhasspy/piper-voices", "en/en_GB/vctk/medium/en_GB-vctk-medium.onnx"),
        ("mlx-community/MeloTTS-English-MLX", "model.safetensors"),
        (tts.KokoroEngine.REPO, "kokoro-v1_0.pth")))


ACCENTS_REAL = """
import json, sys, time
from pathlib import Path
from catan_rl.voice import tts
from catan_rl.web.app import create_app
tmp = Path(sys.argv[1])
svc = tts.start_tts("kokoro", cache_dir=tmp / "tts_cache", accents="v2")
t0 = time.monotonic()
while not svc.ready.is_set() and svc.error is None and time.monotonic() - t0 < 280:
    time.sleep(0.1)
c = create_app(tmp / "store", tmp / "nodist", tts=svc, accents="v2").test_client()
out = {"error": svc.error, "accents": svc.stats().get("accents"), "lines": []}
for seed in (301700, 301706):
    g = c.post("/api/games", json={"seed": seed, "human_seat": 0, "opponents": ["weighted_random"] * 3}).get_json()
    s = c.application.config["store"].get(g["id"])
    voices = tts.game_voices(s.voice.seed, s.voice.profiles, "v2")
    for line in [x for x in g["chat"] if x["kind"] == "bot"]:
        v = voices[line["color"]]
        if v.engine == "kokoro":
            continue
        for _ in range(30):
            r = c.get(f"/api/games/{g['id']}/tts/{line['id']}")
            if r.status_code == 200:
                break
        x, sr = tts.read_wav(r.data)
        out["lines"].append({"engine": v.engine, **tts.audio_report(x, sr, tts.speakable(line["text"]))})
out["fallbacks"] = svc.engine.fallbacks
out["melo_child_mlx"] = svc.engine.engines["melo"].info.get("mlx")
out["mlx_in_server"] = sorted(m for m in sys.modules if m == "mlx" or m.startswith(("mlx.", "mlx_")))
svc.engine.close()
print(json.dumps(out))
"""


@pytest.mark.skipif(not _accent_engines_here(), reason="the accent engines or their voice files are not here")
def test_real_accent_engines_through_the_app_and_no_mlx_in_the_server(tmp_path):
    """The web app with the real engines and set v2 (start_tts, create_app, the tts endpoint), in a fresh process with
    the reply model off: Piper and MeloTTS lines at the game's format and loudness, MLX only in MeloTTS's sidecar."""
    r = subprocess.run([sys.executable, "-c", ACCENTS_REAL, str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                       timeout=420, env={**os.environ, "PYTHONPATH": str(ROOT), "CATAN_REPLY_MODEL": "off",
                                         "PYTHONFAULTHANDLER": "1"})
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["error"] is None and out["accents"] == {"melo": "ready", "piper": "ready"} and out["fallbacks"] == 0
    assert out["mlx_in_server"] == [] and out["melo_child_mlx"] is True
    assert {x["engine"] for x in out["lines"]} == {"piper", "melo"}
    for rep in out["lines"]:
        assert rep["sample_rate"] == tts.SAMPLE_RATE and rep["clipped"] == 0 and rep["peak"] <= tts.PEAK + 1e-3
        assert abs(rep["rms_dbfs"] - 20 * np.log10(tts.TARGET_RMS)) < 0.5 and 0.5 < rep["duration_s"] < 8.0


# ---------------------------------------------------------------- one engine call at a time, and none at exit (the crash)
class Probe(tts.FakeEngine):
    """A fake engine that counts how many engine calls run at once, process-wide."""
    inside = 0
    most = 0
    guard = __import__("threading").Lock()

    def __init__(self, sample_rate: int = tts.SAMPLE_RATE):
        super().__init__(0.0)
        self.sample_rate, self.calls = sample_rate, 0

    def _enter(self):
        with Probe.guard:
            Probe.inside += 1
            Probe.most = max(Probe.most, Probe.inside)
            self.calls += 1

    def _leave(self):
        with Probe.guard:
            Probe.inside -= 1

    def load(self):
        self._enter()
        try:
            time.sleep(0.003)
        finally:
            self._leave()

    def synth(self, text, voice):
        self._enter()
        try:
            time.sleep(0.003)
            return super().synth(text, voice)
        finally:
            self._leave()


def test_every_engine_call_in_the_process_runs_one_at_a_time(tmp_path):
    """Spec VA8c (the 2026-12-13 crash): every engine's load and synth, whoever calls it (two services' workers,
    prefetches, urgent requests from several threads, a MixedEngine's engines, direct calls), runs under one lock."""
    import threading
    Probe.inside = Probe.most = 0
    mixed = tts.MixedEngine(Probe(), {"piper": Probe(22_050), "melo": Probe(44_100)})
    services = [tts.TTSService(mixed, tmp_path / "a").start(), tts.TTSService(Probe(), tmp_path / "b").start()]
    assert all(s.ready.wait(10) for s in services)
    loose = Probe()
    voices = [tts.Voice("US", "male", (("am_puck", 1.0),), 1.0), NY, AUF]
    errors = []

    def worker(k):
        try:
            for i in range(12):
                v = voices[(k + i) % 3]
                svc = services[(k + i) % 2]
                svc.submit("g", 1000 * k + i, f"prefetch {k} {i}", v)  # a prefetch, synthesized by the worker
                assert svc.audio("g", 2000 * k + i, f"line {k} {i}", v, wait_s=30.0) is not None  # an urgent request
                assert len(loose.synth(f"direct {k} {i}", v))  # a direct call, outside any service
                assert len(mixed.synth(f"mixed {k} {i}", v))  # the MixedEngine directly
                if i % 4 == 0:
                    Probe().load()
        except Exception as e:  # noqa: BLE001 - reported below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not errors and not any(t.is_alive() for t in threads)
    assert Probe.most == 1 and loose.calls == 72 and mixed.engines["melo"].calls > 0


EXIT_SCRIPT = """
import atexit, signal, sys, threading, time
# interrupt mode: Ctrl-C handled as in a terminal, also under a parent that ignores SIGINT (a script's background job, as
# scripts/notify_run.sh starts the suite; Python installs its own handler only when SIGINT isn't ignored). Set before
# the import, so whatever the import does to SIGINT is what the test sees.
if sys.argv[1] == "interrupt":
    signal.signal(signal.SIGINT, signal.default_int_handler)
from catan_rl.voice import tts
state = {"inside": False}
mode, out = sys.argv[1], sys.argv[2]
LINE_S = {"interrupt": 5.0, "give_up": 20.0}.get(mode, 1.5)
if mode == "give_up":  # a line that outlasts the freeze's cap
    tts.FREEZE_WAIT_S = 2.0
class Slow(tts.FakeEngine):
    def load(self):  # like spaCy's blis: a library registers its own teardown with atexit while the engine loads
        atexit.register(lambda: open(out, "w").write("inside" if state["inside"] else "idle"))
    def synth(self, text, voice):
        state["inside"] = True
        try:
            time.sleep(LINE_S)
            return super().synth(text, voice)
        finally:
            state["inside"] = False
v = tts.Voice("US", "female", (("af_heart", 1.0),), 1.0)
if mode == "thread":  # a non-daemon thread still calling an engine when the main thread ends: it must not hang the exit
    eng = Slow()
    eng.load()
    def loop():
        try:
            while True:
                eng.synth("again", v)
        except tts.EngineDown:
            open(out + ".thread", "w").write("stopped")
    threading.Thread(target=loop).start()
else:  # the crash: the script ends while the service's daemon worker is in the middle of a line
    svc = tts.TTSService(Slow(), out + ".cache").start()
    svc.ready.wait(10)
    svc.submit("g", 1, "a slow prefetch", v)
if mode == "raising_hook":  # an exit hook threading runs before the freeze raises, which stops threading's list there
    threading._register_atexit(lambda: 1 / 0)
if mode in ("interrupt", "give_up"):  # tells the test the exit has begun (threading runs it just before the freeze)
    threading._register_atexit(lambda: open(out + ".exiting", "w").write("1"))
while not state["inside"]:
    time.sleep(0.01)
"""


@pytest.mark.parametrize("mode", ["worker", "thread", "raising_hook"])
def test_no_engine_call_runs_while_the_libraries_tear_down_at_exit(tmp_path, mode):
    """Spec VA8c (the 2026-12-13 crash): at exit, the engine call in progress finishes and no other starts before any
    atexit hook runs (blis's bli_finalize was one), even when an exit hook of threading's that runs first raises; a
    thread still calling an engine is stopped, not left waiting. Fake engines only: nothing can crash."""
    out = tmp_path / "seen"
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, "-c", EXIT_SCRIPT, mode, str(out)], cwd=ROOT, capture_output=True, text=True,
                       timeout=60, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr[-2000:]
    assert out.read_text() == "idle"  # the library's exit hook ran after the line, not during it
    assert time.monotonic() - t0 < 30
    if mode == "thread":
        assert Path(str(out) + ".thread").read_text() == "stopped"
    if mode == "raising_hook":
        assert "ZeroDivisionError" in r.stderr  # threading's list did stop early


def test_a_ctrl_c_while_the_exit_waits_for_a_line_leaves_without_the_exit_hooks(tmp_path):
    """Spec VA8c (review round 1): a second Ctrl-C while the exit waits for the line in progress leaves at once (exit
    code 130) without the libraries' exit hooks, which would free state the line still uses. SIGINT only: the child
    exits through os._exit, nothing crashes."""
    out = tmp_path / "seen"
    p = subprocess.Popen([sys.executable, "-c", EXIT_SCRIPT, "interrupt", str(out)], cwd=ROOT,
                         env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        end = time.monotonic() + 60
        while not Path(str(out) + ".exiting").exists() and p.poll() is None and time.monotonic() < end:
            time.sleep(0.02)
        assert p.poll() is None and Path(str(out) + ".exiting").exists()
        time.sleep(0.3)  # the exit is waiting for the 5 s line
        t0 = time.monotonic()
        os.kill(p.pid, signal.SIGINT)
        assert p.wait(timeout=30) == 130 and time.monotonic() - t0 < 2.0
        assert not out.exists()  # the library's exit hook never ran
    finally:
        if p.poll() is None:
            p.kill()
        p.communicate()


def test_the_exit_waits_once_at_most_for_a_line_that_outlasts_the_cap(tmp_path):
    """Spec VA8c (review round 2): a line longer than FREEZE_WAIT_S doesn't hold the exit for ever, and the atexit copy
    of the freeze doesn't wait a second time: past the cap the exit goes on, with that line still running."""
    out = tmp_path / "seen"
    p = subprocess.Popen([sys.executable, "-c", EXIT_SCRIPT, "give_up", str(out)], cwd=ROOT,
                         env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        end = time.monotonic() + 60
        while not Path(str(out) + ".exiting").exists() and p.poll() is None and time.monotonic() < end:
            time.sleep(0.02)
        t0 = time.monotonic()
        assert p.wait(timeout=30) == 0
        assert 1.5 < time.monotonic() - t0 < 3.5  # one wait of 2 s, not two
        assert out.read_text() == "inside"  # the cost of the cap: the library's hook ran with the line going
    finally:
        if p.poll() is None:
            p.kill()
        p.communicate()


SIDECAR_EXIT = """
import atexit, os, sys, threading, time
from catan_rl.voice import tts
out = sys.argv[1]
class Kokoro(tts.FakeEngine):
    def load(self):  # like blis: a library's own teardown, registered while the engine loads
        atexit.register(lambda: open(out, "w").write(f"{tts._HELD} {tts._GAVE_UP} {time.monotonic()}"))
melo = tts.SidecarEngine(backend="fake", restart_gap_s=0.0, env={**os.environ, "CATAN_TTS_FAKE_DELAY": "20"})
svc = tts.TTSService(tts.MixedEngine(Kokoro(0.0), {"melo": melo}), out + ".cache").start()
assert svc.ready.wait(60) and svc.error is None
open(out + ".pid", "w").write(str(melo.proc.pid))
fb = tts.Voice("UK", "female", (("bf_emma", 1.0),), 1.0)
svc.submit("g", 1, "a slow sidecar line", tts.Voice("UK", "female", (("EN-AU", 1.0),), 1.0, engine="melo", fallback=fb))
threading._register_atexit(lambda: open(out + ".exiting", "w").write(repr(time.monotonic())))
time.sleep(1.0)  # the worker now waits on the sidecar's 20 s line
"""


def test_the_exit_kills_a_busy_sidecar_instead_of_waiting_for_its_line(tmp_path):
    """Spec VA8c (PM, 2026-12-14 09:40): the freeze kills the sidecars (SIGKILL; they keep no state) before it waits,
    so a sidecar's line in progress ends at once instead of holding the exit, and the freeze still gets the lock before
    any library's exit hook. Fake engines only; the sidecar is killed with SIGKILL, nothing can crash."""
    out = tmp_path / "seen"
    r = subprocess.run([sys.executable, "-c", SIDECAR_EXIT, str(out)], cwd=ROOT, capture_output=True, text=True,
                       timeout=120, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr[-2000:]
    held, gave_up, done = out.read_text().split()
    assert (held, gave_up) == ("True", "False")  # the freeze held the lock through the exit hooks
    assert float(done) - float(Path(str(out) + ".exiting").read_text()) < 5.0  # not the line's 20 s
    pid, end = int(Path(str(out) + ".pid").read_text()), time.monotonic() + 5.0
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"the sidecar {pid} outlived its server")


def test_va8s_latency_and_prefetch_runs_measure_the_mix_as_shipped_by_default(tmp_path, monkeypatch):
    """PM, 2026-12-14 09:40: VA8's decision run (scripts/va8_tts_eval.py latency and prefetch) measures accent set v2
    by default: v2's voices in the line set, MixedEngine with the accent engines, the app's new games in v2. ``--accents
    v1`` is VA8's runs (lines200.json, kept as recorded). Fake engines; one game's lines (301706: an Australian woman)."""
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("va8_tts_eval", ROOT / "scripts" / "va8_tts_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    seen = []
    monkeypatch.setattr(m, "cmd_latency", lambda a: seen.append(a.accents))
    for argv in (["latency"], ["latency", "--accents", "v1"]):
        monkeypatch.setattr(sys, "argv", ["va8_tts_eval.py", *argv])
        m.main()
    assert seen == ["v2", "v1"]
    monkeypatch.setattr(m, "OUT", tmp_path)
    monkeypatch.setattr(m, "LINE_SEEDS", (301706,))
    m.cmd_lines(SimpleNamespace(accents="v2"))
    with pytest.raises(SystemExit, match="stays as recorded"):  # a recorded line set is never rewritten
        m.cmd_lines(SimpleNamespace(accents="v2"))
    assert m.lines_path("v1").name == "lines200.json" and not m.lines_path("v1").exists()
    rows = json.loads(m.lines_path("v2").read_text())
    assert {r["engine"] for r in rows} == {"melo", "kokoro"}
    for r in rows:
        v = m.row_voice(r)
        assert v.key == r["voice"] and m.engine_of(v.key) == v.engine and (v.fallback is None) == (v.engine == "kokoro")
    run, svc, app, replier = m.start_app("fake", False, "t", "v2")
    try:
        assert isinstance(svc.engine, tts.MixedEngine) and replier is None and app.config["accents"] == "v2"
        assert svc.stats()["accents"] == {"melo": "ready", "piper": "ready"}
        g = app.test_client().post("/api/games", json={"seed": 301706, "human_seat": 0, "opponents": WR}).get_json()
        assert app.config["store"].get(g["id"]).voice.accents == "v2"
        melo = next(r for r in rows if r["engine"] == "melo")
        assert svc.audio("latency", 1, melo["text"], m.row_voice(melo), wait_s=30.0) is not None
        assert m.engine_of(svc.timeline[-1]["voice"]) == "melo" and svc.engine.fallbacks == 0
        assert m.by_engine([{"voice": melo["voice"], "synth_s": 0.5}])["melo"]["lines"] == 1
    finally:
        svc.engine.close()


def test_va8_eval_stops_without_its_reply_model_and_scores_carry_the_mlx_caps(tmp_path, monkeypatch, capsys):
    """The decision run measures the app with its reply model (review of the MLX caps, 2026-12-15): a requested reply
    model that failed to load stops the run (no result) instead of measuring the app without it; the score carries
    the reply model's MLX caps and footprint. Fake engine and replier; nothing loads."""
    import threading
    from types import SimpleNamespace
    from catan_rl.voice import reply
    spec = importlib.util.spec_from_file_location("va8_tts_eval", ROOT / "scripts" / "va8_tts_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "OUT", tmp_path)

    def no_replier():
        raise AssertionError("the reply model must not start")
    monkeypatch.setattr(reply, "start_replier", no_replier)
    with pytest.raises(SystemExit, match="kokoro-mlx can't run beside the reply model"):  # one MLX owner per process
        m.start_app("kokoro-mlx", True, "t", "v1")
    for replier, why in ((SimpleNamespace(ready=threading.Event(), error="RuntimeError: x"), "RuntimeError: x"),
                         (None, "not started")):  # failed to load, or never started (CATAN_REPLY_MODEL=off, no mlx_lm)
        monkeypatch.setattr(reply, "start_replier", lambda r=replier: r)
        with pytest.raises(SystemExit) as stop:
            m.start_app("fake", True, "t", "v1")
        assert stop.value.code == m.REPLY_NOT_READY == 3  # the driver's "no result", not an engine failure
        assert f"the reply model is not ready: {why}" in capsys.readouterr().err
    row = {"arrival": 0.0, "planned": 0.0, "ready": True, "waited_s": 0.1, "audio": True}
    rm = {"ready": True, "error": None, "counts": {}, "latency_s": [0.3], "mlx_caps": {"cache_mb": 256},
          "mlx_mb": {"active_mb": 1900, "cache_mb": 120, "peak_mb": 2300}}
    pre = tmp_path / "prefetch.json"
    pre.write_text(json.dumps({"games": [{"rows": [row], "skipped": []}], "tts": {"synth_s": [0.4]}, "load_before": 1,
                               "load_after": 1, "reply_model": rm}))
    m.cmd_score(SimpleNamespace(prefetch=str(pre)))
    got = json.loads((tmp_path / "prefetch_score.json").read_text())["reply_model"]
    assert got["mlx_caps"] == {"cache_mb": 256} and got["mlx_mb"]["peak_mb"] == 2300 and got["ready"] is True


def test_no_sidecar_starts_once_the_exit_has_begun(monkeypatch):
    """Spec VA8c (review round 4): the freeze kills the live sidecars, so none may start after it began, not even one
    whose start was under way when it did (it is killed at once). SIGKILL only."""
    eng = tts.SidecarEngine(backend="fake")
    monkeypatch.setattr(tts, "_FROZEN", True)
    with pytest.raises(tts.EngineDown):
        eng._spawn()
    assert eng.proc is None and eng.spawns == 0
    monkeypatch.setattr(tts, "_FROZEN", False)
    real, started = subprocess.Popen, []

    def popen(*a, **k):  # the exit begins while the sidecar starts
        started.append(real(*a, **k))
        monkeypatch.setattr(tts, "_FROZEN", True)
        return started[-1]

    monkeypatch.setattr(tts.subprocess, "Popen", popen)
    late = tts.SidecarEngine(backend="fake")
    with pytest.raises(tts.EngineDown):
        late._spawn()
    assert late.proc is None and len(started) == 1 and started[0].wait(timeout=10) is not None
