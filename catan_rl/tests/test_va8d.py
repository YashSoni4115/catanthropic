"""Spec VA8d tests: every word pronounced right (catan_rl/voice/pronounce.py, the speech text in tts.py, and the audit's
inventory in speech_inventory.py; the audit itself is scripts/va8d_audit.py, results in docs/voice.md).

No test loads a TTS model. G2P that runs spaCy (misaki) or imports MLX (MeloTTS's front end) runs in a fresh process,
on its main thread (Spec VA8d's crash rule); Piper's espeak runs here (C, no threads). No game is played, so no seed
is drawn (VA8d's test-only range 301970-301989 stays unused, docs/baselines.md).
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from catan_rl.voice import pronounce as P
from catan_rl.voice import speech_inventory as I
from catan_rl.voice import tts

ROOT = Path(__file__).resolve().parents[2]
_HAVE = {m: importlib.util.find_spec(m) is not None for m in ("piper", "misaki", "kokoro", "mlx_audio", "g2p_en")}


def _cached(repo: str, f: str) -> bool:
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(repo, f), str)


_VCTK_JSON = ("rhasspy/piper-voices", "en/en_GB/vctk/medium/en_GB-vctk-medium.onnx.json")
_HAVE_VCTK = _HAVE["piper"] and _cached(*_VCTK_JSON)  # Piper's phonemizer for the game's voices (no model loads)


# ---------------------------------------------------------------- the speech text (speakable)
@pytest.mark.parametrize("served,spoken", [
    ("ngl this board looks cursed", "not gonna lie this board looks cursed"),  # the tour line
    # read from the neighbours
    ("ya this is getting scary", "yeah this is getting scary"), ("dude ya this is getting scary", "dude yeah this is getting scary"),
    ("see ya", "see ya"), ("ya know", "ya know"), ("told ya", "told ya"), ("ya good?", "ya good?"),
    ("ya ok", "yeah ok"), ("oh ya", "oh yeah"),
    ("how ya doing", "how ya doing"), ("where ya at", "where ya at"), ("cheers ya legend", "cheers ya legend"),
    ("nice one ya muppet", "nice one ya muppet"), ("ya sure about that", "ya sure about that"),
    ("ya legend", "ya legend"), ("mate ya legend", "mate ya legend"), ("oh ya legend", "oh ya legend"),
    ("ya ya whatever", "ya ya whatever"), ("ya, sure", "yeah, sure"),
    ("were cooked", "we're cooked"), ("dude were winning this", "dude we're winning this"), ("u were right", "you were right"),
    ("nobody said u were, red tho", "nobody said you were, red though"), ("were u robbed?", "were you robbed?"),
    ("3 were stolen", "3 were stolen"), ("2 were mine", "2 were mine"), ("were 2 enough?", "were 2 enough?"),
    ("well see", "we'll see"), ("well played everyone", "well played everyone"), ("gg, well played", "good game, well played"),
    ("oh well, see u", "oh well, see you"), ("shell be fine", "she'll be fine"), ("well be fine", "we'll be fine"),
    ("well have fun with that", "well have fun with that"), ("well go ahead then", "well go ahead then"),
    ("well never mind", "well never mind"), ("well probably not", "well probably not"), ("well all good", "well all good"),
    ("ill take it", "I'll take it"), ("i feel ill", "I feel ill"), ("thats ill", "that's ill"),
    ("look ill take it", "look I'll take it"), ("you look ill", "you look ill"), ("ok, look ill do it", "ok, look I'll do it"),
    ("id take that", "I'd take that"), ("whats ur id", "what's your I D"),
    # numbers and symbols
    ("1:1 trade?", "1 to 1 trade?"), ("2:1 port", "2 to 1 port"), ("+1", "plus 1"), ("8vp", "8 V P"),
    ("at 9vp", "at 9 V P"), ("im at 8 VP", "I'm at 8 V P"), ("10:30", "10:30"), ("at 2.5", "at 2.5"),
    ("we love 6s", "we love 6s"), ("-1 VP", "minus 1 V P"), ("trade: -1 ore +1 wheat", "trade: minus 1 ore plus 1 wheat"),
    ("won 2-1", "won 2-1"), ("at 10 VPs", "at 10 V P's"), ("9vps", "9 V P's"),
    # VA8d's table, emphasis
    ("fine, a wood is urs", "fine, a wood is yours"), ("ok its everyone vs u now", "ok its everyone versus you now"),
    ("dude aGAIN? u robbed me", "dude again? you robbed me"), ("NOoo", "no"),
    ("check ur DMs", "check your DMs"), ("NPCs", "NPCs"), ("IDs pls", "IDs please"),
])
def test_speakable_reads_va8d_forms_the_way_theyre_said(served, spoken):
    assert tts.speakable(served) == spoken


def test_va8ds_table_is_the_expected_one_and_apart_from_va8s():
    assert tts.SPEECH_TABLE_VA8D == {"urs": "yours", "vs": "versus", "vp": "V P", "vps": "V P's"}
    assert not set(tts.SPEECH_TABLE_VA8D) & set(tts.SPEECH_TABLE)


# ---------------------------------------------------------------- overrides
# (line, word, sense): every heteronym's senses as the audit's inventory has them, and a few more contexts
SENSES = [
    ("deadass close, but not worth it", "close", "near"), ("that was close", "close", "near"),
    ("your too close to winning", "close", "near"), ("close one", "close", "near"), ("close the trade", "close", "shut"),
    ("gonna close it", "close", "shut"), ("got no use for wood", "use", "noun"), ("no use crying", "use", "noun"),
    ("maybe, use the trade button", "use", "verb"), ("use your knight", "use", "verb"),
    ("I gotta discard now", "discard", "verb"), ("the discard pile", "discard", "noun"),
    ("twice in a row bro", "row", "line"), ("we had a row", "row", "fight"),
    ("what does it do", "does", "verb"), ("red does", "does", "verb"), ("the does are fine", "does", "deer"),
    ("red will live", "live", "verb"), ("you live in my head", "live", "verb"), ("live footage of me", "live", "adj"),
    ("noted for the record red", "record", "noun"), ("new record", "record", "noun"), ("record this", "record", "verb"),
    ("read the room", "read", "present"), ("I read that coming", "read", "past"), ("did you read the rules", "read", "present"),
    ("I lead now", "lead", "guide"), ("a lead pipe", "lead", "metal"),
    ("my road wound around", "wound", "wind_past"), ("that's a wound", "wound", "injury"),
    ("tear it down", "tear", "rip"), ("a tear for my sheep", "tear", "cry"), ("red is on a tear", "tear", "rip"),
    ("give me a minute", "minute", "time"), ("a minute chance", "minute", "tiny"),
    ("present for you", "present", "noun"), ("I'll present my offer", "present", "verb"),
    ("object all you want", "object", "verb"), ("no object", "object", "noun"),
    ("I'm content", "content", "adj"), ("good content", "content", "noun"),
    ("the desert", "desert", "noun"), ("don't desert me", "desert", "verb"),
    ("produce more wheat", "produce", "verb"), ("fresh produce", "produce", "noun"),
    ("my project", "project", "noun"), ("I refuse", "refuse", "verb"), ("the refuse", "refuse", "noun"),
    ("I dove in", "dove", "dived"), ("a dove", "dove", "bird"),
    ("polish my roads", "polish", "shine"), ("polish sausage", "polish", "nation"), ("nice Polish sausage", "polish", "nation"),
    ("blessed roll", "blessed", "one"), ("this board looks cursed", "cursed", "one"), ("he cursed at the dice", "cursed", "one"),
    ("I learned my lesson", "learned", "past"), ("aged like milk", "aged", "past"), ("my beloved wheat", "beloved", "one"),
    ("the wind is against me", "wind", "air"), ("wind it up", "wind", "turn"), ("take a bow", "bow", "bend"),
    ("a bow and arrow", "bow", "ribbon"),
    # contexts the review found (an earlier version of the rules read each one wrong)
    ("how many does red have", "does", "verb"), ("which of these does he need", "does", "verb"),
    ("move the robber to desert", "desert", "noun"), ("I'm going to desert you", "desert", "verb"),
    ("just read the room", "read", "present"), ("I just read that", "read", "past"), ("it's live", "live", "adj"),
    ("make use of it", "use", "noun"), ("take a bow and go", "bow", "bend"), ("a dove in the sky", "dove", "bird"),
    ("white dove in", "dove", "dived"), ("tear in half", "tear", "rip"), ("a tear in my eye", "tear", "cry"),
    # contexts the second review found
    ("how many does anyone have", "does", "verb"), ("how many does anybody need", "does", "verb"),
    ("how many does longest road need", "does", "verb"), ("how many does largest army need", "does", "verb"),
    ("how many does 10 V P take", "does", "verb"), ("how many does monopoly take", "does", "verb"),
    ("those does ran", "does", "deer"), ("I'm close this time", "close", "near"),
    ("red's close you guys", "close", "near"), ("they're close you know", "close", "near"),
    ("let's close the trade", "close", "shut"), ("I present to you my offer", "present", "verb"),
    ("desert the team", "desert", "verb"), ("are you live", "live", "adj"), ("where do you live", "live", "verb"),
    ("Polish your roads", "polish", "shine"), ("ok. Polish your roads", "polish", "shine"),
    # contexts the third review found
    ("only 8 does", "does", "verb"), ("if 6 does, I win", "does", "verb"), ("that's what a 7 does", "does", "verb"),
    ("what a six does", "does", "verb"), ("a 7 does at least move the robber", "does", "verb"),
    ("back to the desert you go", "desert", "noun"), ("on the desert u coward", "desert", "noun"),
    ("do not close the trade", "close", "shut"), ("red is not close this time", "close", "near"),
]


def _sense(line: str, word: str):
    ms, low, raw = P.tokens(line)
    i = low.index(word)
    return P.HETERONYMS[word].rule(P.Ctx(low, raw, i))


@pytest.mark.parametrize("line,word,sense", SENSES)
def test_each_heteronym_gets_its_sense_from_the_line(line, word, sense):
    assert _sense(line, word) == sense


def test_every_spec_heteronym_has_rules_and_both_readings_are_dictionary_readings():
    """Spec VA8d's list (plus "discard") is covered, and every reading is CMUdict's (or g2p-en's homograph table's) in
    American and misaki's British lexicon's or espeak's in British, except the few with a source named here."""
    pytest.importorskip("g2p_en")
    pytest.importorskip("misaki")
    pytest.importorskip("piper")
    spec = set("cursed blessed learned aged beloved read live lead wind wound tear close use minute row bow present "
               "record object content desert produce project refuse does dove polish".split())
    assert spec | {"discard"} == set(P.HETERONYMS)
    from catan_rl.voice import pronounce_audit as A
    refs = A.Refs()
    hom = {}
    for row in (Path(importlib.util.find_spec("g2p_en").origin).parent / "homographs.en").read_text().splitlines():
        if row and not row.startswith("#"):
            w, p1, p2, _ = row.split("|")
            hom[w.lower()] = {p1, p2}
    other = {  # readings no lexicon here has (Merriam-Webster gives each)
        ("row", "R AW1"), ("does", "D OW1 Z"), ("refuse", "R EH1 F Y UW2 S"),
        ("row", "ɹˈW"), ("does", "dˈQz"), ("lead", "lˈɛd"), ("aged", "ˈAʤɪd"), ("cursed", "kˈɜːst"), ("polish", "pˈQlɪʃ")}
    readings = [(w, s) for w, h in P.HETERONYMS.items() for s in h.senses.values()]
    readings += [(w, f.say) for w, f in P.FIXED.items()]
    for w, say in readings:
        cmu = {" ".join(p) for p in refs.cmu.get(w, [])} | hom.get(w, set())
        assert say.us in cmu or (w, say.us) in other or w in P.FIXED, (w, say.us)
        gb = refs.mgb.get(w, refs.mgb.get(w.capitalize()))
        gbs = set(gb.values()) if isinstance(gb, dict) else {gb}
        espeak = refs.espeak(w)
        ok = say.gb in gbs or A.same(A.broad(A.tok_ipa(P.espeak_ipa(say.gb)), "gb"), A.broad(A.tok_ipa(espeak or ""), "gb"))
        assert ok or (w, say.gb) in other or w in P.FIXED, (w, say.gb, gbs, espeak)


def test_kokoro_gets_misakis_inline_phonemes_for_overridden_words_only():
    assert P.for_kokoro("not gonna lie this board looks cursed", british=False) == \
        "not gonna lie this board looks [cursed](/kˈɜɹst/)"
    assert P.for_kokoro("not gonna lie this board looks cursed", british=True) == \
        "not gonna lie this board looks [cursed](/kˈɜːst/)"
    assert P.for_kokoro("Close the trade, then use your knight", british=True) == \
        "[Close](/klˈQz/) the trade, then [use](/jˈuːz/) your knight"
    assert P.for_kokoro("good game no re", british=False) == "good game no [re](/ɹˈi/)"
    assert P.for_kokoro("lost 0 cards ugh", british=False) == "lost 0 cards [ugh](/ˈʌɡ/)"
    assert P.for_kokoro("lost 0 cards ugh", british=True) == "lost 0 cards ugh"  # only Kokoro's American G2P is fixed
    line = "wood for wood, deal?"
    assert P.for_kokoro(line, british=False) is line and P.for_piper(line) == line
    compound = "watch my live-stream, a close-up"  # no override inside a compound (the engine reads it as it would)
    assert P.for_kokoro(compound, british=False) == compound and P.for_kokoro(compound, british=True) == compound


def test_misaki_notation_from_arpabet():
    assert P.misaki_us("K ER1 S T") == "kˈɜɹst"
    assert P.misaki_us("D EH1 Z ER0 T") == "dˈɛzəɹt"
    assert P.misaki_us("P R IY0 Z EH1 N T") == "pɹizˈɛnt"
    assert P.misaki_us("EH1 V R IY0 W AH2 N") == "ˈɛvɹiwˌʌn"
    assert P.espeak_ipa("tˈɛː") == "tˈeə" and P.espeak_ipa("klˈQz") == "klˈəʊz" and P.espeak_ipa("ˈAʤd") == "ˈeɪdʒd"


@pytest.mark.parametrize("spoken,piper", [
    ("bro look at red already at 1!", "bro look at red already at wun!"),
    ("deadass close, but not worth it", "deadass cloce, but not worth it"),  # (espeak: the verb after "to", "I")
    ("Close the trade, then use your knight", "Cloze the trade, then yooz your knight"),
    ("I read that coming", "I red that coming"), ("a minute chance", "a my newt chance"),
    ("I only have 21 cards", "I only have twenty wun cards"), ("at 2.5 now", "at 2.5 now"), ("10:31", "10:31"),
    ("white's the one winning", "whites the wun winning"), ("yeah we're targeting you", "yair we're targeting you"),
    ("twice in a row bro", "twice in a row bro"), ("I'm content", "I'm contènt"), ("move the robber to desert", "move the robber to dezzert"),
    ("object all you want", "abjekt all you want"), ("I have 100 cards", "I have wun hundred cards"),
    ("121 points", "wun hundred and twenty wun points"), ("200 wood", "200 wood"), ("1,000 roads", "1,000 roads"),
    ("ones and twos", "wuns and twos"), ("someone's turn", "somewun's turn"),
    ("watch my live-stream, a close-up", "watch my live-stream, a close-up"),  # no override inside a compound
    ("at -1 now", "at -1 now"), ("01 wood", "01 wood"), ("minus 1 V P", "minus wun V P"),  # no sign or zero dropped
    ("Polish your roads", "Pollish your roads"), ("I'm close this time", "I'm cloce this time"),
])
def test_piper_gets_respellings_in_place(spoken, piper):
    assert P.for_piper(spoken) == piper


@pytest.mark.skipif(not _HAVE_VCTK, reason="piper or its VCTK voice config is not here")
def test_piper_reads_every_respelling_as_its_reading_and_keeps_the_lines_punctuation():
    """Piper's espeak (the VCTK voice's phonemizer): every respelling gives its reading, every sense left as written is
    espeak's own reading of the word, and on every inventory line the respellings change no stop or pause."""
    from catan_rl.voice import pronounce_audit as A
    phonemize = A.vctk_phonemizer()
    says = [(w, s) for w, h in P.HETERONYMS.items() for s in h.senses.values()]
    says += [(w, f.say) for w, f in P.FIXED.items() if "piper" in f.engines]
    ctxs = [("so {} then", 1), ("to {}", 1), ("the {}", 1), ("I {} it", 1), ("will {}", 1), ("a {}", 1), ("{} the", 0),
            ("you {}", 1), ("it's {}", 1), ("{}", 0), ("my {}", 1), ("we {} now", 1)]
    for w, say in says:  # espeak has context rules of its own ("to desert" is its verb): each reading holds in all
        want = A.broad(A.tok_ipa(say.gb), "gb")
        text = say.piper or w
        for ctx, k in ctxs:
            chunks = " ".join("".join(x) for x in phonemize(ctx.format(text))).split()
            got = A.broad(A.tok_ipa("".join(chunks[k:k + len(text.split())])), "gb")
            assert A.same(got, want), (w, ctx.format(text), A.show(got), A.show(want))
        cap = text[:1].upper() + text[1:]  # a capital at the start of a line or sentence (as for_piper keeps it)
        for ctx, k in (("{} the", 0), ("{}", 0), ("{} it now", 0), ("ok. {} it", 1)):
            chunks = " ".join("".join(x) for x in phonemize(ctx.format(cap))).split()
            got = A.broad(A.tok_ipa(re.sub(r"[.,!?]", "", "".join(chunks[k:k + len(cap.split())]))), "gb")
            assert A.same(got, want), (w, ctx.format(cap), A.show(got), A.show(want))
    for s in I.spoken_lines():
        t = s.spoken
        r = P.for_piper(t)
        if r != t:
            a, b = (" ".join("".join(x) for x in phonemize(x)) for x in (t, r))
            assert [c for c in a if c in ".,!?:;"] == [c for c in b if c in ".,!?:;"], (t, r, a, b)


@pytest.mark.skipif(not _HAVE_VCTK, reason="piper or its VCTK voice config is not here")
def test_piper_reads_each_heteronym_line_as_the_decided_sense():
    """The audit's heteronym lines through Piper: every decided sense comes out (stress aside)."""
    from catan_rl.voice import pronounce_audit as A
    phonemize = A.vctk_phonemizer()
    for line, word, sense in SENSES:
        say = P.HETERONYMS[word].senses[sense]
        got = A.broad(A.tok_ipa(" ".join("".join(x) for x in phonemize(P.for_piper(line)))), "gb")
        want = A.broad(A.tok_ipa(say.gb), "gb")
        assert any(A.same(got[i:i + len(want)], want) for i in range(len(got) - len(want) + 1)), \
            (line, word, sense, A.show(got), A.show(want))


class _FakePiperVoice:
    def __init__(self, espeak_voice):
        self.config = type("C", (), {"espeak_voice": espeak_voice, "speaker_id_map": {"p302": 3}})()
        self.texts = []

    def synthesize(self, text, syn_config=None):
        self.texts.append(text)
        return [type("Chunk", (), {"sample_rate": 22050, "audio_float_array": np.zeros(10, np.float32)})()]


def test_the_engines_apply_the_overrides_inside_synth():
    """Kokoro (both G2Ps) and Piper read the overrides inside ``synth`` (under SYNTH_LOCK); a Piper voice not trained
    on espeak's RP (the phase 2 research voices) gets the text as is."""
    from catan_rl.voice.tts_engines import PiperEngine
    eng = PiperEngine()
    eng._cfg = lambda **k: k
    rp, other = _FakePiperVoice("en-gb-x-rp"), _FakePiperVoice("en-gb-scotland")
    eng._voices = {"en_GB-vctk-medium": rp, "en_GB-alba-medium": other}
    eng.synth("close the trade", tts.Voice("US", "male", (("en_GB-vctk-medium:p302", 1.0),), 1.0, "piper"))
    eng.synth("close the trade", tts.Voice("UK", "female", (("en_GB-alba-medium", 1.0),), 1.0, "piper"))
    assert rp.texts == ["cloze the trade"] and other.texts == ["close the trade"]

    seen = []

    class FakePipe:
        def __call__(self, text, voice=None, speed=1.0):
            seen.append(text)
            return []

    k = tts.KokoroEngine()
    k.g2p = {"a": FakePipe(), "b": FakePipe()}
    for v in ("af_heart", "bf_emma"):
        voice = tts.Voice("US" if v[0] == "a" else "UK", "female", ((v, 1.0),), 1.0)
        k._packs[voice.parts] = object()
        k.synth("this board looks cursed", voice)
    assert seen == ["this board looks [cursed](/kˈɜɹst/)", "this board looks [cursed](/kˈɜːst/)"]


def test_kokoro_never_skips_an_unknown_word(monkeypatch):
    """misaki's espeak fallback is set when KPipeline didn't set it, kept when it did, and a failure is loud."""
    import types
    made = []

    class Fallback:
        def __init__(self, british):
            made.append(british)

    monkeypatch.setitem(sys.modules, "misaki", types.SimpleNamespace(espeak=types.SimpleNamespace(EspeakFallback=Fallback)))
    monkeypatch.setitem(sys.modules, "misaki.espeak", sys.modules["misaki"].espeak)
    g = types.SimpleNamespace(fallback=None)
    P.ensure_fallback(g, british=True)
    assert isinstance(g.fallback, Fallback) and made == [True]
    keep = types.SimpleNamespace(fallback="theirs")
    P.ensure_fallback(keep, british=False)
    assert keep.fallback == "theirs" and made == [True]

    def broken(british):
        raise RuntimeError("no espeak")

    sys.modules["misaki"].espeak.EspeakFallback = broken
    with pytest.raises(RuntimeError):
        P.ensure_fallback(types.SimpleNamespace(fallback=None), british=False)


MISAKI_CHECK = """
import json, sys
from kokoro import KPipeline
from catan_rl.voice import pronounce
out = {}
for lang in "ab":
    pipe = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M", model=False)
    pronounce.ensure_fallback(pipe.g2p, british=lang == "b")
    for line in sys.argv[1:]:
        _, toks = pipe.g2p(pronounce.for_kokoro(line, british=lang == "b"))
        out[lang + "|" + line] = [(t.text, t.phonemes) for t in toks]
print(json.dumps(out, ensure_ascii=False))
"""


@pytest.mark.skipif(not (_HAVE["kokoro"] and _HAVE["misaki"]), reason="kokoro is not installed")
def test_misaki_reads_the_inline_phonemes_and_drops_no_word():
    """Kokoro's G2P (misaki, in a fresh process on its main thread): the tour line gets a one-syllable "cursed", the
    override's phonemes exactly, and no word comes out empty or as ❓ (the espeak fallback reads "deadass")."""
    lines = ["not gonna lie this board looks cursed", "deadass close, but not worth it", "good game no re"]
    r = subprocess.run([sys.executable, "-c", MISAKI_CHECK, *lines], cwd=ROOT, capture_output=True, text=True,
                       timeout=300, env={**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1",
                                         "HF_HUB_OFFLINE": "1"})
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    for key, toks in out.items():
        words = [(t, p) for t, p in toks if re.search(r"[A-Za-z]", t)]
        assert all(p and "❓" not in p for _, p in words), (key, toks)
    assert dict(out["a|not gonna lie this board looks cursed"])["cursed"] == "kˈɜɹst"
    assert dict(out["b|not gonna lie this board looks cursed"])["cursed"] == "kˈɜːst"
    assert dict(out["a|deadass close, but not worth it"])["close"] == "klˈOs"
    assert dict(out["b|good game no re"])["re"] == "ɹˈiː"


MELO_CHECK = """
import json, sys
from catan_rl.voice import pronounce
from mlx_audio.tts.models.melotts import text as T
tok = T._get_tokenizer()
out = {}
for line in sys.argv[1:]:
    norm = pronounce.melo_normalize(line)
    phones, tones, w2p = pronounce.melo_g2p(norm)
    _, words = pronounce.melo_parts(norm)
    out[line] = {"norm": norm, "pieces": len(tok.tokenize(norm)), "phones": phones, "w2p": w2p,
                 "words": [(w.word, w.phones, w.source) for w in words]}
pronounce.install_melo()
out["installed"] = [T.g2p is pronounce.melo_g2p, T.text_normalize is pronounce.melo_normalize]
pronounce.install_melo()
out["twice"] = T.text_normalize("we love 6s")
print(json.dumps(out))
"""


@pytest.mark.skipif(not (_HAVE["mlx_audio"] and _HAVE["g2p_en"] and _cached("bert-base-uncased", "vocab.txt")),
                    reason="MeloTTS's front end (or its BERT tokenizer) is not here")
def test_melotts_front_end_keeps_contractions_the_y_sound_and_bert_alignment():
    """MeloTTS's fixed front end (in a fresh process: it imports MLX): a contraction is one word, "you" keeps its y,
    CMUdict is found, the line's heteronyms and the fixed readings apply, "6s" is "sixes", and the phones per BERT
    piece still add up (the model's BERT features need one count per piece, plus the two ends)."""
    lines = ["I'm gonna close the trade, y'all... don't you dare?!", "you know your yes yet year", "read the room",
             "good game no re", "we love 6s", "ok your roads are kinda long", "this board looks cursed",
             "watch my live-stream", "putting the robber there", "even my personal best"]
    r = subprocess.run([sys.executable, "-c", MELO_CHECK, *lines], cwd=ROOT, capture_output=True, text=True,
                       timeout=300, env={**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1",
                                         "HF_HUB_OFFLINE": "1"})
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["installed"] == [True, True] and out["twice"] == "we love sixes"
    for line in lines:
        o = out[line]
        assert "UNK" not in o["phones"] and len(o["w2p"]) == o["pieces"] + 2 and sum(o["w2p"]) == len(o["phones"])
    words = {line: {w: (" ".join(ph), src) for w, ph, src in out[line]["words"]} for line in lines}
    first = words[lines[0]]
    assert first["i'm"] == ("ay m", "cmu") and first["don't"] == ("d ow n t", "cmu") and first["y'all"][0] == "y ao l"
    assert first["close"] == ("k l ow z", "override")
    assert words[lines[1]]["you"] == ("y uw", "cmu") and words[lines[1]]["your"][0].startswith("y")
    assert words["read the room"]["read"] == ("r iy d", "override")
    assert words["good game no re"]["re"] == ("r iy", "override")
    assert words["we love 6s"]["sixes"][0] == "s ih k s ih z"
    assert words["ok your roads are kinda long"]["kinda"] == ("k ay n d ah", "override")
    assert words["this board looks cursed"]["cursed"] == ("k er s t", "override")
    assert words["watch my live-stream"]["live-stream"] == ("l ay v s t r iy m", "cmu")  # a compound: no override
    assert words["putting the robber there"]["putting"] == ("p uh t ih ng", "override")
    assert words["even my personal best"]["even"] == ("iy v ah n", "override")  # not CMUdict's short i
    assert words["even my personal best"]["personal"] == ("p er s ah n ah l", "override")


def test_the_audit_takes_misakis_article_keeps_weak_forms_short_and_guessed_words_from_espeak():
    """The audit's references and rules (docs/voice.md, VA8d deviations): misaki's "a" is its code's article ɐ as
    well as the letter; a weak form never adds a vowel; a word Kokoro's British G2P guessed through espeak isn't
    vouched for by espeak, the British reference (it goes to the hand table)."""
    pytest.importorskip("g2p_en")
    pytest.importorskip("misaki")
    pytest.importorskip("piper")
    from catan_rl.voice import pronounce_audit as A
    refs = A.Refs()
    assert A.judge("a", A.broad(A.tok_ipa("ɐ"), "us"), "us", None, refs, "kokoro-us")[0] == "ok"
    of = A.broad(A.tok_ipa("ʌv"), "us")
    assert A.weak_ok("of", A.broad(A.tok_ipa("əv"), "us"), of)
    assert not A.weak_ok("of", A.broad(A.tok_ipa("əvə"), "us"), of)
    assert A.accepted("robbed", "gb", None, refs, "kokoro-gb")[1] == "single"
    forms, kind, _ = A.accepted("robbed", "gb", None, refs, "kokoro-gb:espeak")
    assert kind == "own" and forms == A.hand_forms("robbed", "gb")


class _FakeMX:
    """mlx.core's memory calls, recorded."""

    def __init__(self):
        self.calls, self.cache, self.memory = [], 0, 0
        self.metal = type("Metal", (), {})()
        self.metal.set_wired_limit = self.set_wired_limit

    def set_cache_limit(self, n):
        self.calls.append(("cache", n))
        old, self.cache = self.cache, n
        return old

    def set_memory_limit(self, n):
        self.calls.append(("memory", n))
        old, self.memory = self.memory, n
        return old

    def get_memory_limit(self):
        return self.memory

    def set_wired_limit(self, n):
        self.calls.append(("wired", n))
        return 0


def test_mlx_memory_is_capped_and_the_wired_limit_is_never_raised():
    """The PM's memory-safety fix (2026-12-15 00:45): a process running an MLX voice caps MLX's buffer cache at 256 MB
    and its memory at 2 GB, sets the wired limit to MLX's default 0 once, and from then on a library's
    set_wired_limit (mlx-lm's and mlx-audio's ``wired_limit`` helpers), by either name, never reaches MLX."""
    mx = _FakeMX()
    caps = tts.cap_mlx_memory(mx)
    assert caps == {"cache_limit": 256 << 20, "memory_limit": 2 << 30, "wired_limit": 0}
    assert mx.calls == [("cache", 256 << 20), ("memory", 2 << 30), ("wired", 0), ("cache", 256 << 20)]
    old = mx.set_wired_limit(12 << 30)  # what wired_limit() asks for: the GPU's recommended working set
    mx.metal.set_wired_limit(12 << 30)
    mx.set_wired_limit(old)
    assert tts.cap_mlx_memory(mx) == caps and len(mx.calls) == 4  # nothing more reached MLX; capped once


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="MLX is not here")
def test_the_mlx_sidecar_caps_its_memory_and_logs_it_every_25_lines(capfd):
    """The fake MLX backend in a real sidecar child (MLX imported and capped, no model): the ready message reports the
    caps, and the child logs its memory (macOS footprint, MLX's cache) on stderr after every 25 lines."""
    eng = tts.SidecarEngine(backend="fake-mlx")
    eng.load()
    try:
        assert eng.info["mlx"] is True
        assert eng.info["mlx_caps"] == {"cache_limit": 256 << 20, "memory_limit": 2 << 30, "wired_limit": 0}
        v = tts.Voice("US", "female", (("af_heart", 1.0),), 1.0)
        for k in range(26):
            assert len(eng.synth(f"line {k}", v)) > 0
    finally:
        eng.close()
    err = capfd.readouterr().err
    logs = [x for x in err.splitlines() if "TTS fake-mlx" in x and "25 lines" in x]
    assert len(logs) == 1 and '"footprint"' in logs[0] and '"mlx_cache"' in logs[0], err[-2000:]


# ---------------------------------------------------------------- the service
def test_the_cache_key_changes_with_the_pronunciation_version(monkeypatch):
    svc = tts.TTSService(tts.FakeEngine())
    v = tts.Voice("US", "female", (("af_heart", 1.0),), 1.0)
    before = svc.key("g", 1, "hi", v)
    monkeypatch.setattr(P, "VERSION", P.VERSION + "x")
    assert svc.key("g", 1, "hi", v) != before


def test_words_outside_the_audited_lexicon_are_counted_per_game_in_the_log(caplog):
    svc = tts.TTSService(tts.FakeEngine()).start()
    assert svc.ready.wait(10)
    v = tts.Voice("US", "female", (("af_heart", 1.0),), 1.0)
    with caplog.at_level(logging.INFO, logger=tts.log.name):
        for i, (gid, text) in enumerate([("g1", "yeet the robber at red"), ("g1", "yeet again"),
                                         ("g2", "wood for a wood?")]):
            assert svc.audio(gid, i, text, v) is not None
    assert svc.unaudited("g1") == {"yeet": 2} and svc.unaudited("g2") == {}
    assert svc.counts["unaudited"] == 2
    logged = [r.getMessage() for r in caplog.records if "outside the audited lexicon" in r.getMessage()]
    assert len(logged) == 2 and "yeet" in logged[-1] and "2 so far in this game" in logged[-1]


def test_the_audited_lexicon_is_the_inventorys():
    """``pronounce_lexicon.WORDS`` is every word of the audit's inventory. If this fails, the bots can say new words:
    rerun the audit (scripts/va8d_audit.py g2p, then compare: 100% in every engine, fixing what fails), then write the
    lexicon (scripts/va8d_audit.py lexicon)."""
    from catan_rl.voice.pronounce_lexicon import WORDS
    words = set(I.lexicon())
    assert not words - WORDS, f"words the audit never checked: {sorted(words - WORDS)[:40]}"
    assert WORDS == words
    assert I.words("we love 6s at 8 V P, I'm in") == ["we", "love", "6s", "at", "8", "V", "P", "I'm", "in"]


def test_overrides_add_under_5_ms_per_line():
    """Spec VA8d: Kokoro's and Piper's overrides over every inventory line (MeloTTS's is timed by the audit, in its own
    process): p99 under 5 ms."""
    lines = [s.spoken for s in I.spoken_lines()]
    for f in (lambda t: P.for_kokoro(t, british=False), lambda t: P.for_kokoro(t, british=True), P.for_piper):
        ts = []
        for t in lines:
            t0 = time.perf_counter()
            f(t)
            ts.append(time.perf_counter() - t0)
        assert np.percentile(ts, 99) < 0.005, np.percentile(ts, 99)
