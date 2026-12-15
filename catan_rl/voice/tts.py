"""Bot lines out loud (Spec VA8): local Kokoro-82M voices for the chat, one WAV per line.

What is said: ``speakable(text)``, the served line through a fixed table of texting forms ("u" -> "you", "rn" ->
"right now", "im" -> "I'm") plus tested rules: a stretched word loses its stretch ("gooo" -> "go"), an all-caps line
is read in lowercase with an exclamation mark, and (Spec VA8d) a few forms are read from their neighbours ("were
cooked" is "we're cooked", "ya this is scary" is "yeah"), numbers and symbols are spelled the way they're said ("2:1"
"two to one", "+1" "plus one", "8vp" "8 V P") and an emphatic word ("aGAIN") is read as a word. It is a
pure function of the served text, so no profile, game state or hidden card can reach the audio. Swears are never
expanded ("wtf" stays as written). Each engine then reads it with its pronunciation overrides (``pronounce.py``:
heteronyms by context, a few fixed words), applied inside the engine's ``synth``.

Who says it: each bot's voice for the game (``game_voices``). The American family (General American, New York,
Canadian) gets Kokoro's American voices and British (London) its British ones; the gender comes from the profile.
Each bot gets a base voice or a blend of two (same family and gender), drawn jointly per game from the voice RNG, so a
game never has the same voice twice and no two bots share a component. Speed comes from the profile's coarse rate
(the 0.05 steps the browser already gets), mapped to 0.85-1.15. No pitch shift (it would cost quality).

Serving: ``start_tts()`` (the web server's main only, like the reply model, so tests never load a model) loads the
engine named by env ``CATAN_TTS`` in a background thread: ``off`` (the default since the VA8 gates failed under the
shared machine's load; docs/voice.md), ``kokoro`` (the ``kokoro`` package, PyTorch on the CPU: the voices),
``kokoro-sidecar`` (the same voices on the Apple GPU: Kokoro on MLX in its own process, catan_rl/voice/tts_sidecar.py,
so TTS brings no MLX into the server process and the reply model can stay on; phase 1b), ``kokoro-mlx`` (mlx-audio in
the server process; only with the reply model and LLM voice off) or ``fake`` (a test tone, no model). ``TTSService.attach(session)`` makes
every new bot line go to the synthesis queue right after it is created (one model per process, one worker thread, a
lock around the model). Audio is cached by game, line id and voice, in memory and as WAV files under env
``CATAN_TTS_CACHE`` (default ``runs/VA8/tts_cache``). The endpoint ``GET /api/games/<id>/tts/<line_id>``
(catan_rl/web/app.py) waits at most ``WAIT_S`` for a line's audio. Anything missing (no package, no model, an error, a
slow line) means no audio for that line, and the browser shows it with text timing. TTS is output only: it reads
finished chat lines and never touches the game.
"""
from __future__ import annotations

import atexit
import functools
import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import selectors
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import wave
import weakref
import zlib
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Tuple

import numpy as np

from catan_rl.voice import pronounce
from catan_rl.voice.profile import DEFAULT_ACCENTS, VoiceProfile, canonical_accent, voice_rng

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "runs" / "VA8" / "tts_cache"
SAMPLE_RATE = 24_000
WAIT_S = 2.0  # the endpoint waits at most this long for a line's audio
MAX_PENDING = 24  # queued prefetches beyond this drop the oldest (the browser skips old lines too; a request re-queues)
MEM_LINES = 64  # recent WAVs kept in memory (the disk cache holds the rest)
TIMELINE = 2000  # recent synthesized lines kept for stats and the prefetch gate
DEFAULT_ENGINE = "off"  # VA8's prefetch and loaded-latency checks failed on the shared M4 (docs/voice.md): opt-in
AFTER_MAX_S = 300.0  # the longest the engine waits for the reply model to finish loading first
LOAD_TRIES = 2

# ---------------------------------------------------------------------------------------------- speech text
# Texting forms in the bots' lines (template pools, reply templates, model replies) -> what a person says out loud.
# Whole words, any case. Left out on purpose: real words that a texting form collides with and that already sound
# right ("its", "lets", "hell", "wed"), and swears ("wtf", "af"): the audio never says a swear the served text does not
# spell out. "ill" and "id" are "I'll" and "I'd" in the bots' lines; Spec VA8d's ``_in_context`` keeps "ill" after
# "feel", "is" and the like, and reads "my id" as "I D" (it also decides "were", "well", "shell" and "ya").
SPEECH_TABLE: Dict[str, str] = {
    # pronouns and contractions typed without the apostrophe
    "u": "you", "ur": "your", "urself": "yourself", "r": "are", "yall": "y'all",
    "im": "I'm", "ive": "I've", "ill": "I'll", "id": "I'd", "ull": "you'll", "youre": "you're", "youll": "you'll",
    "youve": "you've", "dont": "don't", "doesnt": "doesn't", "didnt": "didn't", "cant": "can't", "wont": "won't",
    "isnt": "isn't", "wasnt": "wasn't", "arent": "aren't", "werent": "weren't", "aint": "ain't", "havent": "haven't",
    "hasnt": "hasn't", "shouldnt": "shouldn't", "couldnt": "couldn't", "wouldnt": "wouldn't", "thats": "that's",
    "whats": "what's", "whos": "who's", "theres": "there's", "heres": "here's", "hes": "he's", "shes": "she's",
    "theyre": "they're", "whyd": "why'd", "whatd": "what did", "what'd": "what did", "hows": "how's",
    "wheres": "where's",
    # texting abbreviations
    "rn": "right now", "ngl": "not gonna lie", "tbh": "to be honest", "idk": "I don't know", "imo": "in my opinion",
    "fr": "for real", "btw": "by the way", "jk": "just kidding", "np": "no problem", "pls": "please",
    "plz": "please", "ty": "thanks", "thx": "thanks", "nvm": "never mind", "omg": "oh my god",
    "smh": "shaking my head", "tho": "though", "cuz": "because", "bc": "because", "ofc": "of course",
    "cmon": "come on", "ight": "alright", "ez": "easy", "gl": "good luck", "glhf": "good luck, have fun",
    "gg": "good game", "ggs": "good games", "wp": "well played",
    "lol": "haha", "lmao": "haha", "lmfao": "haha", "rofl": "haha",
    # stretched words the stretch rule leaves alone (it only shortens runs of 3+ letters), and texting spellings
    "heyy": "hey", "hii": "hi", "hm": "hmm", "targetted": "targeted", "targetting": "targeting",
}
# Spec VA8d: texting forms the pronunciation audit found (Piper read "vs" as "V S"; every engine read "urs" as "erz").
# Kept apart from VA8's table, which its tests record as is.
SPEECH_TABLE_VA8D: Dict[str, str] = {"urs": "yours", "vs": "versus", "vp": "V P", "vps": "V P's"}
# A stretched run of 3+ letters becomes one letter ("gooo" -> "go", "nooo" -> "no"), or two when that makes one of
# these words ("goood" -> "good", not "god"; "woooood" -> "wood"). Reply-model lines can stretch any word.
DOUBLE_WORDS = frozenset((
    "good", "cool", "wood", "sheep", "feel", "see", "seen", "free", "sheesh", "too", "boo", "keep", "need", "soon",
    "look", "sleep", "week", "sweet", "three", "agree", "been", "all", "well", "hell", "still", "will", "off", "kill",
    "yeet", "beef", "loot", "pool", "shoot", "fool", "tool", "book", "moon", "noon", "food", "mood", "deep", "beer",
    "tree", "feet", "meet", "speed", "bless", "less", "mess", "chill", "ill",
))
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
_STRETCH = re.compile(r"([a-z])\1{2,}")
# Spec VA8d: the words speakable reads, and numbers, which pass as they are but are context ("3 were stolen" keeps
# "were"); an acronym's plural ("DMs", "NPCs") keeps its capitals (no emphasis rule).
_SPEAK_TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|\d+")
_ACRONYM_PLURAL = re.compile(r"[A-Z]{2,}s")
# Spec VA8d: numbers and symbols, before the words. "2:1" is a ratio ("two to one"), "+1" is "plus one", "-1" is
# "minus one", "8vp" is "8 V P". ("6s" stays: Kokoro and Piper say "sixes", and MeloTTS's front end reads it so too.)
_RATIO = re.compile(r"(?<![\w:])([1-9]):([1-9])(?![\w:])")
_PLUS = re.compile(r"(?<![\w+])\+(\d+)")
_MINUS = re.compile(r"(?<![\w+\-−])[-−](\d+)")
_NUM_VP = re.compile(r"\b(\d+)\s*(vps?)\b", re.IGNORECASE)
# Spec VA8d: texting forms whose reading depends on the words around them ("were cooked" is "we're cooked", "you were"
# stays "were"; "see ya" stays "ya", "ya this is scary" is "yeah"). Lowercased, stretched words shortened. Where a
# line could mean either, the word stays as written.
_OPENERS = frozenset("ok okay yeah yea yes no nah so and but oh lol lmao haha dude bro bruh bruv mate eh yo man guys "
                     "alright ngl tbh honestly deadass bud fuck damn shit ugh hmm then now cause cuz because if when "
                     "welp anyway fr gg wait look listen hey um uh".split())
_SUBJECT_NEXT = frozenset("you u they we he she it i there these those the red blue orange white ya yall y'all your ur "
                          "my his her their our both any".split())
# "well" is "we'll" only before these verbs, which rarely start an order after an interjection ("well have fun with
# that", "well go ahead then", "well never mind" stay "well")
_WILL_VERBS = frozenset("see be win lose need survive manage crush beat handle".split())
_YA_YOU_PREV = frozenset("see told tell got love thank thanks bet catch get beat rob robbed hit help need want "
                         "show miss hate owe give take let hear heard bless warn warned ask asked make made call "
                         "called saw seen meet met trust believe block blocked hurt kill killed screw screwed at to "
                         "for with about of from than like are were did do does can will would could should have "
                         "don't didn't doesn't won't can't gotcha remind reminded pay paid watch watching beats carry "
                         "carried feel".split())
# "ya" is "yeah" only where it opens a clause and the line ends there or a new clause starts after it ("ya this is
# getting scary", "ya ok", "ya, sure"); "ya know", "ya good?", "ya legend", "ya sure about that" stay "ya"
_YA_YEAH_NEXT = frozenset("i i'm i'll i'd i've we we're we'll we've you you're you'll you've he he's she she's they "
                          "they're it it's its this that that's thats there there's these those the a an my our no "
                          "nah ok okay lol lmao haha red blue orange white right true fair same exactly totally deal "
                          "but and so yeah yep".split())
_ILL_PREV = frozenset("feel feeling felt feels looks looking get gets getting got fell falls fall is was that's "
                      "thats been be are mentally terminally critically seriously an the of very".split())
_ID_PREV = frozenset("my your ur his her their our the an player game user photo student".split())
_LOOKERS = frozenset("i you u we they ya yall y'all all both".split())  # "you look ill"; "look ill take it" is I'll


def _unstretch(low: str) -> str:
    two = _STRETCH.sub(r"\1\1", low)
    return two if two in DOUBLE_WORDS else _STRETCH.sub(r"\1", low)


def _in_context(low: str, prev: str, nxt: str, opens: bool, prev2: str = "") -> Optional[str]:
    """A texting form read from its neighbours (``prev2``: the word before ``prev``; ``opens``: it starts a clause),
    or None when it isn't one."""
    if low == "ya":  # "yeah" only where it opens a clause and a new one starts after it; "see ya", "ya know" stay
        return "yeah" if opens and prev not in _YA_YOU_PREV and (not nxt or nxt in _YA_YEAH_NEXT) else "ya"
    if low == "were":  # "were cooked" is "we're cooked"; "were you robbed?", "were 2 enough?" stay
        return "we're" if opens and nxt and nxt not in _SUBJECT_NEXT and not nxt.isdigit() else "were"
    if low in ("well", "shell"):
        return ("we'll" if low == "well" else "she'll") if opens and nxt in _WILL_VERBS else low
    if low == "ill":
        return "ill" if prev in _ILL_PREV or (prev == "look" and prev2 in _LOOKERS) else "I'll"
    if low == "id":
        return "I D" if prev in _ID_PREV else "I'd"
    return None


def _speak_words(t: str) -> str:
    ms = list(_SPEAK_TOKEN.finditer(t))
    lows = [_unstretch(m.group(0).lower()) for m in ms]
    out, last = [], 0
    for k, m in enumerate(ms):
        w = m.group(0)
        low = w.lower()
        if low != w and not _ACRONYM_PLURAL.fullmatch(w) \
                and ((w.upper() == w and len(w) >= 2) or any(ch.isupper() for ch in w[1:])):
            w = low  # an all-caps or emphatic word ("NO", "aGAIN") is read as a word, never spelled out
        low = lows[k]
        before = t[ms[k - 1].end():m.start()] if k else ""
        after = t[m.end():ms[k + 1].start()] if k + 1 < len(ms) else ""
        prev = lows[k - 1] if k and not re.search(r"[,.!?;:]", before) else ""
        nxt = lows[k + 1] if k + 1 < len(ms) and not re.search(r"[,.!?;:]", after) else ""
        prev2 = lows[k - 2] if prev and k >= 2 and not re.search(r"[,.!?;:]", t[ms[k - 2].end():ms[k - 1].start()]) \
            else ""
        said = _in_context(low, prev, nxt, opens=not prev or prev in _OPENERS, prev2=prev2)
        if said is None:
            said = SPEECH_TABLE.get(low, SPEECH_TABLE_VA8D.get(low))
        if said is None:
            if low != w.lower():
                w = low  # a stretched word ("gooo" -> "go")
            said = "I" + low[1:] if low == "i" or low.startswith("i'") else w
        out += [t[last:m.start()], said]
        last = m.end()
    return "".join(out) + t[last:]


def speakable(text: str) -> str:
    """What a served chat line sounds like: a pure function of the line's text (nothing else is read)."""
    t = " ".join(unicodedata.normalize("NFKC", str(text)).split())
    letters = [ch for ch in t if ch.isalpha()]
    shout = len(letters) >= 3 and all(ch.isupper() for ch in letters)
    t = _RATIO.sub(r"\1 to \2", t)
    t = _PLUS.sub(r"plus \1", t)
    t = _MINUS.sub(r"minus \1", t)
    t = _NUM_VP.sub(r"\1 \2", t)
    t = _speak_words(t)
    if shout:
        t = re.sub(r"[.\s]*$", "", t)
        if t and t[-1] not in "!?":
            t += "!"
    return t.strip()


# ---------------------------------------------------------------------------------------------- voices
TTS_STREAM = 0x545453  # "TTS": the voice-RNG stream of the per-game voice draw (profile.py uses 1-5, the director 6)
# Kokoro-82M's English voices kept for the game: overall grade C or better in the model card's VOICES.md, minus the
# novelty voices (af_nicole is a whispered ASMR voice; am_santa is graded D-). docs/voice.md lists every grade.
VOICE_POOL: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("US", "female"): ("af_heart", "af_bella", "af_aoede", "af_kore", "af_sarah", "af_alloy", "af_nova"),
    ("US", "male"): ("am_fenrir", "am_michael", "am_puck"),
    ("UK", "female"): ("bf_emma", "bf_isabella"),
    ("UK", "male"): ("bm_george", "bm_fable"),
}
VOICE_GRADE = {"af_heart": "A", "af_bella": "A-", "af_aoede": "C+", "af_kore": "C+", "af_sarah": "C+", "af_alloy": "C",
               "af_nova": "C", "am_fenrir": "C+", "am_michael": "C+", "am_puck": "C+", "bf_emma": "B-",
               "bf_isabella": "C", "bm_george": "C", "bm_fable": "C"}
GRADE_WEIGHT = {"A": 4.0, "A-": 3.5, "B-": 2.5, "C+": 2.0, "C": 1.5}  # better-graded voices are drawn more often
ALL_VOICES = tuple(v for pool in VOICE_POOL.values() for v in pool)
P_BLEND = 0.5  # a bot gets a blend of two voices this often (when its group has voices to spare)
BLEND_W = (0.5, 0.6, 0.7)  # the first voice's share in a blend
SPEED_MIN, SPEED_MAX, SPEED_SLOPE = 0.85, 1.15, 0.6
# Spec VA8c: the voices Yash picked from the accent tour for accent set v2 ((accent, gender) -> (engine, voice)); one
# voice each, so set v2 has at most one such bot per game. Licences in docs/voice.md and web/ASSETS.md.
ACCENT_VOICES: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("New York", "female"): ("piper", "en_GB-vctk-medium:p297"),  # VCTK p297, CC-BY 4.0
    ("Canadian", "male"): ("piper", "en_GB-vctk-medium:p302"),  # VCTK p302, CC-BY 4.0
    ("Australian", "male"): ("piper", "en_GB-vctk-medium:p326"),  # VCTK p326, CC-BY 4.0
    ("Australian", "female"): ("melo", "EN-AU"),  # MeloTTS English EN-AU, MIT
}


@dataclass(frozen=True)
class Voice:
    family: str  # "US" or "UK"
    gender: str  # "female" or "male"
    parts: Tuple[Tuple[str, float], ...]  # (Kokoro voice, share): one voice, or a blend of two
    speed: float
    engine: str = "kokoro"  # VA8c: "piper" or "melo" for set v2's accent voices (``parts`` then names that voice)
    fallback: Optional["Voice"] = None  # VA8c: the bot's Kokoro voice, used when that engine is missing or fails

    @property
    def lang(self) -> str:
        """Kokoro's language code: "a" American English, "b" British English."""
        return "a" if self.family == "US" else "b"

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(n for n, _ in self.parts)

    @property
    def mix(self) -> str:
        return "+".join(n if len(self.parts) == 1 else f"{n}*{w:g}" for n, w in self.parts)

    @property
    def key(self) -> str:
        return f"{self.mix}@{self.speed:g}" if self.engine == "kokoro" else f"{self.engine}:{self.mix}@{self.speed:g}"


def speed_for(profile: VoiceProfile) -> float:
    """Kokoro speed from the profile's coarse rate (the 0.05 steps the browser already has, so the audio's pace
    reveals nothing more about the voice RNG)."""
    coarse = float(profile.summary()["rate"])
    return round(min(SPEED_MAX, max(SPEED_MIN, 1.0 + SPEED_SLOPE * (coarse - 1.0))), 3)


def _take(rng: np.random.Generator, pool: List[str]) -> str:
    w = np.array([GRADE_WEIGHT[VOICE_GRADE[v]] for v in pool], dtype=float)
    return pool.pop(int(rng.choice(len(pool), p=w / w.sum())))


def _spare_blend(rng: np.random.Generator, g: Tuple[str, str], used: set) -> Tuple[Tuple[str, float], ...]:
    """A blend of the group's voices that no bot of the game has yet (only for games saved before VA2, which can have
    3 bots in a group with 2 voices)."""
    pool = VOICE_POOL[g]
    options = [((a, w), (b, round(1.0 - w, 2))) for i, a in enumerate(pool) for b in pool[i + 1:] for w in BLEND_W]
    free = [o for o in options if Voice(g[0], g[1], o, 1.0).mix not in used]
    return free[int(rng.integers(len(free)))]


def assign_voices(rng: np.random.Generator, profiles: Mapping[str, VoiceProfile],
                  accents: str = DEFAULT_ACCENTS) -> Dict[str, Voice]:
    """One game's voices: bots grouped by (family, gender) in seat order; each takes a base voice or a blend of two from
    its group's pool, never a voice another bot of the game already uses (a blend only when enough voices are left for
    the group's later bots). Fixed draw order (groups sorted, bots by seat). A group with more bots than voices (only in
    games saved before VA2) gives its extra bots blends no other bot has. In accent set v2 (VA8c) a New York, Canadian
    or Australian bot then speaks in its accent's voice (``ACCENT_VOICES``), with the Kokoro voice it drew as its
    fallback, so the Kokoro draw is the same as in v1 and every fallback is a voice no other bot of the game has."""
    groups: Dict[Tuple[str, str], List[str]] = {}
    for c in sorted(profiles, key=lambda c: (profiles[c].seat, c)):
        groups.setdefault((profiles[c].family, profiles[c].gender), []).append(c)
    out: Dict[str, Voice] = {}
    for g in sorted(groups):
        pool, bots = list(VOICE_POOL[g]), groups[g]
        used: set = set()
        for k, c in enumerate(bots):
            later = len(bots) - k - 1
            blend = bool(rng.random() < P_BLEND) and len(pool) >= 2 + later
            if not pool:
                parts: Tuple[Tuple[str, float], ...] = _spare_blend(rng, g, used)
            elif blend:
                first, second = _take(rng, pool), _take(rng, pool)
                w = BLEND_W[int(rng.integers(len(BLEND_W)))]
                parts = ((first, w), (second, round(1.0 - w, 2)))
            else:
                parts = ((_take(rng, pool), 1.0),)
            out[c] = Voice(g[0], g[1], parts, speed_for(profiles[c]))
            used.add(out[c].mix)
    if accents == "v2":
        for c in sorted(out):
            ev = ACCENT_VOICES.get((canonical_accent(profiles[c].accent_label), profiles[c].gender))
            if ev is not None:
                k = out[c]
                out[c] = Voice(k.family, k.gender, ((ev[1], 1.0),), k.speed, engine=ev[0], fallback=k)
    return out


def game_voices(seed: int, profiles: Mapping[str, VoiceProfile], accents: str = DEFAULT_ACCENTS) -> Dict[str, Voice]:
    """The bots' voices in the game with this seed (``profiles``: colour -> the bot's voice profile; ``accents``: the
    game's accent set)."""
    return assign_voices(voice_rng(TTS_STREAM, int(seed)), profiles, accents)


# ---------------------------------------------------------------------------------------------- audio
TARGET_RMS = 0.08  # about -22 dBFS over the voiced part: every voice and line at the same loudness
PEAK = 0.89  # -1 dBFS: a loud line is turned down, never clipped
FRAME_S, ACTIVE_DB, PAD_S, FADE_S = 0.02, 35.0, 0.08, 0.008


def _frames_db(x: np.ndarray, sr: int) -> np.ndarray:
    n = max(1, int(sr * FRAME_S))
    k = len(x) // n
    if k == 0:
        return np.array([-120.0])
    e = np.sqrt(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(e)


def finish(x: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Trim leading and trailing silence (keeping a short pad), set the voiced loudness to ``TARGET_RMS``, keep the peak
    at or under ``PEAK``, and fade the ends (no clicks)."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1))
    if not len(x) or not np.any(x):
        return x
    db = _frames_db(x, sr)
    n = max(1, int(sr * FRAME_S))
    on = np.flatnonzero(db > db.max() - ACTIVE_DB)
    pad = int(sr * PAD_S)
    x = x[max(0, on[0] * n - pad): min(len(x), (on[-1] + 1) * n + pad)]
    db = _frames_db(x, sr)
    act = db[db > db.max() - ACTIVE_DB]
    rms = float(np.sqrt(np.mean((10.0 ** (act / 20.0)) ** 2)))
    x = x * (TARGET_RMS / max(rms, 1e-6))
    peak = float(np.abs(x).max())
    if peak > PEAK:
        x = x * (PEAK / peak)
    f = min(len(x) // 2, int(sr * FADE_S))
    if f:
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        x[:f] *= ramp
        x[-f:] *= ramp[::-1]
    return x.astype(np.float32)


def wav_bytes(x: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    pcm = (np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0) * 32767.0).round().astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def read_wav(data: bytes) -> Tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32767.0
    return x, sr


def audio_report(x: np.ndarray, sr: int, text: str = "") -> Dict[str, Any]:
    """Objective checks on one line's audio (Spec VA8: no clipping, no long silences, a plausible length, loudness)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    db = _frames_db(x, sr)
    act = db > db.max() - ACTIVE_DB
    gap, longest = 0, 0
    for a in act:
        gap = 0 if a else gap + 1
        longest = max(longest, gap)
    voiced = db[act]
    words = len(_WORD.findall(text))
    dur = len(x) / sr
    return {"duration_s": round(dur, 3), "sample_rate": sr, "peak": round(float(np.abs(x).max()), 4),
            "clipped": int(np.sum(np.abs(x) >= 0.999)),
            "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean((10.0 ** (voiced / 20.0)) ** 2)) + 1e-12)), 2),
            "longest_silence_s": round(longest * FRAME_S, 3), "words": words,
            "words_per_min": round(60.0 * words / dur, 1) if dur > 0 else None}


# ---------------------------------------------------------------------------------------------- engines
# One lock for every engine call in the process (Spec VA8c, after the crashes of 2026-12-13): every ``load`` and
# ``synth`` of every engine (with its G2P: spaCy, for Kokoro) runs one at a time, whoever calls it (the service's
# worker, a script, a test), and at interpreter exit the lock is taken for good before any library's ``atexit`` hook
# runs. spaCy's blis registers ``bli_finalize`` with atexit; a line still synthesizing on the daemon worker then read
# the freed blis context (SIGSEGV in ``bli_gemmsup``; docs/voice.md, VA8c deviations).
SYNTH_LOCK = threading.RLock()
FREEZE_WAIT_S = 30.0  # at exit, the longest wait for the engine call in progress (a sidecar line times out at 30 s)
_FROZEN = False  # the interpreter is exiting: no engine call starts
_HELD = False  # the exiting thread holds SYNTH_LOCK for good
_GAVE_UP = False  # the call in progress outlasted FREEZE_WAIT_S: the exit goes on without waiting again
_SIDECARS: "weakref.WeakSet[Any]" = weakref.WeakSet()  # every SidecarEngine of the process, for the freeze


class EngineDown(RuntimeError):
    """The engine can make no more audio (a sidecar out of restarts, or the interpreter exiting): text-only."""


def _freeze_synthesis() -> None:
    """Interpreter exit, before the libraries' exit hooks: wait for the engine call in progress, then keep the lock, so
    no engine runs while those hooks tear the libraries down. It acts once, whichever of its two hooks runs first.
    Sidecars are killed first (SIGKILL; they keep no state): a sidecar's line or start in progress then fails at once
    instead of being waited for. A Ctrl-C during the wait (a second one, as people press when an exit stalls) leaves at
    once through ``os._exit``, skipping the exit hooks: running them now would free state the call in progress still
    uses."""
    global _FROZEN, _HELD, _GAVE_UP
    _FROZEN = True
    if _HELD or _GAVE_UP:
        return
    try:
        for eng in list(_SIDECARS):
            try:
                eng.close()
            except Exception:  # noqa: BLE001 - one that can't be killed is waited for, like any engine call
                pass
        _HELD = SYNTH_LOCK.acquire(timeout=FREEZE_WAIT_S)  # never released: the daemon worker starts no other call
    except KeyboardInterrupt:
        os._exit(130)
    _GAVE_UP = not _HELD


def _guard_exit_hooks() -> None:
    """Register the freeze with atexit again, now that the libraries loaded so far have registered their exit hooks:
    atexit runs the last one registered first, so the freeze runs before theirs. threading's hook below runs earlier
    still, but an exit hook that threading runs before it can stop threading's list (one raising, or a Ctrl-C inside
    one); this one still runs. Called after each engine load."""
    atexit.unregister(_freeze_synthesis)
    atexit.register(_freeze_synthesis)


try:  # threading's exit hooks run when the main thread ends: before non-daemon threads are joined and before atexit
    threading._register_atexit(_freeze_synthesis)  # type: ignore[attr-defined]
except (AttributeError, RuntimeError):  # pragma: no cover - CPython before 3.9
    atexit.register(_freeze_synthesis)


def _serialized(f: Callable[..., Any], load: bool = False) -> Callable[..., Any]:
    @functools.wraps(f)
    def call(*args: Any, **kwargs: Any) -> Any:
        while not SYNTH_LOCK.acquire(timeout=0.25):
            if _FROZEN:  # exiting: no more engine calls, and no thread left waiting on the lock for ever
                raise EngineDown("the interpreter is exiting")
        try:
            if _FROZEN:
                raise EngineDown("the interpreter is exiting")
            out = f(*args, **kwargs)
        finally:
            SYNTH_LOCK.release()
        if load:
            _guard_exit_hooks()
        return out
    call._serialized = True  # type: ignore[attr-defined]
    return call


class Engine:
    """Text -> float32 mono samples at ``sample_rate``. ``load`` runs once, on the service's worker thread. Every
    subclass's ``load`` and ``synth`` run under ``SYNTH_LOCK`` (wrapped when the class is made)."""
    name = "base"
    module = ""  # the package it needs (checked without importing it)
    sample_rate = SAMPLE_RATE
    uses_mlx = False  # MLX engines can't share the process with the reply model (one global MLX RNG, two threads)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in ("load", "synth"):
            f = cls.__dict__.get(name)
            if f is not None and not getattr(f, "_serialized", False):
                setattr(cls, name, _serialized(f, load=name == "load"))

    @classmethod
    def installed(cls) -> bool:
        return not cls.module or importlib.util.find_spec(cls.module) is not None

    def load(self) -> None:
        pass

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        raise NotImplementedError


class KokoroEngine(Engine):
    """Kokoro-82M through the ``kokoro`` package (PyTorch, CPU): misaki G2P, then the model with the voice's style vector
    (a weighted mix of two voice packs for a blend)."""
    name, module = "kokoro", "kokoro"
    REPO = "hexgrad/Kokoro-82M"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._packs: Dict[Tuple[Tuple[str, float], ...], Any] = {}

    def load(self) -> None:
        import torch
        from kokoro import KModel, KPipeline
        self.model = KModel(repo_id=self.REPO).to(self.device).eval()
        self.g2p = {lang: KPipeline(lang_code=lang, repo_id=self.REPO, model=False) for lang in "ab"}
        for lang, pipe in self.g2p.items():  # VA8d: an unknown word goes through espeak, never skipped
            pronounce.ensure_fallback(pipe.g2p, british=lang == "b")
        for v in ALL_VOICES:  # every voice pack now, so a later line never waits on a download
            self.g2p[v[0]].load_single_voice(v)
        self._torch = torch
        for v in ("af_heart", "bf_emma"):  # the first calls are slow: warm both pipelines up
            self.synth("hello there, good luck", Voice("US" if v[0] == "a" else "UK", "female", ((v, 1.0),), 1.0))

    def _pack(self, voice: Voice):
        if voice.parts not in self._packs:
            pipe = self.g2p[voice.lang]
            self._packs[voice.parts] = sum(w * pipe.load_single_voice(n) for n, w in voice.parts).to(self.device)
        return self._packs[voice.parts]

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        pack, out = self._pack(voice), []
        text = pronounce.for_kokoro(text, british=voice.lang == "b")
        for r in self.g2p[voice.lang](text, voice=None, speed=voice.speed):
            ps = r.phonemes
            if ps:
                with self._torch.inference_mode():
                    out.append(self.model(ps, pack[len(ps) - 1], voice.speed).detach().cpu().numpy().reshape(-1))
        return np.concatenate(out) if out else np.zeros(0, np.float32)


# ---------------------------------------------------------------------------------------------- MLX memory
# Spec VA8d memory-safety fix (found by the PM, 2026-12-15 00:45: swap grew by 8 GB in a minute with the reply model
# and both MLX sidecars running). MLX keeps freed buffers in its cache, and library helpers raise the wired limit
# (mlx-lm's and mlx-audio's ``wired_limit`` ask for the GPU's whole recommended working set), so a process that
# synthesizes many lines of different lengths grows its wired memory. Every MLX voice engine caps its process first.
MLX_CACHE_LIMIT = 256 << 20
MLX_MEMORY_LIMIT = 2 << 30  # a guideline (past it MLX frees its cache and waits for work in flight); models < 1 GB
MLX_LOG_EVERY = 25  # lines between two footprint logs


def cap_mlx_memory(mx: Any = None) -> Dict[str, Any]:
    """Cap this process's MLX memory (idempotent): a 256 MB buffer cache, a 2 GB memory limit, and a wired limit that
    stays at MLX's default 0: ``set_wired_limit`` (and its ``mx.metal`` alias) becomes a no-op in this process, so no
    library can raise it. Returns what is set (the sidecar reports it)."""
    if mx is None:
        import mlx.core as mx
    if getattr(mx, "_catan_caps", None) is None:
        mx.set_cache_limit(MLX_CACHE_LIMIT)
        mx.set_memory_limit(MLX_MEMORY_LIMIT)
        mx.set_wired_limit(0)

        def set_wired_limit(limit: int) -> int:  # never raises it; callers restore what this returns
            return 0

        mx.set_wired_limit = set_wired_limit
        metal = getattr(mx, "metal", None)
        if metal is not None and hasattr(metal, "set_wired_limit"):
            metal.set_wired_limit = set_wired_limit
        mx._catan_caps = {"cache_limit": mx.set_cache_limit(MLX_CACHE_LIMIT), "memory_limit": mx.get_memory_limit(),
                          "wired_limit": 0}
    return dict(mx._catan_caps)


def process_memory() -> Dict[str, float]:
    """This process's memory in MB: macOS's footprint, resident and wired sizes (``proc_pid_rusage``), and MLX's
    active, cache and peak memory when MLX is loaded."""
    out: Dict[str, float] = {}
    try:
        import ctypes
        buf = (ctypes.c_uint64 * 40)()  # struct rusage_info_v2 (160 bytes)
        if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)) == 0:  # 2: RUSAGE_INFO_V2
            out.update(footprint=buf[9] / 2 ** 20, resident=buf[8] / 2 ** 20, wired=buf[7] / 2 ** 20)
    except (OSError, AttributeError):  # not macOS
        pass
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        out.update(mlx_active=mx.get_active_memory() / 2 ** 20, mlx_cache=mx.get_cache_memory() / 2 ** 20,
                   mlx_peak=mx.get_peak_memory() / 2 ** 20)
    return {k: round(v, 1) for k, v in out.items()}


def note_mlx_line(engine: "Engine") -> None:
    """Count a line an MLX engine made, and log the process's memory every ``MLX_LOG_EVERY`` lines."""
    engine.lines = getattr(engine, "lines", 0) + 1
    if engine.lines % MLX_LOG_EVERY == 0:
        log.info("TTS %s (pid %d): %d lines, memory MB %s", engine.name, os.getpid(), engine.lines,
                 json.dumps(process_memory()))


class KokoroMLXEngine(Engine):
    """Kokoro-82M through mlx-audio (MLX, Apple GPU), the same voices and mixes. Opt-in, and only with the reply model
    off: its synthesis draws from MLX's global RNG, which the reply model reseeds and samples on another thread, so
    with both on a reply's text would depend on when audio is made (and two threads would use MLX at once)."""
    name, module, uses_mlx = "kokoro-mlx", "mlx_audio", True
    REPO = "mlx-community/Kokoro-82M-bf16"

    def load(self) -> None:
        from huggingface_hub import snapshot_download
        self.caps = cap_mlx_memory()  # before mlx-audio and the model (the PM's memory-safety fix)
        from mlx_audio.tts.models.kokoro.pipeline import KokoroPipeline
        from mlx_audio.tts.utils import load_model
        path = snapshot_download(self.REPO, allow_patterns=["config.json", "kokoro-v1_0.safetensors"]
                                 + [f"voices/{v}.safetensors" for v in ALL_VOICES])
        self.model = load_model(Path(path), model_type="kokoro")
        self.pipes = {lang: KokoroPipeline(lang_code=lang, model=self.model, repo_id=self.REPO, model_path=path)
                      for lang in "ab"}
        for lang, pipe in self.pipes.items():
            pronounce.ensure_fallback(pipe.g2p, british=lang == "b")
        for v in ("af_heart", "bf_emma"):
            self.synth("hello there, good luck", Voice("US" if v[0] == "a" else "UK", "female", ((v, 1.0),), 1.0))

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        pipe = self.pipes[voice.lang]
        if voice.mix not in pipe.voices:  # the pipeline looks a voice up by name first: register the mix under its own
            pipe.voices[voice.mix] = sum(w * pipe.load_single_voice(n) for n, w in voice.parts)
        text = pronounce.for_kokoro(text, british=voice.lang == "b")
        out = [np.array(r.audio, dtype=np.float32).reshape(-1) for r in pipe(text, voice=voice.mix, speed=voice.speed)
               if r.audio is not None]
        note_mlx_line(self)
        return np.concatenate(out) if out else np.zeros(0, np.float32)


class FakeEngine(Engine):
    """No model (tests and Playwright): a soft tone per voice, as long as Kokoro would take for the text (about 0.6 s plus
    58 ms a character at speed 1). ``delay_s`` (env ``CATAN_TTS_FAKE_DELAY``) simulates synthesis time."""
    name = "fake"

    def __init__(self, delay_s: Optional[float] = None):
        self.delay_s = float(os.environ.get("CATAN_TTS_FAKE_DELAY", "0") if delay_s is None else delay_s)

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        if self.delay_s:
            time.sleep(self.delay_s)
        n = int(SAMPLE_RATE * (0.6 + 0.058 * len(text)) / voice.speed)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        f0 = 140.0 + zlib.crc32(voice.key.encode()) % 120
        syllables = np.abs(np.sin(np.pi * 4.0 * t)) ** 0.5
        return (0.3 * np.sin(2.0 * np.pi * f0 * t) * syllables).astype(np.float32)


class FakeMLXEngine(FakeEngine):
    """The fake engine run the way an MLX engine runs (tests, as the sidecar backend ``fake-mlx``): MLX imported and
    its memory capped (``cap_mlx_memory``), the footprint log, no model."""
    name = "fake-mlx"

    def load(self) -> None:
        self.caps = cap_mlx_memory()

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        note_mlx_line(self)
        return super().synth(text, voice)


def write_frame(f, payload: bytes) -> None:
    """One frame of the sidecar protocol (catan_rl/voice/tts_sidecar.py): a 4-byte big-endian length, the payload."""
    f.write(struct.pack(">I", len(payload)) + payload)
    f.flush()


def read_frame(f) -> bytes:
    """One frame from a blocking binary file; EOFError when the stream ends."""
    head = f.read(4)
    if len(head) < 4:
        raise EOFError("stream closed")
    (n,) = struct.unpack(">I", head)
    data = f.read(n)
    if len(data) < n:
        raise EOFError("stream closed inside a frame")
    return data


def _read_exact(fd: int, n: int, deadline: float) -> bytes:
    buf = bytearray()
    with selectors.DefaultSelector() as sel:  # kqueue on macOS: no FD_SETSIZE limit in a long-running server
        sel.register(fd, selectors.EVENT_READ)
        while len(buf) < n:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("no answer from the TTS sidecar in time")
            if sel.select(left):
                chunk = os.read(fd, min(n - len(buf), 1 << 20))
                if not chunk:
                    raise EOFError("the TTS sidecar closed its output")
                buf += chunk
    return bytes(buf)


class SidecarEngine(Engine):
    """Kokoro-82M on MLX in its own process (catan_rl/voice/tts_sidecar.py): the voices and mixes of ``kokoro-mlx``, but
    TTS brings no MLX into the server process (with the reply model on, MLX there is the reply model's alone), so it
    can run beside the reply model. If the sidecar can't start, the chat stays text-only. If it dies, hangs (killed
    after ``synth_timeout_s``) or garbles a line, that line is text and a later line starts a new sidecar (the worker
    waits for it to load, about 10 s, while lines are text), at most ``max_restarts`` times and ``restart_gap_s`` after
    the last start; out of restarts, it raises ``EngineDown`` and the chat stays text-only."""
    name, module = "kokoro-sidecar", "mlx_audio"

    def __init__(self, backend: str = "kokoro-mlx", python: Optional[str] = None, load_timeout_s: float = 300.0,
                 synth_timeout_s: float = 30.0, max_restarts: int = 5, restart_gap_s: float = 10.0,
                 env: Optional[Mapping[str, str]] = None):
        self.backend, self.python = backend, python or sys.executable
        if backend == "melo":
            self.name = "melo-sidecar"  # VA8c: MeloTTS (accent set v2's Australian women)
        self.load_timeout_s, self.synth_timeout_s = load_timeout_s, synth_timeout_s
        self.max_restarts, self.restart_gap_s = max_restarts, restart_gap_s
        self.env = dict(os.environ if env is None else env)
        self.proc: Optional[subprocess.Popen] = None
        self.info: Dict[str, Any] = {}  # the sidecar's ready message
        self.spawns = 0
        self._spawned_at = 0.0
        self._lock = threading.Lock()
        _SIDECARS.add(self)

    def load(self) -> None:
        with self._lock:
            self._spawn()
        atexit.register(self.close)

    def _spawn(self) -> None:
        if _FROZEN:  # the interpreter is exiting: no new sidecar (the freeze kills the live ones)
            raise EngineDown("the interpreter is exiting")
        self.spawns += 1
        self._spawned_at = time.monotonic()
        env = dict(self.env)
        env["PYTHONPATH"] = os.pathsep.join(x for x in (str(ROOT), env.get("PYTHONPATH", "")) if x)
        try:
            self.proc = subprocess.Popen([self.python, "-m", "catan_rl.voice.tts_sidecar", self.backend, str(os.getpid())],
                                         cwd=str(ROOT), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            if _FROZEN:  # the exit began while it started, maybe after the freeze's kills: this one goes too
                self._kill()
                raise EngineDown("the interpreter is exiting")
            info = json.loads(self._frame(time.monotonic() + self.load_timeout_s))
        except (OSError, EOFError, TimeoutError, ValueError) as e:
            self._kill()
            raise RuntimeError(f"the TTS sidecar did not start: {type(e).__name__}: {e}") from e
        rate = int(info.get("sample_rate", 0))  # Kokoro speaks at 24 kHz (VA8's check); MeloTTS at 44.1 kHz (resampled)
        if not info.get("ready") or rate <= 0 or (self.backend != "melo" and rate != SAMPLE_RATE):
            self._kill()
            raise RuntimeError(f"the TTS sidecar failed to load: {info.get('error') or info}")
        self.info = info
        self.sample_rate = rate

    def _frame(self, deadline: float) -> bytes:
        fd = self.proc.stdout.fileno()
        (n,) = struct.unpack(">I", _read_exact(fd, 4, deadline))
        return _read_exact(fd, n, deadline)

    def _send(self, payload: bytes) -> None:
        data, fd = memoryview(struct.pack(">I", len(payload)) + payload), self.proc.stdin.fileno()
        while len(data):
            data = data[os.write(fd, data):]

    def _kill(self) -> None:
        p, self.proc = self.proc, None
        if p is None:
            return
        if p.poll() is None:
            p.kill()
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except OSError:
                pass
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    def close(self) -> None:
        p = self.proc
        if p is not None and p.poll() is None:
            p.kill()

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                self._kill()
                if self.spawns > self.max_restarts:
                    raise EngineDown(f"the TTS sidecar is down: no restarts left ({self.max_restarts})")
                if time.monotonic() - self._spawned_at < self.restart_gap_s:
                    raise RuntimeError("the TTS sidecar died soon after it started: no audio for now")
                log.warning("the TTS sidecar is not running: starting a new one")
                self._spawn()
            req = json.dumps({"text": text, "family": voice.family, "gender": voice.gender,
                              "parts": [list(q) for q in voice.parts], "speed": voice.speed}).encode()
            deadline = time.monotonic() + self.synth_timeout_s
            try:
                self._send(req)
                head = json.loads(self._frame(deadline))
                data = self._frame(deadline) if head.get("ok") else b""
                if head.get("ok") and len(data) != 4 * int(head["n"]):
                    raise ValueError("garbled audio frame")
            except (OSError, EOFError, TimeoutError, ValueError, KeyError) as e:  # a new sidecar next time
                self._kill()
                raise RuntimeError(f"TTS sidecar: {type(e).__name__}: {e}") from e
        if not head.get("ok"):
            raise RuntimeError(f"TTS sidecar: {head.get('error')}")
        return np.frombuffer(data, dtype="<f4").astype(np.float32)


ENGINES = {"kokoro": KokoroEngine, "kokoro-mlx": KokoroMLXEngine, "kokoro-sidecar": SidecarEngine, "fake": FakeEngine}


def resample(x: np.ndarray, sr: int, to: int = SAMPLE_RATE) -> np.ndarray:
    """``x`` at ``sr`` Hz as ``to`` Hz (polyphase; Piper speaks at 22.05 kHz and MeloTTS at 44.1 kHz)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if int(sr) == int(to) or not len(x):
        return x
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(int(sr), int(to))
    return resample_poly(x, int(to) // g, int(sr) // g).astype(np.float32)


class MixedEngine(Engine):
    """Spec VA8c: the game's Kokoro engine plus the engines of accent set v2's voices (``engines``: "piper", "melo"). A
    line in an accent voice goes to that voice's engine and comes back at Kokoro's rate; when the engine is missing,
    failed to load, is down for good (a sidecar out of restarts) or fails on the line, the line is spoken in the bot's
    Kokoro fallback voice, never silence. The service then trims and sets the loudness of every line the same way."""

    def __init__(self, kokoro: Engine, engines: Mapping[str, Engine]):
        self.kokoro, self.engines = kokoro, dict(engines)
        self.name, self.module, self.uses_mlx = kokoro.name, kokoro.module, kokoro.uses_mlx
        self.down: Dict[str, str] = {}  # engine -> why its voices use their Kokoro fallbacks
        self.fallbacks = 0  # lines spoken in a fallback voice

    @property
    def sample_rate(self) -> int:  # type: ignore[override]
        return self.kokoro.sample_rate

    def load(self) -> None:
        self.kokoro.load()  # without Kokoro there is no fallback: the service reports the error (text-only chat)
        for name in sorted(self.engines):
            eng = self.engines[name]
            try:
                if not eng.installed():
                    raise RuntimeError(f"needs the {eng.module} package (requirements-tts.txt)")
                eng.load()
            except Exception as e:  # noqa: BLE001 - its voices fall back to Kokoro
                self.down[name] = f"{type(e).__name__}: {e}"
                log.warning("TTS accent engine %s is unavailable (%s); its bots speak in their Kokoro voices", name,
                            self.down[name])

    def synth(self, text: str, voice: Voice) -> np.ndarray:
        if voice.engine != "kokoro":
            eng = self.engines.get(voice.engine)
            if eng is not None and voice.engine not in self.down:
                try:
                    x = eng.synth(text, voice)
                    if len(x):
                        return resample(x, eng.sample_rate, self.sample_rate)
                    log.warning("TTS accent engine %s made no audio for a line; it uses the Kokoro voice", voice.engine)
                except EngineDown as e:
                    self.down[voice.engine] = f"{type(e).__name__}: {e}"
                    if not _FROZEN:  # (at exit every engine is refused: no news)
                        log.warning("TTS accent engine %s is down (%s); its bots speak in their Kokoro voices",
                                    voice.engine, e)
                except Exception as e:  # noqa: BLE001 - this line in the bot's Kokoro voice
                    if not _FROZEN:  # (at exit the freeze kills the sidecars: no news)
                        log.warning("TTS accent engine %s failed on a line (%s: %s); it uses the Kokoro voice",
                                    voice.engine, type(e).__name__, e)
            if voice.fallback is None:
                raise RuntimeError(f"no {voice.engine} audio and no fallback voice")
            self.fallbacks += 1
            voice = voice.fallback
        return self.kokoro.synth(text, voice)

    def status(self) -> Dict[str, str]:
        return {n: ("down: " + self.down[n]) if n in self.down else "ready" for n in sorted(self.engines)}

    def close(self) -> None:
        for e in (self.kokoro, *self.engines.values()):
            close = getattr(e, "close", None)
            if close is not None:
                close()


def accent_engines(name: str) -> Dict[str, Engine]:
    """The engines of accent set v2's voices for a service whose Kokoro engine is ``name``: Piper in the server process
    (ONNX on the CPU) and MeloTTS in a sidecar (MLX); fake tones for the fake engine (tests, Playwright)."""
    if name == "fake":
        return {"piper": FakeEngine(), "melo": FakeEngine()}
    from catan_rl.voice.tts_engines import PiperEngine
    return {"piper": PiperEngine(preload=tuple(v for e, v in ACCENT_VOICES.values() if e == "piper")),
            "melo": SidecarEngine(backend="melo")}


# ---------------------------------------------------------------------------------------------- service
@dataclass
class Job:
    key: str
    gid: str
    line_id: int
    text: str  # what is spoken (speakable)
    voice: Voice
    submitted: float = field(default_factory=time.monotonic)
    done: threading.Event = field(default_factory=threading.Event)
    urgent: bool = False


class TTSService:
    """One engine, one worker thread, a lock around the model; audio cached by game, line id and voice. ``after``: a
    loader to let finish first (the reply model: both import transformers, whose lazy imports are not thread-safe, so
    two loaders importing it at once can make either fail)."""

    def __init__(self, engine: Engine, cache_dir: Optional[Path] = None, after: Any = None):
        self.engine = engine
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.after = after
        self.ready = threading.Event()
        self.error: Optional[str] = None
        self.load_s: Optional[float] = None
        self.model_lock = threading.Lock()  # one synthesis at a time
        self._cv = threading.Condition()
        self._urgent: Deque[str] = deque()  # lines the browser is waiting for, first
        self._queue: Deque[str] = deque()  # prefetches, oldest first
        self._jobs: Dict[str, Job] = {}
        self._mem: "OrderedDict[str, bytes]" = OrderedDict()
        self._voices: "OrderedDict[Tuple[str, int], Dict[str, Voice]]" = OrderedDict()
        self.counts: Dict[str, int] = {}
        self.timeline: Deque[Dict[str, Any]] = deque(maxlen=TIMELINE)
        self._unaudited: "OrderedDict[str, Dict[str, int]]" = OrderedDict()  # VA8d: per game, words the audit lacks

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "TTSService":
        threading.Thread(target=self._run, name="tts", daemon=True).start()
        return self

    @property
    def available(self) -> bool:
        return self.error is None

    def _load(self) -> None:
        a, t0 = self.after, time.monotonic()
        while a is not None and not a.ready.is_set() and a.error is None and time.monotonic() - t0 < AFTER_MAX_S:
            time.sleep(0.1)
        for attempt in range(LOAD_TRIES):
            try:
                self.engine.load()
                return
            except ImportError:
                if attempt == LOAD_TRIES - 1:
                    raise
                log.warning("TTS engine %s: import failed, retrying (another thread may be importing the same "
                            "package)", self.engine.name)
                time.sleep(2.0)

    def _run(self) -> None:
        t0 = time.monotonic()
        try:
            self._load()
        except Exception as e:  # noqa: BLE001 - no TTS means text-only chat, never a broken game
            if _FROZEN:  # the interpreter exited while it loaded: nothing to report
                log.info("TTS engine %s stopped loading: the interpreter is exiting", self.engine.name)
            else:
                log.exception("TTS engine %s failed to load; the chat stays text-only", self.engine.name)
            with self._cv:
                self.error = f"{type(e).__name__}: {e}"
                for job in self._jobs.values():
                    job.done.set()
                self._jobs.clear()
                self._urgent.clear()
                self._queue.clear()
            return
        self.load_s = round(time.monotonic() - t0, 2)
        self.ready.set()
        log.info("TTS engine %s ready in %.1f s", self.engine.name, self.load_s)
        while True:
            with self._cv:
                while not self._urgent and not self._queue:
                    self._cv.wait()
                key = (self._urgent or self._queue).popleft()
                job = self._jobs.get(key) if self.error is None else None
            if job is not None:
                self._synth(job)

    def _synth(self, job: Job) -> None:
        start = time.monotonic()
        try:
            data = self._from_disk(job.key)
            row: Dict[str, Any] = {"gid": job.gid, "id": job.line_id, "voice": job.voice.key, "urgent": job.urgent,
                                   "submitted": job.submitted, "started": start}
            if data is None:
                self._note_words(job)
                with self.model_lock:
                    t0 = time.perf_counter()
                    before = getattr(self.engine, "fallbacks", 0)
                    x = self.engine.synth(job.text, job.voice)
                    engine_s = time.perf_counter() - t0
                    fell_back = getattr(self.engine, "fallbacks", 0) != before
                x = finish(x, self.engine.sample_rate)
                if not len(x):
                    raise ValueError("no audio")
                data = wav_bytes(x, self.engine.sample_rate)
                if not fell_back:  # a fallback's audio is not kept on disk: after a restart the accent voice may work
                    self._to_disk(job.key, data)
                row.update(engine_s=round(engine_s, 4), synth_s=round(time.monotonic() - start, 4),
                           audio_s=round(len(x) / self.engine.sample_rate, 3), chars=len(job.text))
                self._count("synth")
            else:
                self._count("disk")
            self._remember(job.key, data)
            row["finished"] = time.monotonic()
            with self._cv:
                self.timeline.append(row)
        except EngineDown as e:  # no more audio from this engine: text-only from now on, said once
            if not _FROZEN:  # (quiet while the interpreter exits)
                log.warning("TTS engine %s is down (%s); the chat stays text-only", self.engine.name, e)
            self._count("error")
            with self._cv:
                self.error = f"{type(e).__name__}: {e}"
                for other in self._jobs.values():
                    other.done.set()
                self._jobs.clear()
                self._urgent.clear()
                self._queue.clear()
        except Exception:  # noqa: BLE001 - a failed line is shown with text timing
            if not _FROZEN:  # (at exit the freeze kills the sidecars, cutting their lines: no news)
                log.exception("TTS failed for line %s of game %s; text only", job.line_id, job.gid)
            self._count("error")
        finally:
            with self._cv:
                if self._jobs.get(job.key) is job:
                    del self._jobs[job.key]
            job.done.set()

    def _note_words(self, job: Job) -> None:
        """VA8d: a line's words that the pronunciation audit never checked, counted per game in the server log (for
        the next audit: reply-model rewrites can bring new words)."""
        try:
            new = pronounce.unaudited(job.text)
        except Exception:  # noqa: BLE001 - a log line only
            return
        if not new:
            return
        with self._cv:
            seen = self._unaudited.setdefault(job.gid, {})
            self._unaudited.move_to_end(job.gid)
            while len(self._unaudited) > 256:
                self._unaudited.popitem(last=False)
            for w in new:
                seen[w] = seen.get(w, 0) + 1
            total = sum(seen.values())
            self.counts["unaudited"] = self.counts.get("unaudited", 0) + len(new)
        log.info("TTS game %s line %s: %d word(s) outside the audited lexicon: %s (%d so far in this game)",
                 job.gid, job.line_id, len(new), " ".join(sorted(set(new))), total)

    def unaudited(self, gid: str) -> Dict[str, int]:
        """The words outside the audited lexicon that a game's synthesized lines had, with counts."""
        with self._cv:
            return dict(self._unaudited.get(gid, {}))

    # ------------------------------------------------------------------ cache
    def key(self, gid: str, line_id: int, spoken: str, voice: Voice) -> str:
        # VA8d: the pronunciation version too, so audio made before a pronunciation fix is never served after it
        digest = hashlib.sha1(f"{self.engine.name}|{pronounce.VERSION}|{voice.key}|{spoken}".encode()).hexdigest()[:16]
        return f"{gid}/{int(line_id)}-{digest}"

    def _path(self, key: str) -> Optional[Path]:
        return None if self.cache_dir is None else self.cache_dir / f"{key}.wav"

    def _from_disk(self, key: str) -> Optional[bytes]:
        p = self._path(key)
        if p is None or not p.is_file():
            return None
        try:
            return p.read_bytes()
        except OSError:
            return None

    def _to_disk(self, key: str, data: bytes) -> None:
        p = self._path(key)
        if p is None:
            return
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(p)
        except OSError:
            log.warning("TTS cache write failed: %s", p)

    def _remember(self, key: str, data: bytes) -> None:
        with self._cv:
            self._mem[key] = data
            self._mem.move_to_end(key)
            while len(self._mem) > MEM_LINES:
                self._mem.popitem(last=False)

    def _cached(self, key: str) -> Optional[bytes]:
        with self._cv:
            data = self._mem.get(key)
            if data is not None:
                self._mem.move_to_end(key)
                return data
        data = self._from_disk(key)
        if data is not None:
            self._remember(key, data)
        return data

    # ------------------------------------------------------------------ games and lines
    def voices_for(self, s) -> Dict[str, Voice]:
        """The bots' voices for a game session (its seed and saved profiles), computed once per game. A service without
        the accent engines (a v1 server's) speaks a v2 game's accent bots in their Kokoro fallback voices."""
        k = (s.gid, int(s.voice.seed))
        with self._cv:
            v = self._voices.get(k)
        if v is None:
            v = game_voices(s.voice.seed, s.voice.profiles, getattr(s.voice, "accents", DEFAULT_ACCENTS))
            if not isinstance(self.engine, MixedEngine):
                v = {c: x.fallback if x.engine != "kokoro" and x.fallback is not None else x for c, x in v.items()}
            with self._cv:
                self._voices[k] = v
                while len(self._voices) > 256:
                    self._voices.popitem(last=False)
        return v

    def attach(self, s, new: bool = False) -> None:
        """Queue every bot line the session's voice director creates from now on (and, for a new game, its greetings)."""
        if getattr(s.voice, "on_line", None) is not None:
            return
        voices, gid = self.voices_for(s), s.gid

        def on_line(line: Dict[str, Any]) -> None:
            try:
                self.submit(gid, int(line["id"]), line["text"], voices.get(line["color"]))
            except Exception:  # noqa: BLE001 - talk output only: a failed prefetch never touches the game
                log.exception("TTS prefetch failed")

        s.voice.on_line = on_line
        if new:
            for line in list(s.voice.chat):
                if line["kind"] == "bot":
                    on_line(line)

    def submit(self, gid: str, line_id: int, text: str, voice: Optional[Voice], urgent: bool = False) -> Optional[Job]:
        """Queue a line (a no-op when it is cached or queued already; ``urgent`` moves it to the front)."""
        spoken = speakable(text)
        if voice is None or not spoken or self.error is not None:
            return None
        key = self.key(gid, line_id, spoken, voice)
        with self._cv:
            if key in self._mem or self.error is not None:
                return None
            job = self._jobs.get(key)
            if job is None:
                job = self._jobs[key] = Job(key, gid, int(line_id), spoken, voice, urgent=urgent)
                (self._urgent if urgent else self._queue).append(key)
                while len(self._queue) > MAX_PENDING:
                    old = self._jobs.pop(self._queue.popleft(), None)
                    if old is not None:
                        old.done.set()
                        self.counts["dropped"] = self.counts.get("dropped", 0) + 1
            elif urgent and not job.urgent:
                job.urgent = True
                try:
                    self._queue.remove(key)
                    self._urgent.append(key)
                except ValueError:
                    pass  # already being synthesized
            self._cv.notify()
        return job

    def audio(self, gid: str, line_id: int, text: str, voice: Optional[Voice], wait_s: float = WAIT_S
              ) -> Optional[bytes]:
        """A line's WAV, waiting at most ``wait_s`` for it; None if there is none by then."""
        spoken = speakable(text)
        if voice is None or not spoken:
            return None
        key = self.key(gid, line_id, spoken, voice)
        data = self._cached(key)
        if data is not None or self.error is not None:
            self._count("hit" if data is not None else "unavailable")
            return data
        if not self.ready.is_set():
            self._count("loading")
            return None  # still loading (the first start downloads the model): text now, no 2 s wait, no stale queue
        job = self.submit(gid, line_id, text, voice, urgent=True)
        if job is not None:
            job.done.wait(timeout=wait_s)
        data = self._cached(key)
        self._count("served" if data is not None else "late")
        return data

    def _count(self, k: str) -> None:
        with self._cv:
            self.counts[k] = self.counts.get(k, 0) + 1

    def stats(self) -> Dict[str, Any]:
        """A snapshot for /api/meta (no game content: engine state, counts and recent synthesis times)."""
        with self._cv:
            rows = [r for r in self.timeline if "synth_s" in r][-200:]
            out = {"engine": self.engine.name, "ready": self.ready.is_set(), "error": self.error,
                   "load_s": self.load_s, "counts": dict(self.counts),
                   "pending": len(self._urgent) + len(self._queue), "synth_s": [r["synth_s"] for r in rows]}
        if isinstance(self.engine, MixedEngine):
            out["accents"] = self.engine.status()  # VA8c: the accent engines (ready, or why their bots use Kokoro)
        return out


_TTS: Optional[TTSService] = None


def start_tts(name: Optional[str] = None, cache_dir: Optional[Path] = None, after: Any = None,
              accents: str = DEFAULT_ACCENTS) -> Optional[TTSService]:
    """Start the process's TTS service (web server start): env ``CATAN_TTS`` names the engine (default ``off``;
    ``kokoro`` turns the voices on). None when off, unknown or not installed: the chat stays text-only. ``after``: the
    reply model (its loader runs first; an MLX engine is refused while it is on). ``accents``: the server's accent set
    for new games; with v2 (VA8c) the service also runs the accent voices' engines (``MixedEngine``)."""
    global _TTS
    name = (name or os.environ.get("CATAN_TTS", DEFAULT_ENGINE)).strip().lower()
    if name in ("", "off", "0", "none", "false"):
        return None
    cls = ENGINES.get(name)
    if cls is None:
        log.warning("unknown CATAN_TTS=%r; the chat stays text-only", name)
        return None
    if not cls.installed():
        log.info("CATAN_TTS=%s needs the %s package (requirements-tts.txt); the chat stays text-only", name, cls.module)
        return None
    if cls.uses_mlx and (after is not None or os.environ.get("CATAN_VOICE", "").strip().lower() == "llm"):
        log.warning("CATAN_TTS=%s can't run beside the reply model or the LLM voice (all use MLX); the chat stays "
                    "text-only. Use CATAN_TTS=kokoro, or turn them off (CATAN_REPLY_MODEL=off, CATAN_VOICE)", name)
        return None
    if _TTS is None or _TTS.engine.name != name:
        cache = Path(cache_dir or os.environ.get("CATAN_TTS_CACHE", DEFAULT_CACHE))
        engine = cls()
        if accents == "v2":
            engine = MixedEngine(engine, accent_engines(name))
        _TTS = TTSService(engine, cache, after=after).start()
    return _TTS


def get_tts() -> Optional[TTSService]:
    return _TTS
