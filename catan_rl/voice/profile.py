"""Per-game voice profiles (Spec VA2): one per bot, drawn jointly per game by the voice RNG.

Accents come from a 4-accent distribution (General American 0.30, New York 0.10, Canadian 0.10, British
(London) 0.50). A game's bot accents are redrawn together until at least one American-family bot (General
American, New York, Canadian) and one British bot sit at the table; because the two families have equal
weight, the redraw keeps every accent's share. The bots get 3 different tones. Swearing (Spec VA4): none 0.30,
mild 0.40, salty 0.30, used mostly in heated moments. Each bot also gets a hidden bluff index (VA4): the chance
that a statement about its own odds, needs or plans (or its threat call) is a bluff, Beta(2, 5) from its own
voice sub-stream (so no other draw moves). It is saved with the game and never sent to the browser.

Accent set v2 (Spec VA8c, the voices Yash picked from the accent tour): General American 0.30, New York 0.10,
Canadian 0.10, British (London) 0.35, Australian 0.15, with the mix rule (an American-family bot and a Commonwealth
bot, British or Australian) and at most one New York, one Canadian and one Australian bot per game (one voice each),
redrawn together. New York bots are women and Canadian bots men (their voices); the others stay 50/50. The library
default stays v1, so every recorded test and seeded game is unchanged; the web server draws v2 for new games and the
set is saved with the game.

The voice RNG is numpy's SeedSequence over integers only (a fixed tag, a stream id, then the game
seed, action index, seat, ...). It never reads or advances any game RNG stream, and it does not
depend on ``hash()`` or the Python hash seed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

VOICE_TAG = 0x564F494345  # "VOICE"
PROFILE_STREAM, LINE_STREAM, RATE_STREAM, REPLY_STREAM, NUDGE_STREAM = 1, 2, 3, 4, 5
GAME_DRAW = 1_000_000  # sub-stream of PROFILE_STREAM for the joint per-game draw (seats are 0-3)
BLUFF_DRAW = 2_000_000  # sub-streams of PROFILE_STREAM for each bot's bluff index (+ seat)
BLUFF_AB = (2.0, 5.0)  # Beta(2, 5): mean about 0.29

TONES = ("cocky", "sarcastic", "deadpan", "hype", "grumpy")
TRASH = (("light", 0.40), ("medium", 0.45), ("spicy", 0.15))
PROFANITY = (("none", 0.30), ("mild", 0.40), ("salty", 0.30))  # VA4: more swearing, in heated moments
PROFANITY_LEVELS = ("none", "mild", "salty")
ACCENTS = ("General American", "New York", "Canadian", "British (London)")
ACCENT_P = (0.30, 0.10, 0.10, 0.50)
# "UK" is the Commonwealth family: British (London) and, in set v2, Australian
FAMILY = {"General American": "US", "New York": "US", "Canadian": "US", "British (London)": "UK", "Australian": "UK"}
ACCENT_SETS = ("v1", "v2")
DEFAULT_ACCENTS = "v1"  # the library's; the web server's is app.SERVER_ACCENTS
ACCENTS_V2 = ("General American", "New York", "Canadian", "British (London)", "Australian")
SHARES_V2 = (0.30, 0.10, 0.10, 0.35, 0.15)  # the PM's per-bot shares (Spec VA8c)
# Draw weights that give exactly those shares to 3 bots once the redraws below apply (solved over the 69 valid accent
# triples; test_va8c checks the exact shares). The plain shares as weights would give Australian 0.127.
DRAW_V2 = (0.27422, 0.10774, 0.10774, 0.32400, 0.18631)
SINGLE_V2 = ("New York", "Canadian", "Australian")  # one voice each in set v2: at most one such bot per game
GENDER_V2 = {"New York": "female", "Canadian": "male"}  # the gender of that one voice
# VA0 labels in saved games, mapped to the VA2 accent whose (light) wording they get now
LEGACY_ACCENTS = {"Southern US (heavy)": "General American", "Transatlantic / neutral": "General American",
                  "British (London / RP)": "British (London)", "Northern English / Scottish (heavy)": "British (London)"}
NEUTRAL = "Transatlantic / neutral"  # VA0/VA1 label (the VA1 pipeline reads it); VA2 never draws it
# Kokoro-82M English presets (a* American, b* British), placeholders until TTS lands
TTS_VOICES = {
    ("US", "female"): ("af_heart", "af_bella", "af_nicole", "af_sarah"),
    ("US", "male"): ("am_adam", "am_michael", "am_fenrir", "am_puck"),
    ("UK", "female"): ("bf_emma", "bf_isabella", "bf_alice", "bf_lily"),
    ("UK", "male"): ("bm_george", "bm_lewis", "bm_daniel", "bm_fable"),
}


def voice_rng(*ints: int) -> np.random.Generator:
    """Generator seeded from non-negative integers only (stream id first, then e.g. seed, n, seat)."""
    vals = [int(x) for x in ints]
    if any(v < 0 for v in vals):
        raise ValueError(f"voice RNG seeds must be non-negative integers: {vals}")
    return np.random.default_rng(np.random.SeedSequence([VOICE_TAG] + vals))


def canonical_accent(label: str) -> str:
    """The VA2 accent for a label (VA0 labels from saved games map to their nearest VA2 accent)."""
    return label if label in FAMILY else LEGACY_ACCENTS.get(label, "General American")


def _pick(rng: np.random.Generator, table) -> str:
    u, acc = rng.random(), 0.0
    for name, p in table:
        acc += p
        if u < acc:
            return name
    return table[-1][0]


@dataclass(frozen=True)
class VoiceProfile:
    seat: int
    accent_label: str
    family: str  # "US" (American family: General American, New York, Canadian) or "UK"
    tone: str
    trash: str
    profanity: str
    chattiness: float
    rate: float
    pitch: float
    gender: str
    tts_voice: str
    accent: float = 0.0  # VA0 accent axis (saved games); unused since VA2
    dialect: float = 0.0  # VA0 marker strength (saved games); unused since VA2
    bluff: float = 0.0  # VA4 hidden bluff index (saved games without one get theirs from the seed, director)

    def summary(self) -> Dict[str, Any]:
        """What the browser gets (cosmetic, not game info; hidden in the chat UI, kept for TTS)."""
        return {"accent": self.accent_label, "family": self.family, "tone": self.tone,
                "rate": round(round(self.rate * 20) / 20, 2)}  # coarse: cosmetic only, no seed fingerprint

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VoiceProfile":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def draw_accents(rng: np.random.Generator, n: int, accents: str = DEFAULT_ACCENTS) -> List[str]:
    """``n`` accents from the set's PDF, redrawn together until both families are present (n >= 2); in set v2 also
    until no single-voice accent (New York, Canadian, Australian) appears twice."""
    if accents == "v2":
        p = np.array(DRAW_V2) / sum(DRAW_V2)
        while True:
            acc = [ACCENTS_V2[int(rng.choice(len(ACCENTS_V2), p=p))] for _ in range(n)]
            if (n < 2 or {FAMILY[a] for a in acc} == {"US", "UK"}) and all(acc.count(a) <= 1 for a in SINGLE_V2):
                return acc
    if accents != "v1":
        raise ValueError(f"unknown accent set {accents!r} (one of {ACCENT_SETS})")
    while True:
        acc = [ACCENTS[int(rng.choice(len(ACCENTS), p=ACCENT_P))] for _ in range(n)]
        if n < 2 or {FAMILY[a] for a in acc} == {"US", "UK"}:
            return acc


def draw_profile(rng: np.random.Generator, seat: int, accent: str, tone: str,
                 accents: str = DEFAULT_ACCENTS) -> VoiceProfile:
    """Fixed draw order: changing it changes every profile of every new game."""
    trash = _pick(rng, TRASH)
    prof = _pick(rng, PROFANITY)
    chat = float(rng.uniform(0.7, 1.3))
    rate = float(np.clip(rng.normal(1.0, 0.12), 0.75, 1.30))
    pitch = float(np.clip(rng.normal(0.0, 1.5), -3.0, 3.0))
    gender = "female" if rng.random() < 0.5 else "male"
    if accents == "v2":
        gender = GENDER_V2.get(accent, gender)  # drawn anyway, so the rest of the profile draws as before
    family = FAMILY[accent]
    presets = TTS_VOICES[(family, gender)]
    tts = presets[int(rng.integers(len(presets)))]
    return VoiceProfile(seat=int(seat), accent_label=accent, family=family, tone=tone, trash=trash, profanity=prof,
                        chattiness=round(chat, 4), rate=round(rate, 4), pitch=round(pitch, 3), gender=gender,
                        tts_voice=tts)


def draw_game_profiles(rng_for: Callable[[int], np.random.Generator], seats: Sequence[int],
                       accents: str = DEFAULT_ACCENTS) -> Dict[int, VoiceProfile]:
    """One game's bot profiles: the joint draw (accents with both families, 3 different tones) from
    ``rng_for(GAME_DRAW)``, the rest of each bot's profile from ``rng_for(seat)``. ``accents``: the accent set."""
    seats = sorted(int(s) for s in seats)
    g = rng_for(GAME_DRAW)
    drawn = draw_accents(g, len(seats), accents)
    tones = [TONES[int(i)] for i in g.permutation(len(TONES))[:len(seats)]]
    return {s: replace(draw_profile(rng_for(s), s, a, t, accents), bluff=draw_bluff(rng_for(BLUFF_DRAW + s)))
            for s, a, t in zip(seats, drawn, tones)}


def draw_bluff(rng: np.random.Generator) -> float:
    return round(float(rng.beta(*BLUFF_AB)), 4)


def bluff_index(seed: int, seat: int) -> float:
    """The bluff index of the bot at ``seat`` in the game with this seed (as drawn with its profile)."""
    return draw_bluff(voice_rng(PROFILE_STREAM, seed, BLUFF_DRAW + int(seat)))


def game_profiles(seed: int, seats: Sequence[int], accents: str = DEFAULT_ACCENTS) -> Dict[int, VoiceProfile]:
    """The bots' profiles for the game with this seed (``seats``: the bots' turn-order positions; ``accents``: the
    accent set, v1 unless the game was made with v2)."""
    return draw_game_profiles(lambda k: voice_rng(PROFILE_STREAM, seed, k), seats, accents)


def sample_profile(seed: int, seat: int, human_seat: Optional[int] = None) -> VoiceProfile:
    """One bot's profile in the game with this seed (the human sits at ``human_seat``, default the next seat)."""
    human = (seat + 1) % 4 if human_seat is None else int(human_seat)
    if human == seat:
        raise ValueError("the human's seat has no voice profile")
    return game_profiles(seed, [s for s in range(4) if s != human])[seat]


def accent_plot(path: str, games: int = 10_000) -> dict:
    """The accent PDF as bars (target vs per-bot draws) plus the per-game family split, over ``games`` games."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    draws, splits = [], {}
    for k in range(games):
        acc = draw_accents(voice_rng(99, k), 3)
        draws += acc
        us = sum(FAMILY[a] == "US" for a in acc)
        key = f"{us} American, {3 - us} British"
        splits[key] = splits.get(key, 0) + 1
    shares = {a: draws.count(a) / len(draws) for a in ACCENTS}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=120, gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(len(ACCENTS))
    ax1.bar(x - 0.2, ACCENT_P, 0.4, color="#9aa7b8", label="target PDF")
    ax1.bar(x + 0.2, [shares[a] for a in ACCENTS], 0.4, color="#3d8bff", label=f"{len(draws):,} bot draws")
    ax1.set_xticks(x, [a.replace(" (London)", "\n(London)") for a in ACCENTS], fontsize=8)
    ax1.set_ylabel("share")
    ax1.set_title("Voice accent PDF (American family 0.5, British 0.5)")
    ax1.legend(fontsize=7)
    keys = sorted(splits)
    ax2.bar(range(len(keys)), [splits[k] / games for k in keys], color="#ff7a3d")
    ax2.set_xticks(range(len(keys)), keys, fontsize=8)
    ax2.set_title(f"Per-game family split, {games:,} games")
    fig.tight_layout()
    fig.savefig(path)
    return {"accents": shares, "splits": {k: splits[k] / games for k in keys}}


if __name__ == "__main__":
    import sys
    print(accent_plot(sys.argv[1] if len(sys.argv) > 1 else "docs/voice_accent.png"))
