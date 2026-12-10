"""Per-game voice profiles (Spec VA0): one per bot, drawn from (game seed, seat) by the voice RNG.

The voice RNG is numpy's SeedSequence over integers only (a fixed tag, a stream id, then the game
seed, action index, seat, ...). It never reads or advances any game RNG stream, and it does not
depend on ``hash()`` or the Python hash seed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

import numpy as np

VOICE_TAG = 0x564F494345  # "VOICE"
PROFILE_STREAM, LINE_STREAM, RATE_STREAM, REPLY_STREAM = 1, 2, 3, 4

TONES = ("cocky", "sarcastic", "deadpan", "hype", "grumpy")
TRASH = (("light", 0.40), ("medium", 0.45), ("spicy", 0.15))
PROFANITY = (("none", 0.25), ("mild", 0.40), ("salty", 0.35))
PROFANITY_LEVELS = ("none", "mild", "salty")
ACCENTS = ("Southern US (heavy)", "General American", "Transatlantic / neutral", "British (London / RP)",
           "Northern English / Scottish (heavy)")
NEUTRAL = ACCENTS[2]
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


def accent_label(a: float) -> str:
    if a <= -1.6:
        return ACCENTS[0]
    if a <= -0.25:
        return ACCENTS[1]
    if a < 0.25:
        return ACCENTS[2]
    if a < 1.6:
        return ACCENTS[3]
    return ACCENTS[4]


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
    accent: float
    accent_label: str
    family: str  # "US" if accent < 0 else "UK"
    dialect: float  # min(1, |accent| / 1.6): how much slang and spelling flavour
    tone: str
    trash: str
    profanity: str
    chattiness: float
    rate: float
    pitch: float
    gender: str
    tts_voice: str

    def summary(self) -> Dict[str, Any]:
        """What the browser gets (cosmetic, not game info)."""
        return {"accent": self.accent_label, "family": self.family, "tone": self.tone,
                "rate": round(round(self.rate * 20) / 20, 2)}  # coarse: cosmetic only, no seed fingerprint

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VoiceProfile":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def draw_profile(rng: np.random.Generator, seat: int) -> VoiceProfile:
    """Fixed draw order: changing it changes every profile of every new game."""
    a = float(rng.normal(-1.0 if rng.random() < 0.5 else 1.0, 0.4))
    tone = TONES[int(rng.integers(len(TONES)))]
    trash = _pick(rng, TRASH)
    prof = _pick(rng, PROFANITY)
    chat = float(rng.uniform(0.7, 1.3))
    rate = float(np.clip(rng.normal(1.0, 0.12), 0.75, 1.30))
    pitch = float(np.clip(rng.normal(0.0, 1.5), -3.0, 3.0))
    gender = "female" if rng.random() < 0.5 else "male"
    family = "US" if a < 0 else "UK"
    presets = TTS_VOICES[(family, gender)]
    tts = presets[int(rng.integers(len(presets)))]
    return VoiceProfile(seat=int(seat), accent=round(a, 4), accent_label=accent_label(a), family=family,
                        dialect=round(min(1.0, abs(a) / 1.6), 4), tone=tone, trash=trash, profanity=prof,
                        chattiness=round(chat, 4), rate=round(rate, 4), pitch=round(pitch, 3), gender=gender,
                        tts_voice=tts)


def sample_profile(seed: int, seat: int) -> VoiceProfile:
    """The profile of the bot in turn-order position ``seat`` of the game with this seed."""
    return draw_profile(voice_rng(PROFILE_STREAM, seed, seat), seat)


def accent_plot(path: str, n: int = 10_000) -> dict:
    """Histogram of ``n`` accent draws (independent voice streams, as in the profile test)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps = [draw_profile(voice_rng(99, k), 0) for k in range(n)]
    a = np.array([p.accent for p in ps])
    shares = {lab: float(np.mean([p.accent_label == lab for p in ps])) for lab in ACCENTS}
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=120)
    ax.hist(a, bins=60, range=(-3, 3), color="#3d8bff", alpha=0.85)
    for x in (-1.6, -0.25, 0.25, 1.6):
        ax.axvline(x, color="#ff3b5c", lw=0.8, ls="--")
    ax.set_xlabel("accent axis a  (US < 0 < UK)")
    ax.set_ylabel("draws")
    ax.set_title(f"Voice accent, {n:,} draws: US {np.mean(a < 0):.1%}, neutral {shares[NEUTRAL]:.1%}")
    for x, lab in zip((-2.3, -0.95, 0.0, 0.95, 2.3), ("Southern", "General Am.", "neutral", "British", "N. Eng./Scot.")):
        ax.text(x, ax.get_ylim()[1] * 0.92, lab, ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    return shares


if __name__ == "__main__":
    import sys
    print(accent_plot(sys.argv[1] if len(sys.argv) > 1 else "docs/voice_accent.png"))
