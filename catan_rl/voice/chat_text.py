"""Spec VA5d: chat text hygiene, applied to every message you type before anything reads or stores it.

``clean(text)``: your message as it is stored and shown. Control characters (C0 and C1, line and paragraph separators)
and characters that render as blanks (Hangul fillers, the braille blank) become spaces; format characters (zero-width
spaces and non-joiners, bidi controls, the BOM, soft hyphens, word joiners), invisible variation selectors and lone
surrogates are dropped, except a zero-width joiner between two emoji and the tags of a subdivision flag (the black
flag, 3 to 7 tag letters or digits, the cancel tag: England, Scotland, Wales); any other tag character is dropped, so
no hidden text rides on an emoji. Whitespace collapses to single spaces. It is "" when nothing visible is left (the
message is rejected like an empty one), and the 200-character limit counts the cleaned text.

``fold(text)``: what the readers (message understanding, the offer parser) see; never stored or shown. Compatibility
forms (fullwidth, mathematical, circled and superscript letters) and look-alike Cyrillic, Greek and small-capital
letters become the Latin letters they show, combining marks (accents, strike-throughs, "zalgo") are dropped, a colour's
"'s" ("red's") is split off ("red s", read like "red is"; "reds" without the apostrophe stays a word that names nobody,
as before), and a few emoji with a plain meaning become their word (tears of joy "lol", thumbs up "ok", a wave "hi"; a
heart is dropped).
"""
from __future__ import annotations

import re
import unicodedata

_BLANK = frozenset("\u115f\u1160\u3164\uffa0\u2800")  # letters and symbols that render as nothing
_ZWJ = "\u200d"
_HIDDEN = frozenset({"Zs", "Zl", "Zp", "Mn", "Me", "Cf", "Cc", "Cs"})


def _emojiish(ch: str) -> bool:
    return unicodedata.category(ch) in ("So", "Sk", "Mn", "Me") or 0x1F000 <= ord(ch) <= 0x1FAFF


_FLAG = re.compile("\U0001F3F4[\U000E0030-\U000E0039\U000E0061-\U000E007A]{3,7}\U000E007F")  # a subdivision flag


def clean(text: str) -> str:
    flag = {i for m in _FLAG.finditer(text) for i in range(m.start() + 1, m.end())}  # its tag characters
    out = []
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        if ch in _BLANK or cat in ("Cc", "Zl", "Zp"):
            out.append(" ")
        elif cat == "Cf":
            if i in flag or (out and ch == _ZWJ and _emojiish(out[-1]) and i + 1 < len(text) and _emojiish(text[i + 1])):
                out.append(ch)
        elif cat != "Cs" and not 0xE0100 <= ord(ch) <= 0xE01EF:  # invisible variation selectors carry nothing
            out.append(ch)
    s = " ".join("".join(out).split())
    return s if any(c not in _BLANK and unicodedata.category(c) not in _HIDDEN for c in s) else ""


# letters that look like Latin ones (Unicode's confusables, the ones a keyboard or a spoofer gives you)
_LOOKALIKE = str.maketrans({
    **dict(zip("аеорсухѕіјһԁԛԝӏɡıȷ", "aeopcyxsijhdqwlgij")),  # Cyrillic and Latin variants
    **dict(zip("АВЕКМНОРСТХУІЈЅҺ", "ABEKMHOPCTXYIJSH")),  # Cyrillic capitals
    **dict(zip("αικνορυχϲ", "aikvopuxc")), **dict(zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ", "ABEZHIKMNOPTYX")),  # Greek (ν looks like v)
    **dict(zip("ᴀʙᴄᴅᴇɢʜɪᴊᴋʟᴍɴᴏᴘʀꜱᴛᴜᴠᴡʏᴢ", "abcdeghijklmnoprstuvwyz")),  # small capitals
})
_EMOJI_WORDS = {"\U0001F602": "lol", "\U0001F923": "lol", "\U0001F606": "lol", "\U0001F639": "lol", "\U0001F480": "lol",
                "\U0001F44D": "ok", "\U0001F44C": "ok", "\U0001F44B": "hi"}
_EMOJI = re.compile("(" + "|".join(map(re.escape, _EMOJI_WORDS)) + r")\1*")  # a run of one emoji is one word
_HEART = re.compile(r"<3+(?!\d)|[\u2764\U0001F493-\U0001F49F\U0001F9E1\U0001F90D\U0001F90E]")
_POSSESSIVE = re.compile(r"\b(red|blue|orange|white)['\u2019]s\b", re.I)  # "reds" stays a word (VA2: it names nobody)


def fold(text: str) -> str:
    s = _HEART.sub(" ", _EMOJI.sub(lambda m: f" {_EMOJI_WORDS[m.group(1)]} ", text))
    s = unicodedata.normalize("NFKC", s).translate(_LOOKALIKE)
    s = "".join(c for c in unicodedata.normalize("NFKD", s)
                if unicodedata.category(c) not in ("Mn", "Me", "Cf")).translate(_LOOKALIKE)
    s = _POSSESSIVE.sub(r"\1 s", s)
    return " ".join(s.split())
