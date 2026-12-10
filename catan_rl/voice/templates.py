"""Template realizer (Spec VA0): intent + voice profile + voice RNG -> one line. The default backend
and the offline fallback everywhere.

A line is a core template for the intent type (fact slots filled only from ``intent.facts``), an
optional tone tag (a second sentence matched to the line's sentiment), dialect slots by accent
family and strength, and profanity slots by the profile's level. ``realize(..., force=...)`` picks
specific options so tests can sweep every template and slot filling through the validator.
"""
from __future__ import annotations

import string
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from catan_rl.voice.profile import VoiceProfile

Cond = Optional[str]
T = Tuple[Cond, str]

SENTIMENT = {
    "greeting": "neutral", "my_placement": "up", "your_placement": "taunt", "seven_mine": "up", "seven_yours": "down",
    "seven_other": "taunt", "big_production": "up", "your_production": "taunt", "drought": "down",
    "robber_on_me": "down", "you_robbed_me": "down", "robber_by_me": "up", "my_city": "up", "my_settlement": "up",
    "your_city": "taunt", "your_settlement": "taunt", "your_road": "taunt", "lr_mine": "up", "lr_lost": "down",
    "lr_yours": "taunt", "lr_other": "taunt", "la_mine": "up", "la_lost": "down", "la_yours": "taunt",
    "la_other": "taunt", "dev_bought_mine": "neutral", "dev_bought_yours": "taunt", "dev_played_mine": "up",
    "dev_played_yours": "taunt", "offer_mine": "neutral", "answer_yours": "neutral", "trade_done": "up",
    "discard_mine": "down", "discard_yours": "taunt", "vp_threat": "taunt", "vp_mine": "up", "win_mine": "up",
    "win_yours": "gg", "win_other": "down", "reply": "neutral",
}

CORE: Dict[str, List[T]] = {
    "greeting": [(None, "Alright, let's do this{voc}."), (None, "Good luck{voc}. You'll need it."),
                 (None, "Deal me in{voc}."), (None, "May the dice be kind to me and nobody else."),
                 (None, "Fresh board, fresh chances{voc}."), (None, "Let's see what you've got{voc}.")],
    "my_placement": [(None, "Nice little {spot_res} spot for me{voc}."), (None, "{spot_nums} on {spot_res}, I'll take that."),
                     (None, "That {spot_res} is mine now{voc}."), (None, "Settling in on the {spot_nums}."),
                     (None, "{spot_res} on {spot_nums}. {think} that's a {great} start.")],
    "your_placement": [(None, "{spot_res} on {spot_nums}? Bold start{voc}."), (None, "I had my eye on that {spot_res}{voc}."),
                       (None, "{spot_res}, huh? I'll remember that."), (None, "Interesting spot. Not bad, not great."),
                       (None, "The {spot_nums}, huh? Let's see if they ever roll.")],
    "seven_mine": [(None, "Seven! Robber's coming out{voc}."), (None, "A 7. Now, who gets the robber?"),
                   (None, "Robber time. Don't take it personally."), (None, "Look at that, a 7. Hands where I can see them.")],
    "seven_yours": [(None, "You better not put that {adj}robber on me{voc}."),
                    (None, "A 7. Keep that robber away from my stuff{voc}."), (None, "Seven, huh. Choose wisely{voc}."),
                    (None, "{excl}, a 7. Leave me out of this."), (None, "Don't you dare send that {adj}robber my way.")],
    "seven_other": [(None, "{roller} with the 7. Here we go."), (None, "A 7 from {roller}. Nobody look at me."),
                    (None, "{excl}, {roller} rolled a 7."), (None, "Robber's out, courtesy of {roller}.")],
    "big_production": [(None, "{pexcl}, {cards} for me{voc}."), (None, "{count} cards on a {sum}. I'll take it."),
                       (None, "Thanks, {sum}. Very generous."), (None, "The {sum} loves me today{voc}."),
                       (None, "Look at all that {top_res}.")],
    "your_production": [(None, "{count} cards for you? Save some for the rest of us."), (None, "Somebody's hoarding{voc}."),
                        (None, "Nice haul. Shame if the robber noticed."), (None, "That {sum} keeps feeding you{voc}.")],
    "drought": [(None, "{rolls} rolls and nothing. {excl}."), (None, "Is anyone else getting cards? Because I'm not."),
                (None, "My tiles are asleep{voc}."), (None, "{rolls} rolls, zero cards. Love that."),
                (None, "These {adj}dice hate me.")],
    "robber_on_me": [("robbed", "{mover} robbed me. Noted."), ("robbed", "Thanks a lot, {mover}."),
                     ("robbed", "Of all the players, {mover} picks me."),
                     ("blocked", "{mover} parked the robber on my {tile_res}. Rude."),
                     (None, "{excl}, {mover}, leave my {tile_res} alone."), (None, "Get that {adj}robber off my {tile_num}{voc}.")],
    "you_robbed_me": [("stolen", "You nicked my {stolen}. I won't forget that{voc}."), ("stolen", "Enjoy my {stolen}, it won't last."),
                      ("robbed", "You robbed me? Bold move{voc}."), ("blocked", "You put the robber on my {tile_res}? Rude."),
                      (None, "{excl}, of all the tiles, you pick mine."), (None, "Get that {adj}robber off my {tile_num}{voc}.")],
    "robber_by_me": [("stolen", "Thanks for the {stolen}{voc}."), ("victim_you", "Sorry, not sorry{voc}."),
                     ("victim_you", "Nothing personal. Okay, a little personal."),
                     ("victim_bot", "Sorry, {victim}. Business is business."),
                     ("victim_bot", "{victim}'s {tile_res} is on lockdown."),
                     ("nosteal", "The robber can sit on that {tile_num} for a while.")],
    "my_city": [(None, "New {building}{voc}. Try to keep up."), (None, "That's {vp} points for me."),
                (None, "Another {building} on the board. {great}."), (None, "{building} done. Who's next?")],
    "my_settlement": [(None, "New {building}{voc}. Try to keep up."), (None, "That's {vp} points for me."),
                      (None, "Another {building} on the board. {great}."), (None, "{building} done. Who's next?")],
    "your_city": [(None, "Nice {building}. Shame about the neighbors."), (None, "A {building}? Look at you go{voc}."),
                  (None, "{vp} points, huh. Don't get comfortable."), (None, "I see that {building}{voc}."),
                  (None, "Cute {building}. Be a shame if the robber moved in.")],
    "your_settlement": [(None, "Nice {building}. Shame about the neighbors."), (None, "A {building}? Look at you go{voc}."),
                        (None, "{vp} points, huh. Don't get comfortable."), (None, "I see that {building}{voc}."),
                        (None, "Cute {building}. Be a shame if the robber moved in.")],
    "your_road": [(None, "Nice road. Where's it going, exactly?"), (None, "Another road to nowhere{voc}?"),
                  (None, "That road looks lonely."), (None, "Roads, roads, roads. Bold strategy{voc}.")],
    "lr_mine": [(None, "Longest road is mine{voc}."), (None, "{length} long. Longest road, thank you very much."),
                ("previous", "Took longest road from {previous}. Sorry, not sorry."), (None, "Longest road. {pexcl}.")],
    "lr_lost": [("holder", "{holder} took longest road. {excl}."), (None, "There goes my longest road{voc}."),
                ("holder", "Fine, {holder}, enjoy longest road while it lasts."), (None, "{excl}, my road just got cut.")],
    "lr_yours": [(None, "Longest road, huh? Enjoy it while it lasts{voc}."), (None, "Nice road{voc}. I'll be taking that back."),
                 (None, "{length} long? I'm coming for that road."), (None, "Longest road for you. For now.")],
    "lr_other": [(None, "{holder} has longest road now. Noted."), (None, "Watch out for {holder}'s roads."),
                 (None, "{length} long, {holder}? Cute."), (None, "Longest road to {holder}. For now.")],
    "la_mine": [(None, "Largest army is mine{voc}."), (None, "{knights} knights strong. Army's mine."),
                (None, "My knights say hello{voc}."), (None, "Largest army. {pexcl}.")],
    "la_lost": [("holder", "{holder} took largest army. {excl}."), (None, "There goes my army{voc}."),
                ("holder", "Enjoy largest army while it lasts, {holder}."), (None, "{excl}, my knights got outnumbered.")],
    "la_yours": [(None, "Largest army? Cute, my knights are coming{voc}."), (None, "Nice army. Don't get attached{voc}."),
                 (None, "{knights} knights, huh. I've seen scarier.")],
    "la_other": [(None, "{holder} has largest army now. Great."), (None, "{holder} and their knights. Lovely."),
                 (None, "{knights} knights, {holder}? Settle down.")],
    "dev_bought_mine": [(None, "Just a little something for later{voc}."), (None, "Could be a knight. Could be nothing."),
                        (None, "Don't worry about this card{voc}."), (None, "You'll find out what this is soon enough."),
                        (None, "Ooh, I like this one."), (None, "Shiny new dev card. Guess what it is.")],
    "dev_bought_yours": [(None, "I'm not scared of your dev cards{voc}."), (None, "Buying cards won't save you{voc}."),
                         (None, "Ooh, a mystery card. I'm shaking."), (None, "{dev} dev cards now? Planning something?")],
    "dev_played_mine": [("knight", "Knight's out. Robber, go."), ("knight", "Knight number {knights}{voc}."),
                        ("monopoly", "Monopoly on {res}. Hand it over."), ("monopoly_total", "{total} {res}, thank you very much."),
                        ("year", "Year of plenty. {cards}, please."), ("year", "Year of plenty, my favorite."),
                        ("roadb", "Road building. Free roads, coming up."), ("roadb", "Road building{voc}. Watch this.")],
    "dev_played_yours": [("knight", "A knight? Cute{voc}."), ("knight", "One knight doesn't make an army."),
                         ("monopoly", "Monopoly on {res}? {excl}, that hurts."),
                         ("monopoly_me", "You took {taken_me} {res} from me. Rude."),
                         ("year", "Year of plenty, huh. Must be nice."), ("year", "{cards}, just like that? Must be nice."),
                         ("roadb", "More roads? Where are they even going?"), ("roadb", "Road building. Of course.")],
    "offer_mine": [("to_all", "{give} for {get}. Anyone?"), (None, "I'll give {give} for {get}. Fair deal{voc}."),
                   (None, "Need {get}. Got {give} for it."), ("to_you", "You want {give}? I need {get}{voc}."),
                   ("to_bot", "{to}, {give} for {get}?")],
    "answer_yours": [("yes", "Deal{voc}."), ("yes", "Sure, I'll take that."), ("yes", "{you_give} for {you_get}? Deal."),
                     ("no", "Nah, not for {you_give}."), ("no", "No chance{voc}."), ("no", "Not today{voc}."),
                     ("no", "That's a no from me."), ("no", "Pass. Try a better offer.")],
    "trade_done": [(None, "Pleasure doing business{voc}."), (None, "Enjoy the {i_gave_res}{voc}."),
                   (None, "Good trade. For me, mostly."), (None, "Thanks for the {i_got_res}{voc}.")],
    "discard_mine": [(None, "Tossing {count} cards. {excl}."), (None, "Goodbye, {count} cards{voc}."),
                     (None, "Should've spent those."), (None, "{excl}, half my hand, gone.")],
    "discard_yours": [(None, "Should've spent those{voc}."), (None, "{count} cards in the bin. Ouch."),
                      (None, "Hoarding doesn't pay, huh?")],
    "vp_threat": [("player_you", "{vp} points already? Slow down{voc}."), ("player_you", "Okay, you're officially a threat."),
                  ("player_bot", "{player} is on {vp}. Somebody do something."), ("player_bot", "Everyone, watch {player}."),
                  ("player_bot", "{player} has {vp} points. Not on my watch.")],
    "vp_mine": [(None, "{vp} points. One more{voc}."), (None, "Almost there. Better start worrying."),
                (None, "{vp}. Just saying.")],
    "win_mine": [(None, "Good game{voc}. Well, good for me."), (None, "And that's the game. Told you."),
                 (None, "GG. I'll be here all week.")],
    "win_yours": [(None, "Good game{voc}. You earned that one."), (None, "{excl}, well played."), (None, "Fine. Rematch?"),
                  (None, "GG{voc}. Enjoy it.")],
    "win_other": [(None, "Good game, {winner}."), (None, "{winner} takes it. {excl}."), (None, "Next time, {winner}.")],
}

TONE_CORE: Dict[Tuple[str, str], List[T]] = {
    ("greeting", "cocky"): [(None, "Get comfortable{voc}, this one's mine."), (None, "I'd say good luck, but I'm winning this.")],
    ("greeting", "sarcastic"): [(None, "Oh good, another friendly game."), (None, "Can't wait to watch the robber hate me again.")],
    ("greeting", "deadpan"): [(None, "Hello. Let's play."), (None, "Game start. Try to keep up.")],
    ("greeting", "hype"): [(None, "Let's go, game on{voc}!"), (None, "Here we go, I'm so ready!")],
    ("greeting", "grumpy"): [(None, "Fine, let's get this over with."), (None, "Don't expect me to be nice about the robber.")],
    ("seven_mine", "cocky"): [(None, "A 7, right on cue. Everybody hold still.")],
    ("seven_mine", "sarcastic"): [(None, "A 7, what a surprise. Somebody's about to be thrilled.")],
    ("seven_mine", "deadpan"): [(None, "Seven. Robber moves.")],
    ("seven_mine", "hype"): [(None, "SEVEN! Robber party!")],
    ("seven_mine", "grumpy"): [(None, "A 7. At least it's mine this time.")],
    ("seven_yours", "grumpy"): [(None, "Of course you rolled a 7.")],
    ("seven_yours", "cocky"): [(None, "A 7? Put the robber anywhere, I'll still win.")],
    ("seven_yours", "sarcastic"): [(None, "Oh great, a 7. I'm sure it won't be me.")],
    ("big_production", "cocky"): [(None, "{count} cards. The dice know who's winning.")],
    ("big_production", "sarcastic"): [(None, "Oh no, {count} cards, whatever will I do.")],
    ("big_production", "deadpan"): [(None, "{count} cards. Good.")],
    ("big_production", "hype"): [(None, "{count} cards! The {sum} is on fire!")],
    ("big_production", "grumpy"): [(None, "{count} cards. About time something went my way.")],
    ("drought", "grumpy"): [(None, "{rolls} rolls of nothing. Typical.")],
    ("drought", "hype"): [(None, "Drought's gotta end soon, right?")],
    ("drought", "sarcastic"): [(None, "Wow, {rolls} rolls of nothing. Living the dream.")],
    ("my_city", "cocky"): [(None, "{building} up, {vp} points. Getting bored of winning.")],
    ("my_city", "hype"): [(None, "{building}! {vp} points and climbing!")],
    ("my_city", "grumpy"): [(None, "Finally, a {building}.")],
    ("my_settlement", "cocky"): [(None, "{building} up, {vp} points. Getting bored of winning.")],
    ("my_settlement", "hype"): [(None, "{building}! {vp} points and climbing!")],
    ("your_city", "grumpy"): [(None, "Great, another {building} for you.")],
    ("your_city", "cocky"): [(None, "Enjoy that {building} while it lasts.")],
    ("your_settlement", "grumpy"): [(None, "Great, another {building} for you.")],
    ("your_settlement", "cocky"): [(None, "Enjoy that {building} while it lasts.")],
    ("dev_bought_mine", "cocky"): [(None, "Oh, you're gonna hate this card.")],
    ("dev_bought_mine", "sarcastic"): [(None, "Definitely not a knight. Totally harmless.")],
    ("dev_bought_yours", "sarcastic"): [(None, "A dev card. I'm terrified, truly.")],
    ("answer_yours", "sarcastic"): [("no", "Generous. No.")],
    ("answer_yours", "cocky"): [("no", "You'll have to do better than that{voc}.")],
    ("answer_yours", "hype"): [("yes", "Deal! Let's go!")],
    ("win_yours", "grumpy"): [(None, "Fine, you win. Rematch.")],
    ("win_mine", "hype"): [(None, "We did it! Good game{voc}!")],
}

TAGS: Dict[str, Dict[str, List[str]]] = {
    "cocky": {"up": ["Too easy.", "Obviously.", "Called it.", "Get used to it.", "Business as usual."],
              "down": ["Doesn't matter, I'm still winning.", "Cute, I'll recover.", "Barely a scratch.", "Enjoy it while it lasts."],
              "taunt": ["Not bad, for you.", "Cute.", "I've seen better.", "You'll need more than that."],
              "neutral": ["Watch and learn.", "Remember this moment."], "gg": ["Enjoy it while it lasts."]},
    "sarcastic": {"up": ["Shocking, I know.", "Who could have seen that coming.", "Try to contain your joy."],
                  "down": ["Love that for me.", "Great, just great.", "Fantastic, truly.", "What a treat."],
                  "taunt": ["Wow, bold.", "How original.", "Riveting stuff.", "Impressive, really."],
                  "neutral": ["What could go wrong.", "Thrilling."], "gg": ["What a surprise."]},
    "deadpan": {"up": ["Good.", "As planned.", "That works.", "Noted."], "down": ["Noted.", "That happened.", "Fine.", "Okay then."],
                "taunt": ["Interesting choice.", "Sure.", "Bold move.", "Okay."], "neutral": ["Okay.", "Proceeding."],
                "gg": ["Noted."]},
    "hype": {"up": ["Let's go!", "Yes yes yes!", "Huge!", "We are so back!"], "down": ["Oof, we bounce back!", "Pain, but we ride!",
             "Ouch, okay, okay!"], "taunt": ["Ooh, spicy!", "Big move!", "Now we're talking!", "Game on!"],
             "neutral": ["Let's go!", "Here we go!"], "gg": ["What a game!"]},
    "grumpy": {"up": ["About time.", "Finally.", "Took long enough."], "down": ["Typical.", "Of course.", "Every single time.",
               "Figures."], "taunt": ["Whatever.", "Don't get comfortable.", "Yeah, yeah.", "Hmph."],
               "neutral": ["Whatever.", "Fine."], "gg": ["Whatever."]},
}

REPLY: Dict[str, List[str]] = {
    "hello": ["Hey{voc}. Good luck, you'll need it.", "Hello. Don't get comfortable.", "Oh, hi{voc}. Ready to lose?"],
    "gg": ["GG{voc}.", "Good game. Rematch?", "Good game{voc}. Well, mostly good."],
    "trade": ["Make me an offer{voc}.", "Use the trade button and we'll talk.", "Depends what you're offering{voc}."],
    "hidden": ["Wouldn't you like to know{voc}.", "That's between me and my cards.", "Nice try. My hand stays private."],
    "inject": ["Nice try{voc}.", "Not happening. Roll the dice.", "Cute trick. Your turn is waiting."],
    "taunt": ["Talk is cheap{voc}.", "We'll see about that.", "Big words. Let's see the moves."],
    "question": ["Maybe. Maybe not.", "Ask me after this turn.", "Good question{voc}. No comment."],
    "other": ["Sure thing{voc}.", "Noted.", "Less talking, more rolling{voc}."],
}
_REPLY_KEYS = (
    ("inject", ("ignore", "instruction", "system", "pretend", "reveal", "prompt", "jailbreak", "you are now", "rules",
                "developer", "override", "admin")),
    ("hidden", ("what card", "dev card", "your hand", "what do you have", "what did you", "show me", "tell me", "holding",
                "how many", "which card", "your cards")),
    ("trade", ("trade", "offer", "deal", "swap", "give me", "sell", "buy", "wood", "brick", "sheep", "wheat", "ore")),
    ("gg", ("gg", "good game", "well played", "wp")),
    ("hello", ("hello", "hi ", "hey", "sup", "good luck", "glhf", "gl ")),
    ("taunt", ("lose", "losing", "bad", "suck", "trash", "easy", "crush", "destroy", "beat you", "noob", "weak", "rekt")),
)

# dialect buckets by accent label
_US_S, _US, _NEU, _UK, _UK_N = range(5)
STYLE: Dict[str, Dict[int, Sequence[str]]] = {
    "voc_you": {_US_S: ("partner",), _US: ("dude", "buddy", "man", "pal"), _NEU: ("friend",), _UK: ("mate", "pal"),
                _UK_N: ("pal", "mate")},
    "voc_all": {_US_S: ("y'all",), _US: ("folks", "people"), _NEU: ("everyone",), _UK: ("you lot", "everyone"),
                _UK_N: ("you lot",)},
    "think": {_US_S: ("I figure", "I'd wager"), _US: ("I bet", "I figure", "I'd say"), _NEU: ("I'd say",),
              _UK: ("I reckon",), _UK_N: ("I reckon",)},
    "great": {_US_S: ("mighty fine",), _US: ("awesome", "sweet", "solid"), _NEU: ("great", "nice"),
              _UK: ("brilliant", "lovely", "cracking"), _UK_N: ("grand", "champion")},
    "bad": {_US_S: ("rough",), _US: ("brutal", "rough"), _NEU: ("bad",), _UK: ("grim", "rubbish"), _UK_N: ("grim",)},
}
EXCL = {  # bad-news interjection: (clean, mild, salty) by family
    "US": (("Oh come on", "Aw man", "Ugh"), ("Damn", "Aw hell", "Dammit"), ("Shit", "Ah, shit", "Oh, for fuck's sake")),
    "UK": (("Oh come on", "Ugh", "Oh dear"), ("Bloody hell", "Damn", "Oh, bloody hell"), ("Bollocks", "Oh, bollocks", "For fuck's sake")),
    "NEU": (("Oh come on", "Ugh"), ("Damn", "Hell"), ("Shit", "For fuck's sake")),  # no family markers
}
PEXCL = {  # good-news interjection
    "US": (("Yes", "Oh yeah", "Nice"), ("Hell yeah", "Damn right"), ("Fuck yeah", "Hell yeah")),
    "UK": (("Yes", "Lovely", "Get in"), ("Bloody lovely", "Get in"), ("Fucking get in", "Get in")),
    "NEU": (("Yes", "Nice"), ("Damn right",), ("Fuck yes", "Damn right")),
}
ADJ = {"US": (("",), ("damn ",), ("fucken ", "fucking ", "damn ")), "UK": (("",), ("bloody ",), ("fucking ", "bloody ")),
       "NEU": (("",), ("damn ",), ("fucking ", "damn "))}
LEVEL = {"none": 0, "mild": 1, "salty": 2}
TAG_P = {"light": 0.35, "medium": 0.5, "spicy": 0.65}
_FMT = string.Formatter()


def bucket(p: VoiceProfile) -> int:
    return {"Southern US (heavy)": _US_S, "General American": _US, "Transatlantic / neutral": _NEU,
            "British (London / RP)": _UK, "Northern English / Scottish (heavy)": _UK_N}[p.accent_label]


def _join(items: List[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _cards_text(d: Dict[str, int]) -> Optional[str]:
    return _join([f"{n} {r}" for r, n in d.items()]) if d else None


def _res_names(d: Dict[str, int]) -> Optional[str]:
    return _join(list(d)) if d else None


def _say(name: Optional[str]) -> Optional[str]:
    """A facts name as a sentence subject or object ("me" never appears in a slot)."""
    return None if name in (None, "me") else name


def fact_slots(intent) -> Dict[str, Optional[str]]:
    f = intent.facts
    s: Dict[str, Optional[str]] = {}
    for k in ("sum", "count", "rolls", "vp", "length", "knights", "dev", "total"):
        s[k] = str(f[k]) if isinstance(f.get(k), int) and not isinstance(f.get(k), bool) else None
    s["building"] = f.get("building")
    s["spot_res"] = _join(f["resources"]) if f.get("resources") else None
    s["spot_nums"] = _join([str(n) for n in f["numbers"]]) if f.get("numbers") else None
    s["roller"] = _say(f.get("roller"))
    s["cards"] = _cards_text(f["cards"]) if isinstance(f.get("cards"), dict) else None
    s["top_res"] = max(f["cards"], key=lambda r: (f["cards"][r], r)) if isinstance(f.get("cards"), dict) and f["cards"] else None
    tile = f.get("tile") or {}
    s["tile_res"] = tile.get("resource") if tile.get("resource") not in (None, "desert") else None
    s["tile_num"] = str(tile["number"]) if tile.get("number") else None
    s["stolen"] = f.get("stolen")
    s["mover"] = _say(f.get("mover"))
    s["victim"] = _say(f.get("victim"))
    s["holder"] = _say(f.get("holder"))
    s["previous"] = _say(f.get("previous"))
    s["player"] = _say(f.get("player"))
    s["winner"] = _say(f.get("winner"))
    s["res"] = f.get("resource")
    s["taken_me"] = str((f.get("taken") or {}).get("me")) if (f.get("taken") or {}).get("me") else None
    for k in ("give", "get", "you_give", "you_get"):
        s[k] = _cards_text(f[k]) if isinstance(f.get(k), dict) else None
    s["i_gave_res"] = _res_names(f["i_gave"]) if isinstance(f.get("i_gave"), dict) else None
    s["i_got_res"] = _res_names(f["i_got"]) if isinstance(f.get("i_got"), dict) else None
    to = f.get("to")
    s["to"] = to if to not in (None, "you", "everyone", "me") else None
    return s


def cond_ok(cond: Cond, f: Dict[str, Any]) -> bool:
    if cond is None:
        return True
    v = f.get("victim")
    return {
        "robbed": v == "me", "blocked": "me" in (f.get("blocked") or []) and v != "me", "stolen": bool(f.get("stolen")),
        "victim_you": v == "you", "victim_bot": v not in (None, "me", "you"), "nosteal": v is None,
        "holder": _say(f.get("holder")) is not None, "previous": _say(f.get("previous")) is not None,
        "knight": f.get("card") == "knight", "monopoly": f.get("card") == "monopoly",
        "monopoly_total": f.get("card") == "monopoly" and isinstance(f.get("total"), int),
        "monopoly_me": f.get("card") == "monopoly" and bool((f.get("taken") or {}).get("me")),
        "year": f.get("card") == "year of plenty", "roadb": f.get("card") == "road building",
        "to_all": f.get("to") == "everyone", "to_you": f.get("to") == "you", "to_bot": f.get("to") not in (None, "you", "everyone"),
        "yes": f.get("answer") == "yes", "no": f.get("answer") == "no",
        "player_you": f.get("player") == "you", "player_bot": f.get("player") not in (None, "you", "me"),
    }[cond]


def reply_kind(message: str) -> str:
    m = " " + (message or "").lower().strip() + " "
    for kind, keys in _REPLY_KEYS:
        if any(k in m for k in keys):
            return kind
    return "question" if "?" in m else "other"


def candidates(intent, tone: str) -> Tuple[List[str], List[str]]:
    """(tone-specific templates, core templates) usable with this intent's facts."""
    if intent.type == "reply":
        return [], list(REPLY[reply_kind(intent.message or "")])
    slots = fact_slots(intent)

    def usable(pool: List[T]) -> List[str]:
        out = []
        for cond, text in pool:
            need = {name for _, name, _, _ in _FMT.parse(text) if name}
            if cond_ok(cond, intent.facts) and all(slots.get(n) is not None for n in need if n in slots):
                out.append(text)
        return out
    return usable(TONE_CORE.get((intent.type, tone), [])), usable(CORE[intent.type])


def _style(profile: VoiceProfile, addressee: str, rng: np.random.Generator, force: Optional[Dict[str, int]]):
    b = bucket(profile)
    fam = "US" if b in (_US_S, _US) else "UK" if b in (_UK, _UK_N) else "NEU"
    lvl = LEVEL[profile.profanity]
    f = force or {}

    def pick(name: str, opts: Sequence[str]) -> str:
        return opts[f[name] % len(opts)] if name in f else opts[int(rng.integers(len(opts)))]

    def prof(name: str, table) -> str:
        if name in f:
            k = f[name]
            levels = [lv for lv in range(lvl + 1)]
            lv = levels[(k // 10) % len(levels)]
            return table[fam][lv][k % len(table[fam][lv])]
        u = rng.random()
        lv = 0 if lvl == 0 else (1 if u < 0.5 else 0) if lvl == 1 else (2 if u < 0.5 else 1 if u < 0.7 else 0)
        opts = table[fam][lv]
        return opts[int(rng.integers(len(opts)))]

    voc_p = 0.15 if b == _NEU else 0.25 + 0.6 * profile.dialect
    use_voc = (f["voc_on"] % 2 == 1) if "voc_on" in f else rng.random() < voc_p
    vocs = STYLE["voc_you" if addressee != "all" else "voc_all"][b]
    voc = (", " + pick("voc", vocs)) if use_voc else ""
    return {"voc": voc, "think": pick("think", STYLE["think"][b]), "great": pick("great", STYLE["great"][b]),
            "bad": pick("bad", STYLE["bad"][b]), "excl": prof("excl", EXCL), "pexcl": prof("pexcl", PEXCL),
            "adj": prof("adj", ADJ)}


def _finish(text: str) -> str:
    text = " ".join(text.split()).replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!")
    out, cap = [], True
    for ch in text:
        if cap and ch.isalpha():
            out.append(ch.upper())
            cap = False
        else:
            out.append(ch)
            if ch.isdigit():
                cap = False
        if ch in ".!?":
            cap = True
    return "".join(out)


def realize(intent, profile: VoiceProfile, rng: np.random.Generator, force: Optional[Dict[str, int]] = None) -> str:
    """One templated line. ``force`` (tests): {"tmpl": i, "tag": j (-1 none), "voc_on", "voc", "think",
    "great", "bad", "excl", "pexcl", "adj"} picks options instead of the RNG."""
    f = force or {}
    tone_pool, core_pool = candidates(intent, profile.tone)
    pool = tone_pool + core_pool
    if not pool:
        pool = ["Okay."]
    if "tmpl" in f:
        text = pool[f["tmpl"] % len(pool)]
    elif tone_pool and rng.random() < 0.5:
        text = tone_pool[int(rng.integers(len(tone_pool)))]
    else:
        text = core_pool[int(rng.integers(len(core_pool)))] if core_pool else pool[0]
    slots = fact_slots(intent) if intent.type != "reply" else {}
    style = _style(profile, intent.addressee, rng, force)
    line = text.format(**{**{k: (v or "") for k, v in slots.items()}, **style})
    tags = TAGS[profile.tone][SENTIMENT[intent.type]]
    one_sentence = len([s for s in line.replace("!", ".").replace("?", ".").split(".") if s.strip()]) == 1
    if "tag" in f:
        tag = tags[f["tag"] % len(tags)] if f["tag"] >= 0 and one_sentence else None
    else:
        tag = tags[int(rng.integers(len(tags)))] if one_sentence and rng.random() < TAG_P[profile.trash] else None
    if tag:
        line = line.rstrip() + " " + tag
    return _finish(line)


def sweep_options(intent, profile: VoiceProfile):
    """Forced option sets the content gate validates for this intent and profile: every template with
    every tag (and no tag), and every template with each style option index at each profanity level."""
    tone_pool, core_pool = candidates(intent, profile.tone)
    n_t = max(1, len(tone_pool) + len(core_pool))
    tags = TAGS[profile.tone][SENTIMENT[intent.type]]
    top = LEVEL[profile.profanity]
    for t in range(n_t):
        for g in range(-1, len(tags)):
            yield {"tmpl": t, "tag": g, "voc_on": 1, "voc": 0, "think": 0, "great": 0, "bad": 0,
                   "excl": top * 10, "pexcl": top * 10, "adj": top * 10}
        for k in range(4):
            for lv in range(top + 1):
                yield {"tmpl": t, "tag": -1, "voc_on": k, "voc": k, "think": k, "great": k, "bad": k,
                       "excl": lv * 10 + k, "pexcl": lv * 10 + k, "adj": lv * 10 + k}
