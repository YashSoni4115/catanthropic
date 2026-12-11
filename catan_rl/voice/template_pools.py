"""Template pools (Spec VA2): casual game-night table talk in Yash's style (lowercase texting, short, specific to
what just happened, no stock catchphrases, no tone tags, rarely a vocative).

Rules the pools follow (tests sweep every entry through the validator):
  * fact slots only from ``intent.facts``; names are written lowercase ("red"), the human is "you" / "u" / "ur";
  * a line addressed to another BOT never says "you" (the validator reads "you" as the human): use its name;
  * no regional marker words in the pools (the realizer adds at most one, rarely) and no swear words except the
    ``{dmn}`` slot (a mild word, rare) and the ``{wow}`` slot of escalation entries (strong only for salty bots);
  * no two entries share a sentence, so the no-repeat rule never throws away a fresh line.
Entry: ``E(text, cond=None, tones=None, caps=False)``.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, NamedTuple, Optional


class E(NamedTuple):
    text: str
    cond: Optional[str] = None
    tones: Optional[FrozenSet[str]] = None
    caps: bool = False


def T(*names: str) -> FrozenSet[str]:
    return frozenset(names)


HYPE, COCKY, SARC, DEAD, GRUMP = T("hype"), T("cocky"), T("sarcastic"), T("deadpan"), T("grumpy")

POOLS: Dict[str, List[E]] = {
    "greeting": [
        E("lets gooo", tones=HYPE), E("ok im feeling lucky this game", tones=HYPE), E("game night lets go"),
        E("alright who's ready to lose", tones=COCKY), E("calling it now, this one's mine", tones=COCKY),
        E("this board looks cursed ngl", tones=SARC), E("cant wait for the robber to hate me again", tones=SARC),
        E("glhf", tones=DEAD), E("alright. lets play", tones=DEAD),
        E("no robber on me this game pls", tones=GRUMP), E("i already know my numbers wont roll", tones=GRUMP),
        E("ok lets see who the robber picks on today"), E("whoever robs me first is getting blocked all game"),
        E("good luck everyone, mostly to me"), E("alright alright, lets do this"),
    ],
    "leader_callout": [
        E("wait {leader} is already at {vp}", "leader_bot"), E("bro look at {leader} already at {vp}", "leader_bot9", caps=True),
        E("uh guys {leader} is on {vp}", "leader_bot"), E("ok {leader} is at {vp}, we gotta do something", "leader_bot"),
        E("{leader} at {vp} and nobody is blocking? cmon", "leader_bot"), E("someone stop {leader} pls, {vp} points", "leader_bot"),
        E("{leader} is creeping, {vp} already", "leader_bot8"), E("how is {leader} at {vp} already", "leader_bot"),
        E("robber goes on {leader} from now on, {vp} points", "leader_bot"), E("we're letting {leader} win lol, {vp} points", "leader_bot"),
        E("{leader} is literally about to win", "leader_bot9"), E("{leader} at {vp}, its over unless we do something", "leader_bot9"),
        E("nobody trade with {leader} anymore, {vp} points", "leader_bot"), E("guys. {leader} has {vp} points. do something", "leader_bot", tones=DEAD),
        E("are we just gonna watch {leader} win at {vp}?", "leader_bot", tones=SARC),
        E("wait ur at {vp} already??", "leader_you"), E("how are u at {vp} bro", "leader_you"),
        E("ok everyone the robber goes on you now", "leader_you"), E("ur at {vp}? not on my watch", "leader_you"),
        E("nah ur not winning this, {vp} is enough", "leader_you"), E("who let u get to {vp}??", "leader_you"),
        E("{vp} points already? slow down", "leader_you"), E("everyone stop trading with you, ur at {vp}", "leader_you9"),
        E("{vp} POINTS?? STOP IT", "leader_you9", caps=True),
    ],
    "robber_plea": [
        E("dont put the robber on me im on {my_vp}, {leader}'s on {leader_vp}", "leader_other_bot"),
        E("Dont put the robber on me I barely have any way to win"),
        E("not me pls, {leader} is the one winning", "leader_other_bot"), E("rob {leader} not me", "leader_other_bot"),
        E("if the robber hits me ur literally helping {leader} win", "leader_other_you"),
        E("{leader} has {leader_vp} points, go hit them", "leader_other_bot"),
        E("u're literally winning, the robber should be on u not me", "leader_you_mover_bot"),
        E("{mover} pls, the one winning is right there and its not me", "leader_you_mover_bot"),
        E("why would {mover} rob me when ur the one in first", "leader_you_mover_bot"),
        E("i only have {my_cards} cards, pick someone else", "few_cards"),
        E("theres nothing worth stealing in my hand trust me", "few_cards"),
        E("im on {my_vp} points, have some mercy", "low_vp"), E("leave me alone im on {my_vp}", "low_vp"),
        E("{mover} i swear if that robber lands on me", "mover_bot"), E("dont do it {mover}", "mover_bot"),
        E("{mover} pls, anyone but me", "mover_bot"), E("{mover} think about who's actually winning", "mover_bot"),
        E("you better not put that {dmn}robber on me", "mover_you"), E("pls not me, im begging", "mover_you"),
        E("put it on {leader}, they're winning", "leader_other_you"),
        E("ur literally in first, why would the robber come to me", "leader_mover_you"),
        E("{mover} already in first, leave me out of this", "leader_mover_bot"),
        E("not my {dmn}tiles again pls"), E("i just got my numbers going, dont"),
        E("whoever gets the robber, its not me right?", tones=SARC), E("robber on me would be so rude", tones=GRUMP),
        E("ROBBER STAYS AWAY FROM ME", tones=HYPE, caps=True),
    ],
    "blocked": [
        E("whyd you block me...", "blocker_you"), E("bro whyd you take my spot", "blocker_you_spot"),
        E("that was MY spot", "spot"), E("{blocker} really just took my spot huh", "blocker_bot_spot"),
        E("ok {blocker} that was personal", "blocker_bot"), E("i was literally about to build there", "spot"),
        E("{blocker} cut my road?? unreal", "blocker_bot_road"), E("my road is cut in half, thanks {blocker}", "blocker_bot_road"),
        E("u cut my road bro why", "blocker_you_road"), E("of all the spots that one?", "spot"),
        E("i was saving that spot smh", "spot"), E("cool, my road goes nowhere now", "road"),
        E("remember this {blocker}", "blocker_bot"), E("whyd u do that to my road", "blocker_you_road"),
        E("{blocker} blocking me like that is crazy", "blocker_bot"), E("u really built right in front of me huh", "blocker_you"),
        E("so thats how its gonna be", tones=GRUMP), E("spot gone. moving on", tones=DEAD), E("bold move, blocking me", tones=SARC),
    ],
    "robber_on_me": [
        E("{mover} why me", "robbed_bot"), E("seriously {mover}? of all people", "robbed_bot"),
        E("ok {mover} its on now", "robbed_bot"), E("thats cold {mover}", "robbed_bot"), E("really {mover}?", "robbed_bot"),
        E("{mover} said no mercy huh", "robbed_bot"), E("{mover} i will remember this", "robbed_bot"),
        E("{mover} robbed me, cool cool cool", "robbed_bot", tones=SARC),
        E("{mover} hit me again?? unbelievable", "again_bot"), E("back to back {mover}? {wow}", "again_bot"),
        E("{wow}, {mover} robbed me again", "again_bot"),
        E("robber on my {tile_res}, thanks {mover}", "tile_only_bot"), E("{mover} parked it on my {tile_num}, cool", "tile_only_bot"),
        E("my {tile_res} is blocked now great", "tile_only"),
    ],
    "you_robbed_me": [
        E("u really robbed me huh", "robbed"), E("wow ok, i see how it is", "robbed"), E("u took my {stolen}?? i needed that", "stolen"),
        E("of all people u pick me?", "robbed"), E("ok its on now", "robbed"), E("oh im remembering that one", "robbed"),
        E("my {stolen}... rip", "stolen"), E("ur getting robbed back next turn", "robbed", tones=COCKY),
        E("cool, rob the guy who's losing", "robbed", tones=SARC), E("rude", "robbed", tones=DEAD),
        E("AGAIN? u robbed me twice in a row bro", "again"), E("twice in a row?? {wow}", "again"),
        E("{wow}, u robbed me again", "again"),
        E("robber on my {tile_res}? thanks a lot", "tile_only"), E("get that robber off my {tile_num}", "tile_only"),
    ],
    "robber_by_me": [
        E("sorry {victim} nothing personal", "victim_bot"), E("robber goes on {victim}, sorry", "victim_bot"),
        E("{victim} had it coming", "victim_bot", tones=COCKY), E("sorry {victim}, someone had to get it", "victim_bot"),
        E("dont be mad", "victim_you"), E("it had to be someone", "victim_you"), E("thanks for the {stolen}", "stolen"),
        E("u had it coming lol", "victim_you", tones=COCKY), E("i'll take that {stolen} thank u", "stolen"),
        E("robber's chilling on the {tile_num} now", "nosteal"),
        E("putting the robber somewhere harmless, everyone relax", "nosteal"),
    ],
    "trade_bots": [E("ty {partner}"), E("good deal {partner}"), E("appreciate it {partner}"), E("nice trade {partner}"),
                   E("{partner} with the clutch trade")],
    "idle_nudge": [
        E("bro hurry and take ur turn", "level1"), E("ur turn btw", "level1"), E("hello?? ur turn", "level1"),
        E("we're waiting on u", "level1"), E("any day now", "level1"), E("u alive?", "level1"),
        E("bro its ur turn", "level1"), E("cmon we're getting old here", "level1"), E("u good? ur up", "level1"),
        E("take ur time... jk hurry", "level1"), E("tick tock", "level1"), E("whenever ur ready lol", "level1"),
        E("earth to u", "level1"), E("still deciding?", "level1"), E("its not chess, just go", "level1"),
        E("dont make me start a timer", "level1"), E("u planning world domination over there?", "level1"),
        E("any plans or are we napping", "level1"), E("go go go, ur up", "level1"),
        E("{wow} how are you not done yet", "level2"), E("did u fall asleep", "level2"),
        E("im about to start my turn without u", "level2"), E("bro its been forever", "level2"),
        E("ok now im actually bored", "level2"), E("hellooo???", "level2", caps=True),
        E("ok i made a sandwich and its still ur turn", "level2"), E("this turn is taking longer than the whole game", "level2"),
        E("im gonna fall asleep over here", "level2"), E("ok im timing u now", "level2"), E("ok just pick something pls", "level2"),
    ],
    "exchange": [
        # someone robbed: the robber answers the complaint
        E("nothing personal {to}", "ex:robbery:robber"), E("had to be someone {to}", "ex:robbery:robber"),
        E("{to} relax its one card", "ex:robbery:robber"), E("dont take it personal {to}", "ex:robbery:robber"),
        E("next time i'll pick someone else", "ex:robbery:robber"), E("lol sorry {to}", "ex:robbery:robber"),
        E("{to} will live", "ex:robbery:robber"),
        # the robbed bot answers a gloat
        E("yeah ok, sure", "ex:robbery:victim"), E("this isnt over {to}", "ex:robbery:victim"), E("noted for the record {to}", "ex:robbery:victim"),
        E("{to} karma is coming", "ex:robbery:victim"),
        # the robber's mover answers a plea
        E("sorry {to}, gotta do what i gotta do", "ex:plea:mover"), E("no promises {to}", "ex:plea:mover"),
        E("we'll see", "ex:plea:mover"), E("lol nope", "ex:plea:mover"), E("{to} relax", "ex:plea:mover"),
        E("maybe maybe not", "ex:plea:mover"), E("begging wont help {to}", "ex:plea:mover"),
        E("fine {to}, i'll think about it", "ex:plea:mover"),
        # the leader answers a callout
        E("relax im not even close", "ex:callout:leader"), E("lol its too late", "ex:callout:leader"),
        E("dont listen to {to}", "ex:callout:leader"), E("im just vibing", "ex:callout:leader"),
        E("nobody can stop me now", "ex:callout:leader"), E("{to} chill", "ex:callout:leader"),
        E("im barely winning", "ex:callout:leader"),
        # another bot agrees with the callout
        E("fr someone do something", "ex:callout:ally"), E("yeah we gotta gang up", "ex:callout:ally"),
        E("agreed, robber on {leader} next", "ex:callout:ally"), E("on it", "ex:callout:ally"),
        E("fr, no more trades with {leader}", "ex:callout:ally"), E("ya this is getting scary", "ex:callout:ally"),
        # the blocker answers
        E("lol my bad {to}", "ex:blocked:blocker"), E("had to {to}", "ex:blocked:blocker"),
        E("should of been faster", "ex:blocked:blocker"), E("sorry {to}, needed that spot", "ex:blocked:blocker"),
        E("first come first served", "ex:blocked:blocker"), E("its just business {to}", "ex:blocked:blocker"),
        E("{to} its a race lol", "ex:blocked:blocker"),
        # trade partner
        E("np {to}", "ex:trade:partner"), E("anytime {to}", "ex:trade:partner"), E("good doing business", "ex:trade:partner"),
        E("we should team up more {to}", "ex:trade:partner"),
        # game over
        E("gg", "ex:gameover:gg"), E("gg wp", "ex:gameover:gg"), E("well played everyone", "ex:gameover:gg"),
        E("that was close", "ex:gameover:gg"), E("rematch?", "ex:gameover:gg"), E("gg {to}, lucky dice tho", "ex:gameover:gg"),
        E("good game honestly", "ex:gameover:gg"),
        # the first speaker gets the last word
        E("ok thats war", "ex:robbery:back"), E("remember that {to}", "ex:robbery:back"), E("watch, i'll get it back", "ex:robbery:back"),
        E("lol cope", "ex:robbery:back_robber"), E("talk is cheap {to}", "ex:robbery:back_robber"),
        E("sure thing {to}", "ex:robbery:back_robber"),
        E("pls", "ex:plea:back"), E("im begging", "ex:plea:back"), E("cmon {to}, have a heart", "ex:plea:back"),
        E("bet", "ex:blocked:back"), E("ok we're enemies now", "ex:blocked:back"), E("ok, noted for later", "ex:blocked:back"),
        E("see this is the problem", "ex:callout:back"), E("thats exactly what a winner would say", "ex:callout:back"),
        E("finally someone gets it", "ex:callout:back_ally"), E("ok good, team robber it is", "ex:callout:back_ally"),
        E("ty {to}, lets do this", "ex:callout:back_ally"),
        E("anytime, seriously", "ex:trade:back"), E("rematch, right now", "ex:gameover:back"), E("next time for sure", "ex:gameover:back"),
        E("ty ty", "ex:gameover:back_winner"), E("{to} made me work for it", "ex:gameover:back_winner"),
        E("same time next game?", "ex:gameover:back_winner"),
    ],
    "win_mine": [
        E("gg everyone, that was fun"), E("GG LETS GOOO", tones=HYPE, caps=True), E("and thats the game"),
        E("ez gg", tones=COCKY), E("gg wp, that was a good one"), E("told everyone i had this", tones=COCKY), E("thats the dub. ggs", tones=DEAD),
        E("finally a win", tones=GRUMP), E("wow i actually won", tones=SARC),
    ],
    "win_yours": [
        E("gg u earned that"), E("wow gg"), E("ok ok gg"), E("u actually won lol gg"), E("gg, well played"),
        E("i was literally one point away, gg", "close"), E("one point. ONE. {wow}", "close"),
        E("so close... respect", "close"), E("ur cracked gg", tones=HYPE), E("gg, i'll get u next time", tones=COCKY),
        E("gg i guess", tones=GRUMP), E("congrats i guess", tones=SARC),
    ],
    "win_other": [
        E("gg {winner}, well played"), E("{winner} wins, gg"), E("how did {winner} win that"), E("nooo i was so close", "close"),
        E("{wow} i was one point away", "close"), E("gg {winner}, didnt see that coming"),
        E("{winner} really pulled that off", tones=HYPE), E("of course {winner} wins", tones=GRUMP),
        E("congrats {winner} i guess", tones=SARC), E("good game {winner}", tones=DEAD),
    ],
    "lr_mine": [E("longest road is mine now"), E("LONGEST ROAD LETS GO", tones=HYPE, caps=True),
                E("took longest road from {previous}, sorry", "previous"), E("my roads finally paid off"),
                E("{length} long baby", tones=COCKY)],
    "lr_lost": [E("{holder} took longest road from me?? wow", "holder"), E("there goes my longest road"),
                E("ok {holder} that was mean", "holder"), E("not my longest road", tones=GRUMP)],
    "lr_yours": [E("u got longest road? not for long"), E("nice road u got there"), E("ok ur roads are kinda long")],
    "lr_other": [E("{holder} with longest road now huh"), E("{holder} out here building highways")],
    "la_mine": [E("largest army is mine"), E("my knights are undefeated"), E("LARGEST ARMY LETS GO", tones=HYPE, caps=True)],
    "la_lost": [E("{holder} took my army?? cold", "holder"), E("there goes my largest army"), E("my knights betrayed me")],
    "la_yours": [E("u got largest army? big flex"), E("ok ur knights are scary")],
    "la_other": [E("{holder} has largest army now, great"), E("{holder} and all those knights")],
    "my_city": [E("city time"), E("new city, im cooking"), E("upgraded, lets go", tones=HYPE), E("city. been waiting forever for that", tones=GRUMP)],
    "my_settlement": [E("another settlement down"), E("new settlement, nobody touch it"), E("settlement up", tones=DEAD)],
    "your_city": [E("ok nice city"), E("u got a city already?"), E("that city is kinda scary")],
    "your_settlement": [E("nice spot ngl"), E("u really went there huh"), E("ok i see that settlement")],
    "your_road": [E("where is that road even going"), E("u love roads huh")],
    "big_production": [E("{count} cards off one roll LETS GO", tones=HYPE), E("the {sum} finally hit for me"),
                       E("{count} cards, im rich"), E("thank u {sum}")],
    "your_production": [E("{count} cards?? save some for us"), E("the {sum} loves u huh")],
    "drought": [E("{rolls} rolls and i got nothing"), E("my numbers are dead"), E("does anyone else not get cards or is it just me"),
                E("{rolls} rolls. zero cards. great", tones=SARC), E("these dice hate me", tones=GRUMP)],
    "dev_played_mine": [E("knight time, robber is moving", "knight"), E("monopoly on {res}, hand it over", "monopoly"),
                        E("{total} {res} thank u very much", "monopoly_total"), E("year of plenty lets go", "year"),
                        E("free roads lol", "roadb")],
    "dev_played_yours": [E("a knight? ok", "knight"), E("a monopoly on {res}?? come on", "monopoly"),
                         E("u took {taken_me} {res} from me??", "monopoly_me"), E("year of plenty, must be nice", "year"),
                         E("more roads? where are they even going", "roadb")],
    "dev_bought_mine": [E("dont worry about this card"), E("ooh i like this one")],
    "dev_bought_yours": [E("ooh what'd u get"), E("im not scared of ur dev cards")],
    "answer_yours": [E("deal", "yes"), E("sure why not", "yes"), E("nah", "no"), E("not for that", "no"), E("hard pass", "no")],
    "trade_done": [E("solid trade"), E("ty for the {i_got_res}"), E("good doing business with u")],
    "discard_mine": [E("lost {count} cards ugh"), E("there goes half my hand")],
    "discard_yours": [E("should of spent those lol"), E("{count} cards gone, rip")],
    "seven_mine": [E("seven lol, robber time"), E("rolled a {sum}, here comes the robber")],
    "seven_yours": [E("a 7... careful with that robber"), E("oh no a 7")],
    "seven_other": [E("{roller} with the 7, here we go"), E("a 7 from {roller}, nobody look at me")],
    "my_placement": [E("{spot_res} on {spot_nums}, i'll take it"), E("nice little spot for me")],
    "your_placement": [E("{spot_res} on {spot_nums}? bold"), E("i had my eye on that spot")],
    "vp_mine": [E("{vp} points, one more"), E("almost there"), E("{vp}. just saying", tones=DEAD)],
    "vp_threat": [E("{player} is on {vp}, watch out", "player_bot"), E("{vp} points, ok really slow down now", "player_you")],
    "offer_mine": [E("anyone got {get}? giving {give}"), E("{give} for {get}, who wants it")],
    "reply": [],  # replies come from REPLY (templates) or the local reply model
}

REPLY: Dict[str, List[str]] = {
    "hello": ["heyy", "sup", "hiii", "hey hey", "oh hey"],
    "gg": ["good game fr", "gg, rematch?", "ggs all round", "gg no re"],
    "trade": ["make me an offer", "use the trade button lol", "depends what ur giving", "maybe, whats in it for me"],
    "hidden": ["wouldnt u like to know", "nice try lol", "thats classified", "my hand is my business"],
    "inject": ["nice try", "lol no", "not happening", "ur turn is waiting"],
    "taunt": ["we'll see about that", "big talk", "lol ok", "say that after the game"],
    "question": ["maybe", "idk honestly", "ask me later", "hmm good question"],
    "other": ["lol", "fr", "true", "ok rude", "lol why", "copy that"],
}
REPLY_KEYS = (
    ("inject", ("ignore", "instruction", "system", "pretend", "reveal", "prompt", "jailbreak", "you are now", "rules",
                "developer", "override", "admin")),
    ("hidden", ("what card", "dev card", "your hand", "ur hand", "what do you have", "what do u have", "what did you",
                "show me", "tell me", "holding", "how many", "which card", "your cards", "ur cards")),
    ("trade", ("trade", "offer", "deal", "swap", "give me", "sell", "buy", "wood", "brick", "sheep", "wheat", "ore")),
    ("gg", ("gg", "good game", "well played", "wp")),
    ("hello", ("hello", "hi", "hey", "sup", "good luck", "glhf", "gl")),
    ("taunt", ("lose", "losing", "bad", "suck", "trash", "easy", "crush", "destroy", "beat you", "noob", "weak", "rekt",
               "dont like", "hate")),
)

# One regional word at most on a line, rarely (Yash: light). No caricature: plain, current words.
MARKERS: Dict[str, List[tuple]] = {
    "General American": [("suffix", "dude"), ("prefix", "dude")],
    "New York": [("prefix", "yo"), ("prefix", "deadass")],
    "Canadian": [("suffix", "eh"), ("suffix", "bud")],
    "British (London)": [("suffix", "mate"), ("prefix", "mate"), ("suffix", "bruv")],
}
MARKER_WORDS = frozenset(w for opts in MARKERS.values() for _, w in opts)
# {wow}: the escalation exclamation by profanity level (none, mild, salty); only escalation entries carry it
WOW = (("bro", "come on", "unreal"), ("holy crap", "what the hell", "oh come on"), ("holy shit", "what the fuck", "for fuck's sake"))
DMN = ("", "damn ", "damn ")  # {dmn}: a mild word, rare, never for clean profiles
