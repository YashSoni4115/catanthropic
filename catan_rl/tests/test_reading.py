"""The reading format, the yes/no rule, and that the generated user-side training rows agree with that rule."""
import json
import sys
from pathlib import Path

from catan_rl.voice import reading as R

ROOT = Path(__file__).resolve().parents[2]


def test_valid_readings_and_bad_ones():
    assert R.valid({"act": "counter_offer", "give": {"sheep": 2}})
    assert R.valid({"act": "smalltalk", "kind": "hello"})
    assert R.valid({"act": "recruit", "targets": ["orange"]})
    assert R.valid({"act": "plea"})
    assert not R.valid({"act": "counter_offer", "give": {"gold": 2}})
    assert not R.valid({"act": "claim", "claim": "rich"})
    assert not R.valid({"act": "plea", "extra": 1})
    assert not R.valid({"act": "dance"})
    assert not R.valid("hello")


def test_decisions_come_from_public_facts_not_from_the_words():
    d = lambda r, **k: R.decide(r, **dict(dict(you_lead=False, your_cards=5, trusted=True), **k))
    behind = {"act": "claim", "claim": "behind"}
    assert d(behind) == ("accept", "behind")
    assert d(behind, you_lead=True) == ("decline", "lie_behind")  # they lead, so they are not behind
    few = {"act": "claim", "claim": "few_cards"}
    assert d(few, your_cards=2) == ("accept", "broke") and d(few, your_cards=6) == ("decline", "lie_broke")
    prom = {"act": "promise", "promise": "no_rob"}
    assert d(prom) == ("accept", "promise") and d(prom, trusted=False) == ("decline", "distrust")
    assert d({"act": "plea"}) == ("accept", "plea") and d({"act": "plea"}, you_lead=True)[0] == "decline"
    offer = {"act": "counter_offer", "add": {"ore": 1}}
    assert d(offer, value_ok=True)[0] == "accept" and d(offer, value_ok=False)[0] == "decline"
    assert d({"act": "smalltalk", "kind": "hello"})[0] == "none"
    assert d({"act": "recruit", "targets": ["red"]}, target_lead=True)[0] == "accept"


def test_meaning_text_exists_for_every_act():
    for r in ({"act": "counter_offer", "give": {"ore": 1}}, {"act": "reason", "reason": "build"}, {"act": "plea"},
              {"act": "claim", "claim": "bot_ahead"}, {"act": "accuse", "about": "lying"}, {"act": "other"},
              {"act": "recruit", "targets": ["red"]}, {"act": "smalltalk", "kind": "bye"}):
        assert R.meaning(r)


def test_phrase_bank_is_well_formed():
    sys.path.insert(0, str(ROOT / "scripts" / "chat_data"))
    import build_user_side as B
    import random
    from user_phrases import PHRASES
    from user_replies import REPLIES
    rec = {"game": 1, "speaker": "RED", "human": "BLUE", "vps": {"RED": 5, "BLUE": 4, "WHITE": 6, "ORANGE": 3},
           "cards": {"RED": 5, "BLUE": 2, "WHITE": 4, "ORANGE": 6}}
    rng, made = random.Random(0), 0
    for ctx, text, reading_t in PHRASES:
        for _ in range(6):
            pair = B.make(rec, rng, ctx, text, reading_t)
            assert pair, (text, reading_t)
            read, reply = pair
            r = json.loads(read["completion"])
            assert R.valid(r)
            made += 1
            assert "{" not in reply["completion"], reply["completion"]
    assert made > 600 and REPLIES
