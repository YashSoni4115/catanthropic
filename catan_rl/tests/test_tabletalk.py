"""The chat model's wrapper: prompts match training, code supplies every fact, bad lines are refused (stub writer, no model)."""
import json
import sys
from pathlib import Path

from catan_rl.voice import reading as R
from catan_rl.voice import tabletalk as T

REC = {"speaker": "BLUE", "human": "RED", "winner": "", "game": 0, "step": 1, "turn": 30,
       "vps": {"RED": 6, "BLUE": 4, "WHITE": 3, "ORANGE": 9}, "cards": {"RED": 5, "BLUE": 3, "WHITE": 2, "ORANGE": 7},
       "devs": {"RED": 0, "BLUE": 1, "WHITE": 0, "ORANGE": 2},
       "facts": [{"kind": "near_win", "who": "ORANGE", "score": 7, "text": "orange is on 9, close to winning", "data": {"vp": 9}}],
       "table_talk": [{"text": "target orange, already at 9"}], "board": "orange: 9 pts", "moves": ["orange rolled a 8"],
       "memory": {"facts": [], "older": "", "recent": []}, "eligible": ["leader_close"]}


class Stub:
    """A writer that returns one fixed text and remembers what it was asked."""

    def __init__(self, text):
        self.text, self.calls = text, []

    def __call__(self, prompt, prefix, **kw):
        self.calls.append((prompt, prefix, kw))
        return self.text


def test_the_focus_note_comes_from_code_and_a_good_line_passes():
    w = Stub(" wtf block orange they have 9\n")
    line = T.Talker(w).table_line(REC, "leader_close")
    assert line == "wtf block orange they have 9"
    assert w.calls[0][1] == "focus: orange is on 9, close to winning\nsay:"  # the model continues code's note, it never writes it
    assert "You are blue." in w.calls[0][0]


def test_a_line_with_an_invented_fact_is_refused():
    assert T.Talker(Stub(" block orange they have 11")).table_line(REC, "leader_close") is None  # 11 is not in the situation
    assert T.Talker(Stub(" block green now")).table_line(REC, "leader_close") is None  # green is not in the game
    assert T.Talker(Stub(" block orange")).table_line(REC, "i_lead") is None  # a situation that does not apply
    def boom(*a, **k):
        raise RuntimeError("model gone")
    assert T.Talker(boom).table_line(REC, "leader_close") is None


def test_reading_a_typed_message_trusts_only_valid_readings():
    good = Stub('{"act":"claim","claim":"behind"}')
    assert T.Talker(good).read(REC, "BLUE", "RED", None, "im behind") == {"act": "claim", "claim": "behind"}
    assert good.calls[0][2]["greedy"] is True
    for bad in ('{"act":"build","kind":"settlement"}', '{"act":"claim","claim":"few_points"}', "not json", ""):
        assert T.Talker(Stub(bad)).read(REC, "BLUE", "RED", None, "x") == {"act": "other"}


def test_a_reply_may_not_contradict_the_codes_decision():
    reading = {"act": "claim", "claim": "behind"}
    dec, why = R.decide(reading, you_lead=True, your_cards=5, trusted=True)
    assert (dec, why) == ("decline", "lie_behind")
    w = Stub(" lol ur literally ahead, no")
    assert T.Talker(w).reply(REC, "BLUE", "RED", None, "im behind", reading, dec, why) == "lol ur literally ahead, no"
    assert w.calls[0][1] == "focus: they say they are behind; they lead, so their claim is false: no\nsay:"
    assert "Decision (set by code): decline, lie_behind" in w.calls[0][0]
    assert T.Talker(Stub(" ok fair, deal")).reply(REC, "BLUE", "RED", None, "im behind", reading, dec, why) is None
    assert T.Talker(Stub(" nah, no")).reply(REC, "BLUE", "RED", None, "im behind", reading, "accept", "behind") is None


def test_the_checker_accepts_the_hand_written_reply_bank():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "chat_data"))
    from user_replies import REPLIES
    for key, lines in REPLIES.items():
        dec = ("accept" if key.endswith("/accept") or key in ("deal", "recruit/accept") else
               "decline" if "/lie_" in key or key in ("weak", "dropped", "plea/weak", "offer/decline", "promise/distrust",
                                                      "behind/lie_behind", "recruit/decline") else "none")
        why = "dropped" if key == "dropped" else ""
        for line in lines:
            assert T.decision_ok(line.format(p="red", vp=6, res="ore"), dec, why), (key, line)


def test_prompts_are_the_training_prompts():
    reading = {"act": "plea"}
    p = T.reply_prompt(REC, "BLUE", "RED", "u kinda op rn", "pls", reading, "decline", "weak")
    assert p.startswith("Write one short line of Catan table talk answering the other player.")
    assert p.endswith('Meaning (checked by code): {"act":"plea"}\nDecision (set by code): decline, weak')
    assert json.loads(T.dumps({"b": 1, "a": 2})) == {"a": 2, "b": 1}


def _session():
    from catan_rl.tests.test_voice import play
    from catan_rl.voice.backends import TemplateBackend
    return play(300954, ["L2"] * 3, backend=TemplateBackend(), max_steps=60)


class Script:
    """A writer that answers the reading prompt with JSON and the reply prompt with a line."""

    def __init__(self, reading, line):
        self.reading, self.line, self.calls = reading, line, []

    def __call__(self, prompt, prefix, **kw):
        self.calls.append((prompt, prefix))
        return json.dumps(self.reading) if prompt.startswith("Read what") else self.line


def test_a_typed_reply_goes_through_the_model_with_the_code_deciding(monkeypatch):
    s = _session()
    bot = s.voice.bots[0]
    w = Script({"act": "smalltalk", "kind": "hello"}, " yo")
    monkeypatch.setattr(T, "get_talker", lambda: T.Talker(w))
    out = s.chat_human(f"{bot.lower()} hello", now=10.0)
    assert [o["color"] for o in out][1] == bot and out[1]["text"] == "yo" and out[1]["src"] == "chat_model"
    assert out[0]["reading"] == {"act": "smalltalk", "kind": "hello"}
    reply_prompt = w.calls[1][0]
    assert "Decision (set by code)" not in reply_prompt.split("They typed")[0]  # decided from public facts, not by the model
    assert "hidden" not in reply_prompt.lower()


def test_the_template_reply_is_the_fallback(monkeypatch):
    s = _session()
    bot = s.voice.bots[0]
    t = 10.0
    for w in (Script({"act": "smalltalk", "kind": "hello"}, " ok fair, deal blue block green"),  # fails the checker
              Script({"act": "counter_offer", "add": {"ore": 1}}, " yo"),  # offers are the trade window's job
              Script({"act": "build"}, " yo")):  # an invalid reading is "other": template reply
        monkeypatch.setattr(T, "get_talker", lambda w=w: T.Talker(w))
        t += 5
        out = s.chat_human(f"{bot.lower()} hello", now=t)
        assert out[-1]["src"] != "chat_model"
    monkeypatch.setattr(T, "get_talker", lambda: None)  # model off or not ready
    assert s.chat_human(f"{bot.lower()} sup", now=500.0)[-1]["src"] != "chat_model"


def test_a_tie_is_not_ahead_and_an_early_tie_is_no_threat(monkeypatch):
    s = _session()
    bot = s.voice.bots[0]
    tie = {c: 2 for c in s._order}
    real = T.records

    def flat(sess, moves, **kw):
        return [dict(r, vps=dict(tie)) for r in real(sess, moves, **kw)]
    monkeypatch.setattr(T, "records", flat)
    w = Script({"act": "claim", "claim": "behind"}, " ok fair, ur not the problem rn")
    monkeypatch.setattr(T, "get_talker", lambda: T.Talker(w))
    out = s.chat_human(f"{bot.lower()} im not even winning", now=10.0)
    assert out[-1]["src"] == "chat_model"  # a tied player is not "ahead": the claim is accepted, never called a lie
    assert "behind, so yes" in w.calls[1][1] or "they really are behind" in w.calls[1][1]


def test_known_misreadings_are_fixed_by_rules():
    t = T.Talker(Stub('{"act":"insult"}'))
    assert t.read(REC, "BLUE", "RED", None, "WTF WHY ME") == {"act": "accuse", "about": "robbed_me"}
    assert t.read(REC, "BLUE", "RED", None, "u dont even need that lol") == {"act": "accuse", "about": "lying"}
    assert t.read(REC, "BLUE", "RED", None, "skill issue") == {"act": "insult"}
    assert T.Talker(Stub('{"act":"smalltalk","kind":"hello"}')).read(REC, "BLUE", "RED", None, "why me") == {"act": "smalltalk", "kind": "hello"}


def test_unprompted_table_talk_is_rare_checked_and_optional(monkeypatch):
    s = _session()
    real = T.records

    def rigged(sess, moves, **kw):
        out = real(sess, moves, **kw)
        for r in out:
            r["eligible"], r["vps"] = ["i_lead"], {c: (6 if c == r["speaker"] else 3) for c in r["vps"]}
        return out
    monkeypatch.setattr(T, "records", rigged)
    w = Script({}, " dont all rob me at once pls")
    monkeypatch.setattr(T, "get_talker", lambda: T.Talker(w))
    s._tt_last = -100
    before = len(s.voice.chat)
    s._table_talk()
    new = s.voice.chat[before:]
    assert len(new) == 1 and new[0]["src"] == "chat_model" and new[0]["text"] == "dont all rob me at once pls"
    s._table_talk()  # too soon after the last one
    assert len(s.voice.chat) == before + 1
    monkeypatch.setattr(T, "get_talker", lambda: None)
    s._tt_last = -100
    s._table_talk()
    assert len(s.voice.chat) == before + 1
