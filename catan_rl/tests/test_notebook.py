"""The memory block: facts from the public record, newest chat word for word, older chat squished."""
from catan_rl.voice.notebook import RECENT_LINES, notebook, render

MARKS = [{"n": 10, "kind": "rob", "actor": "WHITE", "victim": "RED"},
         {"n": 30, "kind": "rob", "actor": "WHITE", "victim": "RED"},
         {"n": 33, "kind": "rob", "actor": "WHITE", "victim": "BLUE"},
         {"n": 35, "kind": "act", "actor": "ORANGE"}]


def _chat(k):
    return [{"kind": "bot", "color": "ORANGE", "text": f"line {i}", "intent": "deal_pitch", "n": i} for i in range(k)]


def test_robberies_grudges_and_names():
    b = notebook(MARKS, [], listener="RED", speaker="BLUE", now=40)
    assert "white robbed red 2 times, last just now" in b["facts"]  # the human (red) is a player like the rest
    assert "white robbed me once, last just now" in b["facts"] and "i owe white one" in b["facts"]
    old = notebook(MARKS, [], listener="RED", speaker="BLUE", now=200)  # long ago: forgotten
    assert old["facts"] == [] and "i robbed" in " ".join(notebook(MARKS, [], "RED", "WHITE", 40)["facts"])
    assert "red has a grudge on white" in b["facts"]


def test_older_chat_is_squished_and_the_block_stays_small():
    short = notebook(MARKS, _chat(RECENT_LINES), "RED", "BLUE", 40)
    long = notebook(MARKS, _chat(300), "RED", "BLUE", 40)
    assert short["older"] == "" and len(long["recent"]) == RECENT_LINES
    assert long["older"].startswith("earlier: orange pitched a deal x") and len(render(long)) < 700
    assert long["recent"][-1] == "orange: line 299"


def test_a_promise_and_a_claim():
    chat = [{"kind": "human", "color": "RED", "text": "im behind", "n": 38, "claim": {"kind": "behind", "vp": 3}}]
    b = notebook([], chat, "RED", "BLUE", 40, promised=["BLUE"])
    assert "red promised me they wouldnt rob me" in b["facts"] and "red claimed \"behind\" (they were on 3 points then)" in b["facts"]
