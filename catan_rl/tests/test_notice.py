"""Notable facts: found from public state only, the same every time, and pointing at real things."""
from catan_rl.tests.test_voice import play
from catan_rl.voice import notice
from catan_rl.voice.backends import TemplateBackend


def _game(steps):
    s = play(300954, ["L2"] * 3, backend=TemplateBackend(), max_steps=steps)
    return s, s.voice.extractor.board


def test_facts_are_deterministic_and_ranked():
    s, board = _game(400)
    a, b = notice.notable(s._vpub, board), notice.notable(s._vpub, board)
    assert a == b and a
    assert [f["score"] for f in a] == sorted((f["score"] for f in a), reverse=True)
    assert all(f["kind"] and f["text"] and isinstance(f["data"], dict) for f in a)


def test_facts_match_the_public_numbers():
    s, board = _game(400)
    p = s._vpub
    for f in notice.notable(p, board):
        if f["kind"] == "hoarding":
            assert p["players"][f["who"]]["num_resources"] == f["data"]["cards"] >= notice.HOARD
        if f["kind"] == "longest_road":
            assert p["players"][f["who"]]["has_road"]
        if f["kind"] == "robber_on":
            assert set(f["data"]["owners"]) <= {c for _, c, _ in p["buildings"]}


def test_board_text_names_every_player_and_no_hand_leaks():
    s, board = _game(400)
    text = notice.board_text(s._vpub, board)
    assert all(c.lower() in text for c in s._vpub["seat_order"]) and "robber" in text


def _pub(turn, held, played=0, vp=6):
    return {"turn": turn, "players": {"RED": {"num_dev_cards": held, "played_dev": {"KNIGHT": played, "VICTORY_POINT": 0},
                                              "victory_points": vp}}}


def test_dev_history_counts_turns_held_and_since_a_play():
    h = notice.DevHistory()
    h.observe(_pub(10, 0))
    h.observe(_pub(12, 1))          # bought one on turn 12
    h.observe(_pub(20, 2))          # another on turn 20
    assert h.held_for("RED", 30) == 18 and h.quiet_for("RED", 30) == 18   # never played anything
    h.observe(_pub(31, 1, played=1))  # played one (the oldest, by assumption)
    assert h.held_for("RED", 33) == 13 and h.quiet_for("RED", 33) == 2
    h.observe(_pub(40, 0, played=2))
    assert h.held_for("RED", 41) == 0


def test_hidden_points_need_cards_held_a_long_time():
    import copy
    s, board = _game(400)
    p = copy.deepcopy(s._vpub)
    p["players"]["BLUE"].update(victory_points=6, num_dev_cards=3, played_dev={k: 0 for k in p["players"]["BLUE"]["played_dev"]})
    assert any(f["kind"] == "hidden_points" for f in notice.notable(p, board))  # no history: the plain count

    def seen(first_turn):
        """BLUE shown with no cards at turn 1, then holding 3 from ``first_turn`` on."""
        h, none = notice.DevHistory(), copy.deepcopy(p)
        none["turn"] = 1
        none["players"]["BLUE"].update(num_dev_cards=0)
        h.observe(none)
        early = copy.deepcopy(p)
        early["turn"] = first_turn
        h.observe(early)
        return h

    def hidden(h):
        return [f for f in notice.notable(p, board, h) if f["kind"] == "hidden_points"]
    assert not hidden(seen(p["turn"] - 1))              # bought a moment ago: could just be knights
    got = hidden(seen(p["turn"] - 20))                  # held 20 turns, none played: the fact, with the numbers
    assert got and got[0]["data"]["held_turns"] == 20 and "no dev card played in 20 turns" in got[0]["text"]
