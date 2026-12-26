"""Candidate report features: invariants on one real game (the noise tests decide which features are kept)."""
import pytest

from catan_rl.env import COLORS, CatanEnv
from catan_rl.eval import agents as A
from catan_rl.eval import gamereport as G


@pytest.fixture(scope="module")
def played():
    env = CatanEnv(track_viewers=[], record_events=False)
    env.reset(11, {c: A.get("value_function").factory(c) for c in COLORS})
    env.play()
    return env.game.state


def test_dice_accounting_is_consistent(played):
    r = G.analyze(played)
    assert r["rolls"] > 20 and r["sevens"] == sum(1 for x in played.action_records if x.action.action_type.value == "ROLL" and sum(x.result) == 7)
    for c, d in r["colours"].items():
        assert d.get("expected_cards", 0) > 0 and d["cards_received"] >= 0
        # the luck number is exactly (received + blocked) - expected, never negative-expected
        assert abs(d["dice_luck"] - (d["cards_received"] + d.get("cards_blocked", 0) - d["expected_cards"])) < 1e-2
    total_luck = sum(d["dice_luck"] for d in r["colours"].values())
    total_exp = sum(d["expected_cards"] for d in r["colours"].values())
    assert abs(total_luck) < 0.5 * total_exp  # luck is a deviation, small next to the cards that flowed


def test_robber_features_are_bounded(played):
    r = G.analyze(played)
    for d in r["colours"].values():
        if d.get("robber_decisions"):
            assert 0 <= d["robber_regret"] <= d["robber_decisions"]
            assert d["robber_best_taken"] <= d["robber_decisions"]
        assert d.get("obvious_taken", 0) <= d.get("obvious_targets", 0)
        assert d.get("steal_on_leader", 0) <= d.get("steals", 0)


def test_board_features_and_the_setup_picks(played):
    r = G.analyze(played)
    b = r["board"]
    assert set(b["scarcity"]) == {"WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"}
    assert len(b["greedy_seat_value"]) == 4 and b["fairness_spread"] >= 0
    picks = sorted(p["pick"] for d in r["colours"].values() for p in d["placement"])
    assert picks == list(range(8))
    for d in r["colours"].values():
        for p in d["placement"]:
            assert p["value"] <= p["best_available"] + 1e-9  # nobody took a spot better than the best that was on offer


def test_timeline_follows_the_turns(played):
    r = G.analyze(played)
    assert r["turns"] == len(r["timeline"]) and r["timeline"][-1]["turn"] == r["turns"]
    assert all(x["gap"] >= 0 for x in r["timeline"])


def test_dev_luck_and_hex_heat(played):
    r = G.analyze(played)
    for d in r["colours"].values():
        assert abs(d["dev_vp_luck"] - (d.get("dev_victory_point", 0) - d.get("dev_bought", 0) / 5)) < 1e-2
        assert len(d["hex_heat"]) <= 3
        for h in d["hex_heat"]:
            assert 0 <= h["blocked"] <= h["rolled"] and h["weight"] > 0
        assert d["robber_exposure"] == d.get("cards_blocked", 0)


def test_scarce_resources_list_their_spots_and_who_took_them(played, monkeypatch):
    monkeypatch.setattr(G, "STRONG_RES_DOTS", 5)  # a stricter bar: more resources become scarce on this board
    r = G.analyze(played)
    assert r["board_flags"] and all(f["resource"] in r["board"]["scarce"] for f in r["board_flags"])
    for f in r["board_flags"]:
        assert f["good_spots"] == len(f["spots"]) and f["independent"] <= max(1, f["good_spots"])
        for sp in f["spots"]:
            assert sp["pick"] is None or 1 <= sp["pick"] <= 8
            assert (sp["pick"] is None) == (sp["taken_by"] is None)


def test_the_banner_names_a_first_pick_that_took_the_only_spot_and_stays_quiet_otherwise():
    from catan_rl.eval import report as R
    dead = {"board_flags": [{"resource": "ORE", "good_spots": 0, "independent": 0, "spots": []}]}
    assert R.board_flags(dead) == []  # a dead resource is common: counted in the board section, not bannered
    one = {"board_flags": [{"resource": "ORE", "good_spots": 2, "independent": 1, "spots": [
        {"node": 9, "dots": 8, "desc": "ore 6, wood 2, desert", "taken_by": "WHITE", "pick": 1, "final_owner": "WHITE"}]}]}
    text = "\n".join(R.board_flags(one))
    assert "ore has only one strong spot" in text and "white took it with pick 1 of 8" in text and "draft-position luck" in text
    late = {"board_flags": [{"resource": "ORE", "good_spots": 1, "independent": 1, "spots": [
        {"node": 9, "dots": 8, "desc": "ore 6", "taken_by": "RED", "pick": 6, "final_owner": "RED"}]}]}
    assert R.board_flags(late) == []  # a late pick: scarcity did not decide it, so no banner
    assert R.board_flags({"board_flags": []}) == []
