"""Separated RNG streams (fork patch): dice/steals independent of player policy and search."""
from catanatron import Color, Game, RandomPlayer
from catanatron.models.enums import ActionType
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.state import derive_streams

COLORS = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
N = 30


def dice(game):
    return [r.result for r in game.state.action_records if r.action.action_type == ActionType.ROLL]


def expected_dice(seed, n):
    rng = derive_streams(seed)["dice"]
    return [(rng.randint(1, 6), rng.randint(1, 6)) for _ in range(n)]


def make(seed, seat1):
    players = [RandomPlayer(c) for c in COLORS]
    players[1] = seat1(COLORS[1])
    return Game(players, seed=seed)


def test_policy_does_not_change_dice():
    for seed in (1, 2, 3):
        a, b = make(seed, RandomPlayer), make(seed, AlphaBetaPlayer)
        a.play(), b.play()
        n = min(N, len(dice(a)), len(dice(b)))
        assert n >= 20
        assert dice(a)[:n] == dice(b)[:n]
        assert a.state.colors == b.state.colors  # seat order from its own stream
        assert a.state.board.map.land_tiles.keys() == b.state.board.map.land_tiles.keys()


def test_same_seed_same_players_identical_records():
    for seat1 in (RandomPlayer, AlphaBetaPlayer):
        a, b = make(42, seat1), make(42, seat1)
        a.play(), b.play()
        assert [str(r) for r in a.state.action_records] == [str(r) for r in b.state.action_records]


def test_search_on_copies_does_not_advance_real_streams():
    g = make(5, AlphaBetaPlayer)
    g.play()
    d = dice(g)
    assert d == expected_dice(5, len(d))  # every real roll is the next draw of the dice stream


def test_copy_clones_streams():
    g = make(9, RandomPlayer)
    c = g.copy()
    for attr in ("dice_rng", "steal_rng"):
        assert getattr(c.state, attr) is not getattr(g.state, attr)
        assert getattr(c.state, attr).getstate() == getattr(g.state, attr).getstate()
        getattr(c.state, attr).random()
        assert getattr(c.state, attr).getstate() != getattr(g.state, attr).getstate()


def test_engine_ignores_global_random():
    import random
    random.seed(1); a = make(11, RandomPlayer)
    random.seed(2); b = make(11, RandomPlayer)
    tiles = lambda g: [(c, t.resource, t.number) for c, t in g.state.board.map.land_tiles.items()]
    assert tiles(a) == tiles(b) and a.state.colors == b.state.colors
    assert a.state.development_listdeck == b.state.development_listdeck


def test_playout_copies_do_not_replay_real_dice():
    from catanatron.players.playouts import run_playout
    g = make(13, RandomPlayer)
    real_next = derive_streams(13)["dice"].getstate()
    assert g.state.dice_rng.getstate() == real_next
    c = g.copy()
    c.state.reseed_rule_streams(c.state.random)
    assert c.state.dice_rng.getstate() != g.state.dice_rng.getstate()
    run_playout(g)  # must not touch the real streams
    assert g.state.dice_rng.getstate() == real_next
