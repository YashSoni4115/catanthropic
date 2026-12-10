"""D0 road audit: hand-built positions (board from seed 300690) and a smoke run (seed 300691)."""
from catanatron import Color, Game, RandomPlayer

from catan_rl.env import COLORS
from catan_rl.eval import road_audit as R

SEED = 300690


def _setup():
    board = Game([RandomPlayer(c) for c in COLORS], seed=SEED).state.board
    adj = R.adjacency(board)
    ports = set().union(*board.map.port_nodes.values())
    for u in sorted(adj):
        for v in adj[u]:
            ws = [w for w in adj[v] if w != u]
            if u in ports or v in ports or len(ws) < 2:
                continue
            # the w's must be mutually legal and not adjacent to u
            if any(x in adj[u] for x in ws) or any(y in adj[x] for x in ws for y in ws):
                continue
            board.build_settlement(Color.BLUE, u, initial_build_phase=True)
            board.build_road(Color.BLUE, (u, v))
            return board, adj, u, v, ws
    raise AssertionError("no suitable edge")


def _classify(board, adj, u, v):
    return R.classify(board, adj, Color.BLUE, (u, v), 0, {r: 0 for r in R.RES}, False, {})


def test_open_spot_road_is_not_dead():
    board, adj, u, v, ws = _setup()
    for w in ws[1:]:
        board.build_settlement(Color.RED, w, initial_build_phase=True)
    rec = _classify(board, adj, u, v)
    assert rec["spot"] and not rec["dead"]


def test_fully_blocked_road_is_dead():
    board, adj, u, v, ws = _setup()
    for w in ws:
        board.build_settlement(Color.RED, w, initial_build_phase=True)
    rec = _classify(board, adj, u, v)
    assert rec["dead"] and not rec["spot"] and not rec["longest"] and not rec["port"]


def test_path_to_open_sees_a_blocking_road():
    """Regression: D0's "blocks" compared the opponent's distance after the build with a
    before-distance that already treated the edge as blocked, so it was always False."""
    class Board:
        def __init__(self):
            self.roads, self.buildings = {}, {}
    adj = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3]}
    b = Board()
    b.buildings[0] = (Color.RED, "SETTLEMENT")
    before = R.path_to_open(b, adj, Color.RED)
    assert before == 2  # 1 is next to RED's settlement, 2 is the nearest open spot
    b.roads[(1, 2)] = Color.BLUE
    assert R.path_to_open(b, adj, Color.RED) > before


def test_spare_wood_brick():
    h = dict(WOOD=1, BRICK=1, SHEEP=0, WHEAT=0, ORE=0)
    assert R.spare_wood_brick(h)
    assert not R.spare_wood_brick({**h, "SHEEP": 1, "WHEAT": 1})
    assert not R.spare_wood_brick({**h, "WHEAT": 2, "ORE": 3})
    assert not R.spare_wood_brick({**h, "BRICK": 0})


def test_smoke_and_stats():
    res = R.run(["weighted_random", "value_function"], [SEED + 1], workers=1)
    assert len(res) == 8
    for r in res:
        assert r["roads"], "expected post-setup roads"
        for x in r["roads"]:
            assert x["dead"] == (not (x["spot"] or x["longest"] or x["port"]))
    s = R.summarize(res, "value_function")
    assert s["games"] == 4 and s["roads"] >= s["dead"] >= 0
    d = R.paired_share_diff(res, "weighted_random", "value_function", n_boot=200)
    assert d["n_seeds"] == 1
