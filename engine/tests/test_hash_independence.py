"""Games must not depend on PYTHONHASHSEED (str/Enum hashes are randomized per process)."""
import os
import subprocess
import sys

import pytest

CODE = """
import sys
from catanatron import Color, Game, RandomPlayer
from catanatron.players.minimax import AlphaBetaPlayer
cls = AlphaBetaPlayer if sys.argv[1] == "ab" else RandomPlayer
g = Game([cls(c) for c in (Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE)], seed=3)
g.play()
for r in g.state.action_records:
    print(repr((r.action, r.result)))
"""


def run(kind, hashseed):
    env = {**os.environ, "PYTHONHASHSEED": str(hashseed)}
    return subprocess.run([sys.executable, "-c", CODE, kind], env=env, capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("kind", ["random", "ab"])
def test_action_records_independent_of_hashseed(kind):
    a, b = run(kind, 0), run(kind, 1)
    assert a and a == b
