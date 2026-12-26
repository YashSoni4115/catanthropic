"""Print what the notice module finds in a simulated game (a look at the facts, not a test).
usage: python scripts/show_notable.py [seed] [steps]"""
import sys

from catan_rl.tests.test_voice import play
from catan_rl.voice import notice
from catan_rl.voice.backends import TemplateBackend

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 300954
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
s = play(seed, ["L2"] * 3, backend=TemplateBackend(), max_steps=steps)
board = s.voice.extractor.board if hasattr(s.voice.extractor, "board") else None
print(notice.board_text(s._vpub, board), "\n")
for f in notice.notable(s._vpub, board, s.voice.devs):
    print(f"{f['score']:.1f}  {f['kind']:<14} {f['text']}")

print()
for bot in s.voice.bots:
    print(f"-- {bot.lower()} at the table:")
    for t in notice.table_talk(s._vpub, board, bot, history=s.voice.devs):
        print("  ", t["kind"], "|", t["text"])
