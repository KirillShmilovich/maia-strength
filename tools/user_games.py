"""Fetch the user's games for all pools and score them (used by estimate.py too)."""
import sys, json
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathlib import Path
from mstrength import lichess, chesscom
from mstrength.maia import Maia3Scorer
from mstrength.score import score_games
cache = ROOT / 'data' / 'cache'
LI, CC, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
pools = {}
for sp in ("bullet", "blitz", "rapid"):
    pools[("lichess", sp)] = lichess.fetch_games(LI, sp, N, cache)
for sp in ("bullet", "blitz", "rapid"):
    pools[("chesscom", sp)] = chesscom.fetch_games(CC, sp, N, cache)
for k, v in pools.items():
    print(k, len(v), 'games', v[-1]['createdAt'] if v else None, 'analysed' , sum('analysis' in g for g in v), flush=True)
sc = Maia3Scorer(threads=4)
for sp in ("blitz", "bullet", "rapid"):
    score_games(pools[("lichess", sp)], sc, cache, modes=("a", "b"), label=f"lichess {sp}: ")
for sp in ("blitz", "bullet", "rapid"):
    score_games(pools[("chesscom", sp)], sc, cache, modes=("b",), label=f"chess.com {sp} (blind): ")
print("USER SCORING DONE", flush=True)
