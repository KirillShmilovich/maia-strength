"""Pre-compute engine evaluations for the user's cached games (estimate.py would do this too)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mstrength import chesscom, lichess
from mstrength.engine import evaluate_games
li, cc, n, threads = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cache = ROOT / "data" / "cache"
for platform, user, fetch in (("lichess", li, lichess.fetch_games), ("chesscom", cc, chesscom.fetch_games)):
    for s in ("bullet", "blitz", "rapid"):
        gs = fetch(user, s, n, cache, refresh=False, quiet=True)
        print(platform, s, len(gs), "games", flush=True)
        evaluate_games(gs, cache, threads=threads)
print("USER EVALS DONE", flush=True)
