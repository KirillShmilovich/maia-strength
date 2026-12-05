"""Write data/user_ratings.json (your average rating per pool) from cached games, for validate.py fit."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mstrength import chesscom, lichess
from mstrength.estimator import my_color

li, cc, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100
cache = ROOT / "data" / "cache"
me = {("lichess", li.lower()), ("chesscom", cc.lower())}
out = {}
for platform, user, fetch in (("lichess", li, lichess.fetch_games), ("chesscom", cc, chesscom.fetch_games)):
    for s in ("bullet", "blitz", "rapid"):
        gs = fetch(user, s, n, cache, refresh=False, quiet=True)
        rs = [g["players"]["white" if my_color(g, me) == "w" else "black"]["rating"] for g in gs]
        if rs:
            out[f"{platform}_{s}"] = sum(rs) / len(rs)
(ROOT / "data" / "user_ratings.json").write_text(json.dumps(out))
print("user ratings:", {k: round(v) for k, v in out.items()})
