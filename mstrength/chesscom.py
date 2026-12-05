"""Download and cache Chess.com games, converted to the same format as Lichess games.

Chess.com's public API serves one JSON archive per month per player
(https://api.chess.com/pub/player/<user>/games/YYYY/MM), each game with a PGN that
carries [%clk] comments.  Finished months are cached forever; the current month is
re-fetched on refresh.

Converted game dict (same keys the rest of the pipeline uses for Lichess):
  id ("cc<number>"), platform="chesscom", speed, createdAt (ms, game start), rated,
  variant="standard", players{white,black: {user{name,id}, rating}}, winner,
  status, clock{initial,increment}, clocks[centiseconds after each ply],
  moves (SAN, space separated), opening{eco,name}, url
"""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import sys
import time
from pathlib import Path

import chess
import chess.pgn
import requests

from . import USER_AGENT

API = "https://api.chess.com/pub"
START_FEN = chess.STARTING_FEN
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT
CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")


def _get_json(url: str, tries: int = 6):
    for attempt in range(tries):
        try:
            r = SESSION.get(url, timeout=60)
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 429:
            time.sleep(20 * (attempt + 1))
            continue
        if r.status_code == 404 or r.status_code == 410:
            return None
        if r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"giving up on {url}")


def player_stats(username: str) -> dict | None:
    return _get_json(f"{API}/player/{username.lower()}/stats")


def player_profile(username: str) -> dict | None:
    return _get_json(f"{API}/player/{username.lower()}")


def archives(username: str) -> list[str]:
    d = _get_json(f"{API}/player/{username.lower()}/games/archives")
    return (d or {}).get("archives", [])


def _opening_from_url(url: str | None) -> str:
    if not url:
        return "?"
    slug = url.rstrip("/").split("/")[-1]
    return re.sub(r"\s+", " ", slug.replace("-", " ")).strip()


def convert(cg: dict) -> dict | None:
    """Chess.com API game -> internal format, or None if unusable."""
    if cg.get("rules") != "chess" or cg.get("initial_setup", START_FEN) != START_FEN:
        return None
    if cg.get("time_class") not in ("bullet", "blitz", "rapid"):
        return None
    tc = cg.get("time_control", "")
    if "/" in tc or not tc:
        return None
    base, _, inc = tc.partition("+")
    game = chess.pgn.read_game(io.StringIO(cg.get("pgn", "")))
    if game is None:
        return None
    sans, clocks = [], []
    board = game.board()
    for node in game.mainline():
        sans.append(board.san(node.move))
        board.push(node.move)
        m = CLK.search(node.comment or "")
        clocks.append(round((int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) * 100) if m else None)
    if len(sans) < 12 or any(c is None for c in clocks):
        return None
    h = game.headers
    try:
        start = dt.datetime.strptime(f"{h.get('UTCDate')} {h.get('UTCTime')}", "%Y.%m.%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
        created = int(start.timestamp() * 1000)
    except ValueError:
        created = int(cg.get("end_time", 0)) * 1000
    w, b = cg["white"], cg["black"]
    winner = "white" if w.get("result") == "win" else "black" if b.get("result") == "win" else None
    gid = cg["url"].rstrip("/").split("/")[-1]
    return {
        "id": f"cc{gid}", "platform": "chesscom", "speed": cg["time_class"], "perf": cg["time_class"],
        "createdAt": created, "rated": bool(cg.get("rated")), "variant": "standard",
        "players": {
            "white": {"user": {"name": w["username"], "id": w["username"].lower()}, "rating": w["rating"]},
            "black": {"user": {"name": b["username"], "id": b["username"].lower()}, "rating": b["rating"]},
        },
        "winner": winner, "status": h.get("Termination", ""),
        "clock": {"initial": int(base), "increment": int(inc or 0)},
        "clocks": clocks, "moves": " ".join(sans),
        "opening": {"eco": h.get("ECO", ""), "name": _opening_from_url(h.get("ECOUrl") or cg.get("eco"))},
        "url": cg["url"],
    }


def usable(g: dict) -> bool:
    return bool(g and g.get("rated") and g.get("clocks") and len(g["moves"].split()) >= 12)


def _month_path(cache_dir: Path, username: str, url: str) -> Path:
    y, m = url.rstrip("/").split("/")[-2:]
    return cache_dir / "chesscom" / username.lower() / f"{y}-{m}.json"


def fetch_month(username: str, url: str, cache_dir: Path, refresh_current: bool = True) -> list[dict]:
    """Games of one monthly archive. A month fetched after it ended (+1 day) is final."""
    p = _month_path(cache_dir, username, url)
    y, m = (int(x) for x in url.rstrip("/").split("/")[-2:])
    month_end = dt.datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
    if p.exists():
        cached = json.loads(p.read_text())
        if cached.get("fetched", 0) >= month_end.timestamp() or not refresh_current:
            return cached["games"]
    d = _get_json(url) or {"games": []}
    games = [g for g in (convert(x) for x in d.get("games", [])) if g]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"fetched": time.time(), "games": games}, separators=(",", ":")))
    return games


def fetch_games(username: str, speed: str, n_games: int, cache_dir: Path, refresh: bool = True,
                since: int | None = None, quiet: bool = False, max_months: int = 60) -> list[dict]:
    """Up to n_games most recent usable rated games of `speed` (newest first)."""
    urls = archives(username) if refresh or not (cache_dir / "chesscom" / username.lower()).exists() else \
        [f"{API}/player/{username.lower()}/games/{p.stem.replace('-', '/')}"
         for p in sorted((cache_dir / "chesscom" / username.lower()).glob("*.json"))]
    out: list[dict] = []
    for url in reversed(urls[-max_months:]):
        y, m = (int(x) for x in url.rstrip("/").split("/")[-2:])
        if since is not None:
            month_end = dt.datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000
            if month_end < since:
                break
        for g in fetch_month(username, url, cache_dir, refresh_current=refresh):
            if g["speed"] == speed and usable(g) and (since is None or g["createdAt"] >= since):
                out.append(g)
        if len(out) >= n_games:
            break
    out.sort(key=lambda g: g["createdAt"], reverse=True)
    out = out[:n_games]
    if not quiet:
        print(f"  chess.com {username} {speed}: {len(out)} games")
    return out
