"""Download and cache rated standard Lichess games (with clocks and evals).

Games are cached per user and speed as NDJSON in <cache>/games/<user>/<speed>.ndjson.
A later run only asks Lichess for games newer than the newest cached one, and
for older ones if more games are wanted than the cache holds.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import requests

from . import USER_AGENT

API = "https://lichess.org"
SPEEDS = ("bullet", "blitz", "rapid", "classical")


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    tok = os.environ.get("LICHESS_TOKEN")
    if tok:
        s.headers["Authorization"] = f"Bearer {tok}"
    return s


SESSION = _session()


def _get(url: str, params=None, accept="application/json", stream=False, tries=6):
    for attempt in range(tries):
        try:
            r = SESSION.get(url, params=params, headers={"Accept": accept}, stream=stream, timeout=60)
        except requests.RequestException as exc:  # network hiccup
            wait = 5 * (attempt + 1)
            print(f"  network error ({exc.__class__.__name__}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code == 429:
            print("  Lichess rate limit hit; waiting 65 s", file=sys.stderr)
            time.sleep(65)
            continue
        if r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        return r
    raise RuntimeError(f"giving up on {url}")


def user_info(username: str) -> dict:
    r = _get(f"{API}/api/user/{username}")
    if r.status_code == 404:
        raise SystemExit(f"Lichess user '{username}' not found")
    r.raise_for_status()
    return r.json()


def _stream_games(username: str, speed: str, max_games: int, since: int | None = None,
                  until: int | None = None):
    params = {
        "rated": "true", "perfType": speed, "max": max_games, "clocks": "true",
        "evals": "true", "opening": "true", "division": "true", "finished": "true",
        "sort": "dateDesc",
    }
    if since is not None:
        params["since"] = since
    if until is not None:
        params["until"] = until
    r = _get(f"{API}/api/games/user/{username}", params=params,
             accept="application/x-ndjson", stream=True)
    if r.status_code == 404:
        raise SystemExit(f"Lichess user '{username}' not found (or games not exportable)")
    r.raise_for_status()
    for line in r.iter_lines():
        if line:
            yield json.loads(line)


def usable(g: dict) -> bool:
    """Rated, standard chess from the normal start, with clocks and both ratings, between humans.

    Lichess BOT accounts may play rated games; those are dropped too.
    """
    return (
        g.get("rated") and g.get("variant") == "standard" and "initialFen" not in g
        and g.get("clocks") and g.get("moves")
        and all("rating" in g["players"][c] and "user" in g["players"][c] for c in ("white", "black"))
        and not any(g["players"][c]["user"].get("title") == "BOT" for c in ("white", "black"))
        and g.get("status") not in ("aborted", "noStart", "unknownFinish", "cheat")
        and len(g["moves"].split()) >= 12
    )


def fetch_games(username: str, speed: str, n_games: int, cache_dir: Path, refresh: bool = True,
                since: int | None = None, until: int | None = None, quiet: bool = False) -> list[dict]:
    """Return up to n_games most recent usable games (newest first), using the cache.

    `since`/`until` (ms timestamps) restrict the window; used by validation to
    stay after Maia-3's training data.
    """
    path = cache_dir / "games" / username.lower() / f"{speed}.ndjson"
    path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict] = {}
    if path.exists():
        for line in path.open():
            g = json.loads(line)
            cached[g["id"]] = g

    def in_window(g):
        return (since is None or g["createdAt"] >= since) and (until is None or g["createdAt"] <= until)

    def have():
        return sorted((g for g in cached.values() if usable(g) and in_window(g)),
                      key=lambda g: g["createdAt"], reverse=True)

    new = 0
    if refresh and cached and until is None:
        newest = max(g["createdAt"] for g in cached.values())
        for g in _stream_games(username, speed, 300, since=max(newest + 1, since or 0)):
            if g["id"] not in cached:
                cached[g["id"]] = g
                new += 1
    if len(have()) < n_games:
        # fetch older games than what we already have (or the whole window)
        oldest = min((g["createdAt"] for g in cached.values() if in_window(g)), default=None)
        upper = until if oldest is None else (oldest - 1)
        want = int((n_games - len(have())) * 1.3) + 10  # some games are unusable
        for g in _stream_games(username, speed, want, since=since, until=upper):
            if g["id"] not in cached:
                cached[g["id"]] = g
                new += 1
    if new:
        with path.open("w") as f:
            for g in sorted(cached.values(), key=lambda g: g["createdAt"], reverse=True):
                f.write(json.dumps(g, separators=(",", ":")) + "\n")
    games = have()[:n_games]
    for g in games:
        g.setdefault("platform", "lichess")
        g.setdefault("url", f"https://lichess.org/{g['id']}")
    if not quiet:
        print(f"  {username} {speed}: {len(games)} games ({new} newly downloaded, cache {path})")
    return games
