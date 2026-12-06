"""Build the single-file interactive dashboard.

Everything shown is computed from the data when the page opens (estimates for any window of recent
games, their ranges, the expected error and the comparisons with validation players), so the page
carries no text tied to one point in time. Re-running estimate.py refreshes it."""
from __future__ import annotations

import json
from pathlib import Path

import chess.svg

TEMPLATE = Path(__file__).with_name("report_template.html")
POOL_NAMES = {"lichess": "Lichess", "chesscom": "Chess.com"}


def pool_label(pool: str) -> str:
    p, s = pool.split("_")
    return f"{POOL_NAMES[p]} {s}"


def default_pool(results: dict) -> str | None:
    """The pool you have played most in lately (games in the 60 days before your newest game), then the
    one with the most scored moves."""
    if not results:
        return None
    newest = max(g["ts"] for r in results.values() for g in r["games"])
    def key(k):
        r = results[k]
        e = r["me"]["a_all"] if r["me"]["a_all"]["n_moves"] else r["me"]["b_all"]
        return (sum(g["ts"] > newest - 60 * 864e5 for g in r["games"]), e["n_moves"])
    return max(results, key=key)


def write_report(out: Path, meta: dict, results: dict, validation: dict | None, checks: dict | None):
    for r in results.values():
        r["label"] = pool_label(r["pool"])
    meta = dict(meta, default_pool=default_pool(results))
    data = {"meta": meta, "results": results, "validation": validation, "checks": checks,
            "pieces": dict(chess.svg.PIECES)}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text()
    title = "Chess strength: " + ", ".join(n.split(" ")[0] for n in meta["usernames"])
    html = html.replace("__TITLE__", title).replace("/*__DATA__*/", blob)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out
