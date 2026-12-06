#!/usr/bin/env python3
"""Estimate your chess strength from the moves you played, using Maia-3.

    python estimate.py --lichess LICHESS_NAME --chesscom CHESSCOM_NAME --speed all --games 100
    python estimate.py USERNAME --speed blitz --games 100          # Lichess only (positional = Lichess)

Downloads (and caches) your rated standard games from Lichess and/or Chess.com,
scores every move with Maia-3 at ratings 600-2600, finds the rating that best
explains your moves for each platform x time control, applies the correction fitted
by validate.py (if present) and writes an interactive HTML report.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mstrength import chesscom, lichess  # noqa: E402
from mstrength.engine import evaluate_games  # noqa: E402
from mstrength.estimator import analyze, load_calibration  # noqa: E402

SPEEDS = ("bullet", "blitz", "rapid")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("usernames", nargs="*", help="Lichess username(s) (same as --lichess)")
    p.add_argument("--lichess", nargs="*", default=[], help="Lichess username(s); several accounts are pooled")
    p.add_argument("--chesscom", nargs="*", default=[], help="Chess.com username(s)")
    p.add_argument("--speed", default="all", help="bullet, blitz, rapid, a comma list, or all (default)")
    p.add_argument("--games", type=int, default=100, help="most recent N games per platform and speed (default 100)")
    p.add_argument("--model", default="maia3-5m", help="Maia-3 model alias (default maia3-5m)")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for the model and Stockfish")
    p.add_argument("--bf16", action="store_true", help="bfloat16 inference (~2x faster; see README)")
    p.add_argument("--no-stockfish", action="store_true", help="only use Lichess server evals for win-prob stats")
    p.add_argument("--sf-nodes", type=int, default=100_000, help="Stockfish nodes per position (default 100k)")
    p.add_argument("--no-refresh", action="store_true", help="use cached games only")
    p.add_argument("--cache", default=str(ROOT / "data" / "cache"))
    p.add_argument("--calibration", default=str(ROOT / "data" / "calibration.json"))
    p.add_argument("--validation", default=str(ROOT / "data" / "validation.json"))
    p.add_argument("--out", default=None, help="output HTML path (default reports/<names>.html)")
    p.add_argument("--update-url", default=None, help="link shown in the page for fetching new games (set by the GitHub workflow)")
    p.add_argument("--schedule", default=None, help="how often the page is rebuilt, shown next to that link, e.g. 'daily'")
    return p.parse_args(argv)


def correctness_checks(scorer, games, cache: Path) -> dict:
    """Probability / castling / promotion / colour checks, run once per model and cached."""
    p = cache / "checks" / f"{scorer.model_name}.json"
    if p.exists():
        return json.loads(p.read_text())
    print("  correctness checks (first run with this model)")
    sys.path.insert(0, str(ROOT / "tests"))
    import test_maia
    test_maia.use_scorer(scorer)
    res = test_maia.run_all(games=[g for g in games if g.get("platform", "lichess") == "lichess"][:8] or None)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    a = parse_args(argv)
    li_users = list(a.usernames) + list(a.lichess)
    cc_users = list(a.chesscom)
    if not li_users and not cc_users:
        raise SystemExit("give at least one Lichess or Chess.com username")
    speeds = list(SPEEDS) if a.speed == "all" else [s.strip() for s in a.speed.split(",")]
    cache = Path(a.cache)
    t0 = time.time()

    print("1/5 Accounts")
    me, names, current = set(), [], {}
    for u in li_users:
        info = lichess.user_info(u)
        me.add(("lichess", info["id"]))
        names.append(f"{info['username']} (Lichess)")
        for s in speeds:
            perf = info.get("perfs", {}).get(s) or {}
            if perf.get("games"):
                current[f"lichess_{s}"] = max(current.get(f"lichess_{s}", 0), perf["rating"])
    for u in cc_users:
        st = chesscom.player_stats(u)
        if st is None:
            raise SystemExit(f"Chess.com user '{u}' not found")
        me.add(("chesscom", u.lower()))
        names.append(f"{u} (Chess.com)")
        for s in speeds:
            last = (st.get(f"chess_{s}") or {}).get("last")
            if last:
                current[f"chesscom_{s}"] = max(current.get(f"chesscom_{s}", 0), last["rating"])

    print("2/5 Downloading games")
    pools: dict[str, list] = {}
    for platform, users in (("lichess", li_users), ("chesscom", cc_users)):
        for s in speeds:
            games = {}
            for u in users:
                fetch = lichess.fetch_games if platform == "lichess" else chesscom.fetch_games
                for g in fetch(u, s, a.games, cache, refresh=not a.no_refresh):
                    games[g["id"]] = g
            gl = sorted(games.values(), key=lambda g: g["createdAt"], reverse=True)[:a.games]
            if gl:
                pools[f"{platform}_{s}"] = gl
    if not pools:
        raise SystemExit("No games to analyse.")

    cal = load_calibration(Path(a.calibration))
    from mstrength.maia import Maia3Scorer
    from mstrength.score import load_scores, score_games
    scorer = Maia3Scorer(a.model, threads=a.threads, bf16=a.bf16)
    if cal and cal.get("_meta", {}).get("model") not in (None, scorer.model_name):
        print(f"  calibration was fitted for {cal['_meta']['model']}, not {scorer.model_name}: ignoring it")
        cal = {}
    conv = cal.get("conversion") or {}

    def rating_in_of(g):
        if g.get("platform") != "chesscom":
            return None
        c = conv.get(g["speed"])
        f = lambda r: int(round(min(3200, max(400, c["intercept"] + c["slope"] * r))))  # noqa: E731
        return {"w": f(g["players"]["white"]["rating"]), "b": f(g["players"]["black"]["rating"])}

    print(f"3/5 Scoring moves with Maia-3 ({scorer.model_name}, {'bf16' if a.bf16 else 'fp32'})")
    for k, gl in pools.items():
        modes = ("b",) if (k.startswith("chesscom") and k.split("_")[1] not in conv) else ("a", "b")
        if "a" not in modes:
            print(f"  {k}: no Chess.com->Lichess rating conversion yet (run validate.py); mode (a) skipped")
        score_games(gl, scorer, cache, modes=modes, rating_in_of=rating_in_of, label=f"{k}: ")
    scores = {}
    for k, gl in pools.items():
        modes = ("b",) if (k.startswith("chesscom") and k.split("_")[1] not in conv) else ("a", "b")
        scores.update(load_scores(gl, scorer, cache, modes=modes, rating_in_of=rating_in_of))

    print("4/5 Win probability (Lichess evals; Stockfish for the rest)")
    evals = {}
    for k, gl in pools.items():
        evals.update(evaluate_games(gl, cache, nodes=a.sf_nodes, use_stockfish=not a.no_stockfish, threads=a.threads))

    print("5/5 Estimating and writing the report")
    validation = json.loads(Path(a.validation).read_text()) if Path(a.validation).exists() else None
    if validation and validation.get("_meta", {}).get("model") not in (None, scorer.model_name):
        validation = None
    vt = (validation or {}).get("temporal") or {}
    results = {k: analyze(gl, scores, evals, me, k, cal, current_rating=current.get(k), tau=(vt.get(k) or {}).get("tau"))
               for k, gl in pools.items()}
    checks = correctness_checks(scorer, [g for gl in pools.values() for g in gl], cache)
    meta = {"usernames": names, "model": scorer.model_name, "precision": "bf16" if a.bf16 else "fp32",
            "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "games_requested": a.games,
            "calibrated": bool(cal), "training_window": "Jan 2023 – Jul 2025 (Lichess)", "conversion": conv,
            "update_url": a.update_url, "schedule": a.schedule}
    from mstrength.report import write_report
    slug = "_".join(n.split(" ")[0].lower() for n in names)
    out = Path(a.out) if a.out else ROOT / "reports" / f"{slug}.html"
    write_report(out, meta, results, validation, checks)
    out.with_suffix(".json").write_text(json.dumps({"meta": meta, "results": {
        k: {kk: vv for kk, vv in r.items() if kk != "details"} for k, r in results.items()}}, indent=1))

    print()
    for k, r in results.items():
        e = r["me"]["a_all"] if r["me"]["a_all"]["n_moves"] else r["me"]["b_all"]
        shown = e["calibrated"] if e.get("calibrated") is not None else e["estimate"]
        ci = e.get("calibrated_ci80") or e["ci80"]
        print(f"  {k:>16}: estimate {shown:.0f} (80% {ci[0]:.0f}–{ci[1]:.0f}), actual average {r['actual']['mean']:.0f}, "
              f"{e['n_games']} games / {e['n_moves']} moves{'' if e.get('calibrated') is not None else '  [uncalibrated]'}")
    print(f"\nReport: {out}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
