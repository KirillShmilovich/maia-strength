"""Build the single-file interactive HTML report."""
from __future__ import annotations

import json
import math
from pathlib import Path

import chess.svg

TEMPLATE = Path(__file__).with_name("report_template.html")
POOL_NAMES = {"lichess": "Lichess", "chesscom": "Chess.com"}


def pool_label(pool: str) -> str:
    p, s = pool.split("_")
    return f"{POOL_NAMES[p]} {s}"


def headline_est(r: dict) -> dict:
    e = r["me"]["a_all"] if r["me"]["a_all"]["n_moves"] else r["me"]["b_all"]
    return e


def trust_note(r: dict, validation: dict | None) -> dict:
    """Plain-language statement of how far to trust the headline number."""
    e = headline_est(r)
    ci = e.get("calibrated_ci80") or e["ci80"] or [0, 0]
    width = ci[1] - ci[0]
    n = e["n_games"]
    calibrated = e.get("calibrated") is not None
    v = (((validation or {}).get("by_pool") or {}).get(r["pool"]) or {}).get("a_all") or {}
    parts, expected = [], None
    if e["at_edge"]:
        parts.append("The best fit sits at the edge of the 600–2600 range Maia was asked about, so the true "
                     "value may lie beyond it.")
    if not calibrated or not v.get("usable"):
        level = "low"
        parts.append(f"Raw Maia-3 number from {n} games, not corrected against players with known ratings, so it "
                     "could be off by a few hundred points.")
    else:
        beta = v["cal"]["beta"]
        user_noise = (e.get("boot_sd") or 0) / beta
        expected = math.sqrt(v["systematic_sd"] ** 2 + user_noise ** 2)
        near = v.get("near_user")
        if not v["beats_baseline"]:
            level = "low"
            parts.append(f"In validation this was NOT clearly better than guessing the average rating "
                         f"(typical error {v['mae_cal']:.0f} vs {v['mae_baseline']:.0f}), so read little into it.")
        else:
            level = "good" if expected < 150 else "moderate" if expected < 250 else "low"
            parts.append(f"On {v['n_test']} held-out players it was off by {v['mae_cal']:.0f} points on average "
                         f"(guessing the average rating: {v['mae_baseline']:.0f}).")
            parts.append(f"With your {n} games, expect it to be within about ±{expected:.0f} of your true playing "
                         f"strength two times out of three.")
        if near:
            if near["beats_baseline"]:
                parts.append(f"Among the {near['n']} test players within 300 of your rating it was still clearly better "
                             f"than guessing (off by {near['mae_cal']:.0f} vs {near['mae_baseline']:.0f}).")
            else:
                parts.append(f"Among the {near['n']} test players within 300 of your rating it was not clearly better "
                             f"than guessing (off by {near['mae_cal']:.0f} vs {near['mae_baseline']:.0f}): it separates "
                             f"beginners from experts far better than it separates players a few hundred points apart.")
                level = "low" if level != "good" else "moderate"
    if n < 30:
        level = "low"
    return {"level": level, "text": " ".join(parts), "expected_error": round(expected) if expected else None,
            "range_width": round(width)}


def headline(results: dict, calibrated: bool) -> dict:
    """Title sentence (the finding) and a one-line deck."""
    rows = []
    for k, r in results.items():
        e = headline_est(r)
        est = e["calibrated"] if e.get("calibrated") is not None else e["estimate"]
        ci = e.get("calibrated_ci80") or e["ci80"]
        rows.append((k, est, r["actual"]["mean"], ci, e["n_moves"]))
    if not rows:
        return {"title": "Chess strength report", "deck": ""}
    main = max(rows, key=lambda x: x[4])
    k, est, act, ci, _ = main
    if not calibrated:
        title = f"First look: your {pool_label(k)} moves fit a ~{est:.0f} player on Maia's raw scale"
    elif ci[0] <= act <= ci[1]:
        title = f"Your {pool_label(k)} moves fit a {est:.0f} player — right in line with your {act:.0f} rating"
    else:
        word = "above" if est > act else "below"
        title = f"Your {pool_label(k)} moves fit a {est:.0f} player — {abs(est - act):.0f} {word} your {act:.0f} rating"
    above = [x for x in rows if x[3][0] > x[2]]
    below = [x for x in rows if x[3][1] < x[2]]
    inline = len(rows) - len(above) - len(below)
    bits = [f"Across {len(rows)} platform/time-control pools, {inline} match your rating within the 80% range"]
    if above:
        bits.append("you play above your rating in " + ", ".join(pool_label(x[0]) for x in above))
    if below:
        bits.append("below it in " + ", ".join(pool_label(x[0]) for x in below))
    return {"title": title, "deck": "; ".join(bits) + "."}


def write_report(out: Path, meta: dict, results: dict, validation: dict | None, checks: dict | None):
    for r in results.values():
        r["trust"] = trust_note(r, validation)
        r["label"] = pool_label(r["pool"])
    meta = dict(meta)
    meta["headline"] = headline(results, meta.get("calibrated", False))
    data = {"meta": meta, "results": results, "validation": validation, "checks": checks,
            "pieces": dict(chess.svg.PIECES)}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text()
    title = "Chess strength: " + ", ".join(n.split(" ")[0] for n in meta["usernames"])
    html = html.replace("__TITLE__", title).replace("/*__DATA__*/", blob)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out
