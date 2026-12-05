"""Build the single-file interactive HTML report."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import chess.svg
import numpy as np

TEMPLATE = Path(__file__).with_name("report_template.html")
POOL_NAMES = {"lichess": "Lichess", "chesscom": "Chess.com"}


def pool_label(pool: str) -> str:
    p, s = pool.split("_")
    return f"{POOL_NAMES[p]} {s}"


def headline_est(r: dict) -> dict:
    e = r["me"]["a_all"] if r["me"]["a_all"]["n_moves"] else r["me"]["b_all"]
    return e


def near_user(v: dict, rating: float, half: int = 300, n_boot: int = 4000) -> dict | None:
    """Held-out error for validation players within +-half of `rating`, against guessing the mean
    rating of fit-group players in the same band. Computed here, not stored, because it depends on
    your current rating."""
    pts, fit = v.get("test_points") or [], v.get("fit_actuals") or []
    if not pts or rating is None:
        return None
    act = np.array([p["actual"] for p in pts], float)
    est = np.array([p["cal"] for p in pts], float)
    near = np.abs(act - rating) <= half
    band_fit = [a for a in fit if abs(a - rating) <= half]
    if near.sum() < 5 or not band_fit:
        return None
    ae = np.abs(est[near] - act[near])
    be = np.abs(act[near] - np.mean(band_fit))
    idx = np.random.default_rng(1).integers(0, len(ae), size=(n_boot, len(ae)))
    d = ae[idx].mean(1) - be[idx].mean(1)
    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    return {"band": [round(rating - half), round(rating + half)], "n": int(near.sum()),
            "mae_cal": float(ae.mean()), "mae_baseline": float(be.mean()),
            "mae_diff_ci95": [lo, hi], "beats_baseline": hi < 0}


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
            nb = f"(off by {near['mae_cal']:.0f}, against {near['mae_baseline']:.0f} for guessing)"
            if near["beats_baseline"]:
                parts.append(f"Among the {near['n']} test players within 300 of your rating it was still clearly better "
                             f"than guessing {nb}.")
            elif near["mae_cal"] > near["mae_baseline"]:
                parts.append(f"Among the {near['n']} test players within 300 of your rating it did no better than guessing "
                             f"{nb}: it separates beginners from experts far better than it separates players a few "
                             f"hundred points apart.")
                level = "low" if level != "good" else "moderate"
            else:
                parts.append(f"Only {near['n']} test players are within 300 of your rating {nb}, too few to show that "
                             f"it beats guessing at your level.")
                level = "low" if level == "low" else "moderate"
    vo, oe = r.get("vs_opp"), headline_est({"me": r["opp"]})
    o_ci, o_act = oe.get("calibrated_ci80") or oe.get("ci80"), r.get("opp_actual_mean")
    if vo and calibrated and o_ci and o_act is not None and not (o_ci[0] <= o_act <= o_ci[1]):
        o_est = oe["calibrated"]
        parts.append(f"Maia also puts your opponents in these games {abs(o_est - o_act):.0f} points "
                     f"{'above' if o_est > o_act else 'below'} their real average ({o_est:.0f} vs {o_act:.0f}), so part of "
                     f"your gap is shared by players at your level in these games. Measured against your opponents "
                     f"instead, you play like about {vo['adjusted']:.0f} (80% range {vo['adjusted_ci80'][0]:.0f}–"
                     f"{vo['adjusted_ci80'][1]:.0f}), against your {vo['my_rating']:.0f}.")
        if level == "good":
            level = "moderate"
    if n < 30:
        level = "low"
    return {"level": level, "text": " ".join(parts), "expected_error": round(expected) if expected else None,
            "range_width": round(width)}


SPEEDS = ("bullet", "blitz", "rapid")
LEVEL = {"match": "match your rating", "above": "look stronger than your rating", "below": "look weaker than your rating"}


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _clear_trend(r: dict):
    """The straight-line trend when the drift model finds evidence of change and the trend's range is clear of 0."""
    tl = r.get("timeline")
    if tl and tl.get("trend") and tl["track"]["evidence"] != "none":
        t = tl["trend"]
        if t["p10"] > 0 or t["p90"] < 0:
            return t, tl["track"]["log10_bf"]
    return None, 0.0


def headline(results: dict, calibrated: bool) -> dict:
    """Title (the main finding) and a deck with one sentence per time control. Written by type of game,
    not by site: each site's pool is detail inside its time control. A pool matches your rating when
    the gap is within the error expected for it (the method's systematic error plus your sampling noise)."""
    if not results:
        return {"title": "Chess strength report", "deck": ""}
    newest = max(g["ts"] for r in results.values() for g in r["games"])
    by_speed: dict[str, list] = {}
    for k, r in results.items():
        e = headline_est(r)
        est = e["calibrated"] if e.get("calibrated") is not None else e["estimate"]
        act, exp = r["actual"]["mean"], (r.get("trust") or {}).get("expected_error")
        verdict = None if exp is None else "match" if abs(est - act) <= exp else "above" if est > act else "below"
        t, bf = _clear_trend(r)
        oe = headline_est({"me": r["opp"]})
        o_ci, o_act = oe.get("calibrated_ci80") or oe.get("ci80"), r.get("opp_actual_mean")
        opp_bias = 0 if not o_ci or o_act is None else 1 if o_ci[0] > o_act else -1 if o_ci[1] < o_act else 0
        recent = sum(g["ts"] > newest - 60 * 864e5 for g in r["games"])
        by_speed.setdefault(r["speed"], []).append(dict(
            k=k, site=POOL_NAMES[r["platform"]], est=est, act=act, v=verdict, t=t, bf=bf, opp_bias=opp_bias,
            moves=e["n_moves"], recent=recent))
    speeds = [sp for sp in SPEEDS if sp in by_speed]

    def trend_score(sp):
        ts = [x for x in by_speed[sp] if x["t"]]
        return (len(ts), sum(x["bf"] for x in ts))

    lead = max(speeds, key=trend_score)
    if trend_score(lead)[0] == 0:
        lead = max(speeds, key=lambda sp: sum(x["moves"] for x in by_speed[sp]))
    rows = by_speed[lead]
    pool = max(rows, key=lambda x: (x["recent"], x["moves"]))["k"]

    trending = [x for x in rows if x["t"]]
    signs = {x["t"]["change"] > 0 for x in trending}
    if not calibrated:
        title = f"First look: how your {lead} moves compare with Maia's raw scale"
    elif trending and len(signs) == 1:
        ch = sorted(round(abs(x["t"]["change"]), -1) for x in trending)
        amount = f"{ch[0]:.0f}" if ch[0] == ch[-1] else f"{ch[0]:.0f}–{ch[-1]:.0f}"
        games = {x["t"]["games"] for x in trending}
        span = f"your last {games.pop()} games" if len(games) == 1 else "your recent games"
        where = " on both sites" if len(trending) == len(rows) == 2 else ""
        title = f"Your {lead} play has {'climbed' if signs.pop() else 'slipped'} about {amount} rating points over {span}{where}"
    else:
        vs = {x["v"] for x in rows}
        title = (f"Your {lead} moves {LEVEL[vs.pop()]}{'s' if len(rows) > 1 else ''}" if len(vs) == 1 and None not in vs
                 else f"Your {lead} moves tell a mixed story across sites")

    def sentence(sp):
        xs = by_speed[sp]
        nums = ", ".join(f"{x['site']} {x['est']:.0f} vs your {x['act']:.0f}" for x in xs)
        vs = [x["v"] for x in xs]
        if not calibrated or None in vs:
            level = f"your moves fit {nums} (uncorrected)"
        elif len(set(vs)) == 1:
            level = f"your moves {LEVEL[vs[0]]}{'s on both sites' if len(xs) == 2 else ''} ({nums})"
        else:
            level = "your moves " + _join([f"{LEVEL[x['v']].replace('your rating', 'it') if n else LEVEL[x['v']]} on {x['site']} "
                                          f"({x['est']:.0f} vs {x['act']:.0f})" for n, x in enumerate(xs)])
        out = f"{sp.capitalize()}: {level}"
        shared = [x for x in xs if x["v"] in ("above", "below") and x["opp_bias"] == (1 if x["v"] == "above" else -1)]
        if calibrated and shared:
            out += (f", though Maia rates your opponents {'high' if shared[0]['v'] == 'above' else 'low'} "
                    f"{'there' if len(shared) == len(xs) else 'on ' + _join([x['site'] for x in shared])} too")
        ts = [x for x in xs if x["t"]]
        if ts:
            games = {x["t"]["games"] for x in ts}
            span = f"over your last {games.pop()} games" if len(games) == 1 else "over your recent games"
            moves = _join([f"{x['t']['change']:+.0f} on {x['site']}" for x in ts])
            out += f"; {span}: {moves}" if len(ts) > 1 else f"; {moves} {span}"
        return out + "."

    items = [sentence(sp) for sp in [lead] + [sp for sp in speeds if sp != lead]]
    return {"title": title, "deck": " ".join(items), "deck_items": items, "pool": pool}


def write_report(out: Path, meta: dict, results: dict, validation: dict | None, checks: dict | None):
    validation = copy.deepcopy(validation)
    for k, r in results.items():  # "players near your level", for your current average rating in this pool
        for v in ((validation or {}).get("by_pool") or {}).get(k, {}).values():
            if v.get("usable"):
                nu = near_user(v, r["actual"]["mean"])
                if nu:
                    v["near_user"] = nu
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
