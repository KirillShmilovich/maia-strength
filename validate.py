#!/usr/bin/env python3
"""Validate the Maia-3 rating estimate on other players with known ratings.

    python validate.py sample   # find ~200 players across the rating range, download their games
    python validate.py score    # Maia-3 scores (blind first, then mode a with the fitted conversion)
    python validate.py fit      # corrections + held-out errors -> data/calibration.json, data/validation.json
    python validate.py all      # the three steps in order

Design
- Pools: platform x speed (Lichess / Chess.com x bullet / blitz / rapid), each its own rating scale.
- Players are found by snowball sampling from the user's opponents (plus each site's leaderboard
  for the top end), filling rating bins so the sample spans the range.
- Only games played after 2025-08-01 are used: Maia-3 was trained on Lichess games up to July 2025.
- Each player is put in group A (fit) or B (test), alternating by rating within each pool.
  Everything fitted - the Chess.com->Lichess rating conversion and the corrections - uses group A
  only; every reported error is measured on group B only.
- Correction ("classical calibration"): raw = alpha + beta * actual, fitted on A and inverted to
  estimate = (raw - alpha) / beta.  This mapping does not depend on how many games a player has,
  unlike regressing actual on raw.  Four forms are tried per pool: none (Maia's own scale),
  offset only, a slope for the pool, and one slope shared by the site's three pools.  The form
  with the lowest leave-one-out error on group A is used; group B plays no part in the choice.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mstrength import RATINGS, chesscom, lichess  # noqa: E402
from mstrength.estimator import bootstrap, game_curve, peak  # noqa: E402

CACHE = ROOT / "data" / "cache"
VDIR = ROOT / "data" / "validation"
SINCE = int(dt.datetime(2025, 8, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
WINDOW = "2025-08-01 onwards"
GAMES_PER_PLAYER = 20
TARGETS = {("lichess", "blitz"): 45, ("chesscom", "blitz"): 45,
           ("lichess", "bullet"): 28, ("lichess", "rapid"): 28,
           ("chesscom", "bullet"): 28, ("chesscom", "rapid"): 28}
BINS = {"lichess": list(range(600, 2601, 200)), "chesscom": list(range(400, 2401, 200))}
VARIANTS = ["a_all", "b_all", "a_no_tt", "b_no_tt"]


def pool_key(platform, speed):
    return f"{platform}_{speed}"


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def _fetch(platform, user, speed):
    try:
        if platform == "lichess":
            return lichess.fetch_games(user, speed, GAMES_PER_PLAYER, CACHE, refresh=False, since=SINCE, quiet=True)
        return chesscom.fetch_games(user, speed, GAMES_PER_PLAYER, CACHE, refresh=False, since=SINCE, quiet=True,
                                    max_months=18)
    except (SystemExit, Exception) as exc:  # closed account, 404, ...
        print(f"    skip {platform}:{user} ({exc.__class__.__name__})", flush=True)
        return []


def _player_rating(games, uid):
    rs = [g["players"]["white" if g["players"]["white"]["user"]["id"] == uid else "black"]["rating"] for g in games]
    return float(np.mean(rs)) if rs else None


def sample_pool(platform, speed, seeds, exclude, target, budget=400, log=print):
    edges = BINS[platform]
    nb = len(edges) - 1
    per_bin = [target // nb + (1 if i < target % nb else 0) for i in range(nb)]
    chosen: dict[str, dict] = {}
    known: dict[str, float] = dict(seeds)      # user id -> latest seen rating
    tried: set[str] = set(exclude)
    rng = random.Random(hash((platform, speed)) & 0xffff)

    def bin_of(r):
        for i in range(nb):
            if edges[i] <= r < edges[i + 1]:
                return i
        return None

    def counts():
        c = [0] * nb
        for p in chosen.values():
            c[p["bin"]] += 1
        return c

    calls = 0
    while calls < budget:
        c = counts()
        need = [i for i in range(nb) if c[i] < per_bin[i]]
        if not need:
            break
        # pick the candidate closest to the centre of an under-filled bin (lowest fill ratio first)
        need.sort(key=lambda i: c[i] / max(per_bin[i], 1))
        cand = None
        for i in need:
            centre = (edges[i] + edges[i + 1]) / 2
            pool = [(abs(r - centre), u) for u, r in known.items() if u not in tried]
            if pool:
                pool.sort()
                top = pool[:5]
                cand = rng.choice(top)[1]
                break
        if cand is None:
            break
        tried.add(cand)
        games = _fetch(platform, cand, speed)
        calls += 1
        for g in games:
            for col in ("white", "black"):
                u = g["players"][col]["user"]["id"]
                known.setdefault(u, g["players"][col]["rating"])
        if len(games) >= GAMES_PER_PLAYER:
            r = _player_rating(games, cand)
            b = bin_of(r)
            if b is not None and c[b] < per_bin[b]:
                chosen[cand] = {"user": cand, "rating": r, "bin": b, "n_games": len(games),
                                "game_ids": [g["id"] for g in games]}
                log(f"  {platform} {speed}: +{cand} ({r:.0f})  {sum(counts())}/{target}  [{calls} calls]")
    c = counts()
    log(f"  {platform} {speed}: {len(chosen)} players, bins {c} (wanted {per_bin}), {calls} calls")
    return list(chosen.values())


def leaderboard_seeds(platform, speed):
    try:
        if platform == "lichess":
            r = lichess._get(f"{lichess.API}/api/player/top/50/{speed}")
            return {u["id"]: u["perfs"][speed]["rating"] for u in r.json().get("users", [])}
        d = chesscom._get_json(f"{chesscom.API}/leaderboards") or {}
        return {u["username"].lower(): u["score"] for u in d.get(f"live_{speed}", [])}
    except Exception as exc:
        print("  leaderboard failed:", exc)
        return {}


def user_opponents(platform, user, speed):
    gs = (lichess.fetch_games(user, speed, 100, CACHE, refresh=False, quiet=True) if platform == "lichess"
          else chesscom.fetch_games(user, speed, 100, CACHE, refresh=False, quiet=True))
    out = {}
    for g in gs:
        for col in ("white", "black"):
            u = g["players"][col]["user"]["id"]
            if u != user.lower():
                out[u] = g["players"][col]["rating"]
    return out


def cmd_sample(a):
    VDIR.mkdir(parents=True, exist_ok=True)
    manifest_p = VDIR / "players.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
    users = {"lichess": a.lichess, "chesscom": a.chesscom}
    exclude = {p: {u.lower()} if u else set() for p, u in users.items()}

    def run(platform):
        for speed in ("blitz", "bullet", "rapid"):
            k = pool_key(platform, speed)
            if k in manifest and len(manifest[k]) >= TARGETS[(platform, speed)]:
                continue
            seeds = user_opponents(platform, users[platform], speed) if users[platform] else {}
            seeds.update(leaderboard_seeds(platform, speed))
            manifest[k] = sample_pool(platform, speed, seeds, exclude[platform], TARGETS[(platform, speed)])
            manifest_p.write_text(json.dumps(manifest, indent=1))

    threads = [threading.Thread(target=run, args=(p,)) for p in ("lichess", "chesscom")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # drop Lichess accounts closed for terms-of-service violations
    ids = [p["user"] for p in manifest.get("lichess_blitz", []) + manifest.get("lichess_bullet", []) +
           manifest.get("lichess_rapid", [])]
    flagged = set()
    for i in range(0, len(ids), 300):
        r = lichess.SESSION.post(f"{lichess.API}/api/users", data=",".join(ids[i:i + 300]), timeout=60)
        if r.ok:
            flagged |= {u["id"] for u in r.json() if u.get("tosViolation") or u.get("disabled")}
    for k in list(manifest):
        if k.startswith("lichess"):
            manifest[k] = [p for p in manifest[k] if p["user"] not in flagged]
    assign_groups(manifest)
    manifest_p.write_text(json.dumps(manifest, indent=1))
    print("players per pool:", {k: len(v) for k, v in manifest.items()}, "| ToS-flagged removed:", len(flagged))


def assign_groups(manifest):
    for k, players in manifest.items():
        players.sort(key=lambda p: p["rating"])
        for i, p in enumerate(players):
            p["group"] = "A" if i % 2 == 0 else "B"


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def load_pool_games(k, players):
    platform, speed = k.split("_")
    out = []
    for p in players:
        gs = _fetch(platform, p["user"], speed)
        ids = set(p["game_ids"])
        out.append((p, [g for g in gs if g["id"] in ids]))
    return out


def color_of(g, uid):
    return "w" if g["players"]["white"]["user"]["id"] == uid else "b"


def conversion_fn(conv, speed):
    c = (conv or {}).get(speed)
    if not c:
        return None
    return lambda r: int(round(min(3200, max(400, c["intercept"] + c["slope"] * r))))


def rating_in_of_factory(conv):
    """Opponent-rating input for mode a: Lichess as is, Chess.com converted to the Lichess scale."""
    def f(g):
        if g.get("platform") != "chesscom":
            return None
        fn = conversion_fn(conv, g["speed"])
        if fn is None:
            raise RuntimeError("no Chess.com conversion fitted yet")
        return {"w": fn(g["players"]["white"]["rating"]), "b": fn(g["players"]["black"]["rating"])}
    return f


def cmd_score(a):
    from mstrength.maia import Maia3Scorer
    from mstrength.score import score_games
    manifest = json.loads((VDIR / "players.json").read_text())
    sc = Maia3Scorer(threads=a.threads, bf16=a.bf16)
    pools = {k: load_pool_games(k, v) for k, v in manifest.items()}
    # 1) everything that needs no conversion: blind mode everywhere, mode a on Lichess
    for k, pg in sorted(pools.items(), key=lambda kv: (kv[0].startswith("chesscom"), kv[0])):
        games = [g for _, gs in pg for g in gs]
        owner = {g["id"]: p["user"] for p, gs in pg for g in gs}
        modes = ("a", "b") if k.startswith("lichess") else ("b",)
        score_games(games, sc, CACHE, modes=modes, colors_of=lambda g: color_of(g, owner[g["id"]]), label=f"{k}: ")
    # 2) conversion from group A's blind estimates, then mode a on Chess.com
    conv = fit_conversion(manifest, pools, sc)
    (VDIR / "conversion.json").write_text(json.dumps(conv, indent=1))
    print("Chess.com -> Lichess conversion:", conv)
    for k, pg in pools.items():
        if not k.startswith("chesscom"):
            continue
        games = [g for _, gs in pg for g in gs]
        owner = {g["id"]: p["user"] for p, gs in pg for g in gs}
        score_games(games, sc, CACHE, modes=("a",), colors_of=lambda g: color_of(g, owner[g["id"]]),
                    rating_in_of=rating_in_of_factory(conv), label=f"{k} (mode a): ")


# ---------------------------------------------------------------------------
# per-player raw estimates
# ---------------------------------------------------------------------------
def player_estimates(pg, sc, conv, variants=VARIANTS):
    from mstrength.score import load_scores
    rows = []
    for p, gs in pg:
        uid = p["user"]
        rin = rating_in_of_factory(conv) if gs and gs[0].get("platform") == "chesscom" and conv else (lambda g: None)
        try:
            scores = load_scores(gs, sc, CACHE, colors_of=lambda g: color_of(g, uid), rating_in_of=rin)
        except RuntimeError:
            scores = load_scores(gs, sc, CACHE, modes=("b",), colors_of=lambda g: color_of(g, uid))
        row = {"user": uid, "actual": p["rating"], "group": p["group"], "n_games": len(gs), "_series": {}}
        for v in variants:
            mode, subset = v.split("_", 1)
            curves, ratings = [], []
            n = 0
            for g in sorted(gs, key=lambda g: g["createdAt"]):     # chronological, for the time checks
                c = color_of(g, uid)
                cv, k = game_curve(scores[g["id"]], c, mode, subset == "no_tt")
                if k:
                    curves.append(cv)
                    ratings.append(g["players"]["white" if c == "w" else "black"]["rating"])
                    n += k
            if not curves:
                continue
            curves = np.array(curves)
            est, edge = peak(curves.sum(0))
            boot = bootstrap(curves, 400)
            row[v] = {"raw": est, "edge": edge, "boot_sd": float(np.std(boot)), "n_moves": n}
            if subset == "all":
                row["_series"][v] = {"curves": curves, "ratings": ratings}
        rows.append(row)
    return rows


CORRECTIONS = ("none", "offset", "slope", "site slope")   # simplest first; ties go to the simpler form


def _usable(r, key):
    return r["group"] == "A" and key in r and not r[key]["edge"]  # grid-edge estimates are clipped: not fitted


def _fit_lines(groups: dict, key="b_all", platform_slope=True):
    """Fit raw = alpha_pool + beta_platform * actual on group-A rows. groups: {pool: rows}."""
    out = {}
    for platform in ("lichess", "chesscom"):
        pools = [k for k in groups if k.startswith(platform)]
        X, y = [], []
        for j, k in enumerate(pools):
            for r in groups[k]:
                if not _usable(r, key):
                    continue
                onehot = [0] * len(pools)
                onehot[j] = 1
                X.append(onehot + [r["actual"]])
                y.append(r[key]["raw"])
        if len(X) < len(pools) + 2:
            continue
        coef, *_ = np.linalg.lstsq(np.array(X, float), np.array(y, float), rcond=None)
        for j, k in enumerate(pools):
            out[k] = {"alpha": float(coef[j]), "beta": float(coef[-1])}
    return out


def _fit_form(form, groups, k, key):
    """One correction form for pool k, fitted on the group-A rows in `groups`."""
    if form == "site slope":
        return _fit_lines(groups, key).get(k)
    A = [r for r in groups[k] if _usable(r, key)]
    if len(A) < 3:
        return None
    act = np.array([r["actual"] for r in A], float)
    raw = np.array([r[key]["raw"] for r in A], float)
    if form == "none":
        return {"alpha": 0.0, "beta": 1.0}
    if form == "offset":
        return {"alpha": float(np.mean(raw - act)), "beta": 1.0}
    beta, alpha = np.polyfit(act, raw, 1)
    return {"alpha": float(alpha), "beta": float(beta)}


def choose_corrections(groups: dict, key: str) -> dict:
    """Per pool, the correction form with the lowest leave-one-out error on group A."""
    out = {}
    for k, rows in groups.items():
        A = [i for i, r in enumerate(rows) if _usable(r, key)]
        if len(A) < 5:
            continue
        loo = {}
        for form in CORRECTIONS:
            errs = []
            for i in A:
                g = dict(groups)
                g[k] = rows[:i] + rows[i + 1:]
                line = _fit_form(form, g, k, key)
                if not line or line["beta"] <= 0.05:
                    errs = None
                    break
                errs.append(abs((rows[i][key]["raw"] - line["alpha"]) / line["beta"] - rows[i]["actual"]))
            if errs:
                loo[form] = float(np.mean(errs))
        if not loo:
            continue
        best = min(loo, key=lambda f: (round(loo[f], 6), CORRECTIONS.index(f)))
        line = _fit_form(best, groups, k, key)
        if line:
            out[k] = {**line, "form": best, "loo_mae": {f: round(v, 1) for f, v in loo.items()}}
    return out


def fit_conversion(manifest, pools, sc):
    groups = {k: player_estimates(pg, sc, None, variants=["b_all"]) for k, pg in pools.items()}
    lines = _fit_lines(groups, "b_all")
    conv = {}
    for speed in ("bullet", "blitz", "rapid"):
        L, C = lines.get(f"lichess_{speed}"), lines.get(f"chesscom_{speed}")
        if L and C and L["beta"] > 0.05:
            # same raw blind estimate  =>  alphaC + betaC*C = alphaL + betaL*L
            conv[speed] = {"intercept": (C["alpha"] - L["alpha"]) / L["beta"], "slope": C["beta"] / L["beta"],
                           "fitted_on": "group A, blind mode"}
    return conv


# ---------------------------------------------------------------------------
# fit corrections and measure held-out error
# ---------------------------------------------------------------------------
def _paired_ci(a, b, n=4000, seed=1):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def temporal_validation(groups, cal, by_pool, inject=200.0):
    """Check the time model on held-out players (group B), with the tempering factor tau taken
    from group A. Per pool:
      - split-half coverage: is the real rating change between a player's first and second half
        of games inside the 80% range for (second-half estimate - first-half estimate)?
      - false alarms: how often the drift model claims strong / any evidence of change;
      - trend coverage: is the player's real rating trend inside the trend fit's 80% range,
        and still after a known change of `inject` points is added to their games?"""
    from mstrength import temporal
    from mstrength.estimator import R
    out = {}
    for k, rows in groups.items():
        pv = by_pool.get(k, {})
        v = "a_all" if pv.get("a_all", {}).get("usable") else "b_all"
        line = cal.get(k, {}).get(v)
        if not line or line["beta"] <= 0.05:
            continue
        ser = lambda r: (r.get("_series") or {}).get(v)  # noqa: E731
        taus = [temporal.temper_factor(np.array(s["curves"])) for r in rows
                if r["group"] == "A" and (s := ser(r)) and len(s["curves"]) >= 12]
        taus = [t for t in taus if t]
        if len(taus) < 5:
            continue
        tau = float(np.median(taus))
        m = {"cov": [], "err": [], "dact": [], "strong": [], "any": [], "tcov": [], "icov": [], "idet": [], "ierr": []}
        for r in rows:
            s = ser(r)
            if r["group"] != "B" or not s or len(s["curves"]) < 12:
                continue
            C, rat = np.array(s["curves"]), np.array(s["ratings"], float)
            T, h = len(C), len(C) // 2
            sh = temporal.split_half(C, line)
            if sh:
                d = rat[h:].mean() - rat[:h].mean()
                m["cov"].append(sh["p10"] <= d <= sh["p90"]); m["err"].append(abs(sh["est"] - d)); m["dact"].append(d)
            tr = temporal.track(C, tau, line, n_paths=200)
            m["strong"].append(tr["evidence"] == "strong"); m["any"].append(tr["evidence"] != "none")
            x = (np.arange(T) - (T - 1) / 2) / (T - 1)
            b_act = float(np.polyfit(x, rat, 1)[0])
            lt = temporal.linear_trend(C, tau, line)
            m["tcov"].append(lt["p10"] <= b_act <= lt["p90"])
            shift = x * inject * line["beta"]                       # +inject rating points from first to last game
            raw_lo = line["alpha"] + line["beta"] * min(lt["line"])
            raw_hi = line["alpha"] + line["beta"] * max(lt["line"])
            if raw_lo + shift[0] > R[0] + 100 and raw_hi + shift[-1] < R[-1] - 100:   # keep the shifted curve on the grid
                Cj = np.array([np.interp(R - sft, R, c) for c, sft in zip(C, shift)])
                li = temporal.linear_trend(Cj, tau, line)
                m["icov"].append(li["p10"] <= b_act + inject <= li["p90"]); m["idet"].append(li["p10"] > 0)
                m["ierr"].append(li["change"] - (b_act + inject))
        if not m["any"]:
            continue
        f = lambda key: round(float(np.mean(m[key])), 3) if m[key] else None  # noqa: E731
        out[k] = {"variant": v, "tau": round(tau, 4), "tau_n": len(taus), "n_test": len(m["any"]),
                  "split_half_coverage80": f("cov"), "split_half_mae": f("err"),
                  "actual_half_change_sd": round(float(np.std(m["dact"])), 1) if m["dact"] else None,
                  "strong_evidence_rate": f("strong"), "any_evidence_rate": f("any"),
                  "trend_coverage80": f("tcov"), "inject": inject, "inject_coverage80": f("icov"),
                  "inject_n": len(m["icov"]), "inject_detect_rate": f("idet"), "inject_bias": f("ierr")}
    return out


def cmd_fit(a):
    from mstrength.maia import Maia3Scorer
    manifest = json.loads((VDIR / "players.json").read_text())
    conv = json.loads((VDIR / "conversion.json").read_text())
    sc = Maia3Scorer(threads=a.threads, bf16=a.bf16)
    pools = {k: load_pool_games(k, v) for k, v in manifest.items()}
    groups = {k: player_estimates(pg, sc, conv) for k, pg in pools.items()}
    (VDIR / "player_estimates.json").write_text(json.dumps(
        {k: [{kk: vv for kk, vv in r.items() if not kk.startswith("_")} for r in rows] for k, rows in groups.items()}, indent=1))

    cal = {"_meta": {"model": sc.model_name, "precision": "bf16" if sc.bf16 else "fp32", "window": WINDOW,
                     "method": "classical: raw = alpha + beta*actual on group A; estimate = (raw-alpha)/beta; "
                               "form per pool chosen by leave-one-out error on group A"},
           "conversion": conv}
    val = {"n_players": sum(len(v) for v in manifest.values()), "window": WINDOW,
           "games_per_player": GAMES_PER_PLAYER, "by_pool": {}, "conversion": conv}
    for v in VARIANTS:
        lines = choose_corrections(groups, v)
        for k, line in lines.items():
            cal.setdefault(k, {})[v] = line
    for k, rows in groups.items():
        platform, speed = k.split("_")
        out = {}
        for v in VARIANTS:
            line = cal.get(k, {}).get(v)
            if not line or line["beta"] <= 0.05:
                out[v] = {"usable": False, "note": "slope too flat: the estimate barely moves with rating"}
                continue
            A = [r for r in rows if r["group"] == "A" and v in r]
            B = [r for r in rows if r["group"] == "B" and v in r]
            if len(B) < 5:
                continue
            act = np.array([r["actual"] for r in B])
            raw = np.array([r[v]["raw"] for r in B])
            est = (raw - line["alpha"]) / line["beta"]
            err = est - act
            base = np.full_like(act, np.mean([r["actual"] for r in A]))
            ae, be = np.abs(err), np.abs(act - base)
            lo, hi = _paired_ci(ae, be)
            noise = np.array([r[v]["boot_sd"] for r in B]) / line["beta"]
            sys_sd = float(np.sqrt(max(0.0, np.var(err) - np.mean(noise ** 2))))
            o = {"usable": True, "n_fit": len(A), "n_test": len(B),
                 "mae_cal": float(ae.mean()), "medae_cal": float(np.median(ae)), "rmse_cal": float(np.sqrt((err ** 2).mean())),
                 "bias_cal": float(err.mean()), "mae_raw": float(np.abs(raw - act).mean()),
                 "mae_baseline": float(be.mean()), "baseline": float(base[0]), "mae_diff_ci95": [lo, hi],
                 "beats_baseline": bool(hi < 0),
                 "r_cal": float(np.corrcoef(est, act)[0, 1]), "noise_sd_mean": float(np.sqrt(np.mean(noise ** 2))),
                 "systematic_sd": sys_sd, "cal": line,
                 "test_points": [{"actual": round(float(x)), "cal": round(float(y)), "raw": round(float(z)),
                                  "n_games": r["n_games"]} for x, y, z, r in zip(act, est, raw, B)]}
            # fit-group ratings, so a report can redo the comparison for players near any given rating
            o["fit_actuals"] = sorted(round(float(r["actual"])) for r in A)
            out[v] = o
        val["by_pool"][k] = out
    val["temporal"] = temporal_validation(groups, cal, val["by_pool"])
    (ROOT / "data" / "calibration.json").write_text(json.dumps(cal, indent=1))
    (ROOT / "data" / "validation.json").write_text(json.dumps(val, indent=1))
    for k, out in val["by_pool"].items():
        o = out.get("a_all", {})
        if o.get("usable"):
            print(f"{k:16s} [{o['cal']['form']:>10s}] test n={o['n_test']:3d}  MAE {o['mae_cal']:.0f}  (raw {o['mae_raw']:.0f}, guess-the-mean "
                  f"{o['mae_baseline']:.0f})  r={o['r_cal']:.2f}  beats baseline: {o['beats_baseline']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sample", "score", "fit", "all"])
    ap.add_argument("--lichess", default=None, help="sample step: your Lichess name (excluded; your opponents seed the sample)")
    ap.add_argument("--chesscom", default=None, help="sample step: your Chess.com name (same)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bf16", action="store_true")
    a = ap.parse_args()
    steps = ["sample", "score", "fit"] if a.step == "all" else [a.step]
    for s in steps:
        t = time.time()
        {"sample": cmd_sample, "score": cmd_score, "fit": cmd_fit}[s](a)
        print(f"[{s} done in {(time.time() - t) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
