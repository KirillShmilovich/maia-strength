"""Turn per-move Maia log-probabilities into rating estimates.

For a set of moves M, LL(R) = sum_{m in M} log P_Maia(m | position, R).  The
estimate is argmax_R LL(R) on the 600..2600 grid, refined by fitting a parabola
through the peak and its two neighbours.  Uncertainty comes from a bootstrap
over whole games (moves within a game are not independent).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import chess
import numpy as np

from . import RATINGS
from .engine import phase_of, win_prob_losses

R = np.array(RATINGS, dtype=float)
STEP = 100.0
TIME_TROUBLE = 30.0
CLOCK_BUCKETS = [(0, 10, "<10s"), (10, 30, "10–30s"), (30, 60, "30–60s"), (60, 120, "1–2 min"),
                 (120, 300, "2–5 min"), (300, 1e9, "5+ min")]
PHASES = ["opening", "middlegame", "endgame"]
# Lichess's analysis cut-offs: a move that drops the mover's win chance by at least 5 / 10 / 15
# percentage points is an inaccuracy / mistake / blunder (0.1 / 0.2 / 0.3 on Lichess's -1..+1 scale).
SLIPS = (5.0, 10.0, 15.0)
VARIANTS = ("a_all", "b_all", "a_no_tt", "b_no_tt")


# ---------------------------------------------------------------------------
def peak(ll: np.ndarray) -> tuple[float, bool]:
    """Refined argmax of a curve over the rating grid; second value = at grid edge."""
    i = int(np.argmax(ll))
    if i == 0 or i == len(ll) - 1:
        return float(R[i]), True
    a, b, c = ll[i - 1], ll[i], ll[i + 1]
    den = a - 2 * b + c
    off = 0.0 if den >= 0 else 0.5 * (a - c) / den
    return float(R[i] + STEP * max(-0.5, min(0.5, off))), False


def peaks(mat: np.ndarray) -> np.ndarray:
    """Vectorised `peak` for each row of a (n, len(R)) matrix."""
    i = np.argmax(mat, axis=1)
    j = np.clip(i, 1, len(R) - 2)
    rows = np.arange(len(mat))
    a, b, c = mat[rows, j - 1], mat[rows, j], mat[rows, j + 1]
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den < 0, 0.5 * (a - c) / den, 0.0)
    off = np.clip(off, -0.5, 0.5)
    est = R[j] + STEP * off
    edge = (i == 0) | (i == len(R) - 1)
    est[edge] = R[i[edge]]
    return est


def bootstrap(per_game: np.ndarray, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Estimates from resampling whole games with replacement. per_game: (G, len(R))."""
    G = per_game.shape[0]
    if G == 0:
        return np.array([])
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(G, np.full(G, 1 / G), size=n_boot)
    return peaks(counts @ per_game)


def interp_curve(vals: list[float], r: float) -> float:
    return float(np.interp(r, R, vals))


# ---------------------------------------------------------------------------
def load_calibration(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def calibrate(raw: float, cal: dict | None) -> float | None:
    """Invert the validation fit raw = alpha + beta * actual."""
    if not cal or cal.get("beta", 0) <= 0.05:
        return None
    return float((raw - cal["alpha"]) / cal["beta"])


def summarize(per_game: np.ndarray, n_moves: int, cal: dict | None, n_boot=2000) -> dict:
    tot = per_game.sum(axis=0)
    est, edge = peak(tot)
    boot = bootstrap(per_game, n_boot)
    out = {
        "estimate": round(est, 1),
        "at_edge": edge,
        "n_moves": int(n_moves),
        "n_games": int(per_game.shape[0]),
        "curve_ll": [round(float(x), 3) for x in tot],
        "curve_mean": [round(float(x) / max(n_moves, 1), 5) for x in tot],
        "ci95": [round(float(np.percentile(boot, 2.5)), 1), round(float(np.percentile(boot, 97.5)), 1)] if len(boot) else None,
        "ci80": [round(float(np.percentile(boot, 10)), 1), round(float(np.percentile(boot, 90)), 1)] if len(boot) else None,
        "boot_sd": round(float(np.std(boot)), 1) if len(boot) else None,
        "boot_hist": np.histogram(boot, bins=np.arange(550, 2700, 50))[0].tolist() if len(boot) else [],
        "calibrated": None,
    }
    if cal and calibrate(est, cal) is not None:
        out["calibrated"] = round(calibrate(est, cal), 1)
        out["calibrated_ci95"] = [round(calibrate(x, cal), 1) for x in out["ci95"]] if out["ci95"] else None
        out["calibrated_ci80"] = [round(calibrate(x, cal), 1) for x in out["ci80"]] if out["ci80"] else None
        out["calibration"] = cal
    return out


# ---------------------------------------------------------------------------
def side_moves(score: dict, color: str, mode: str, exclude_tt: bool):
    """Scored moves of one side: list of (ply, rec)."""
    key = "la" if mode == "a" else "lb"
    out = []
    for ply, rec in enumerate(score["plies"]):
        if rec["color"] != color or rec.get("skip") or key not in rec:
            continue
        if exclude_tt and rec.get("clock") is not None and rec["clock"] < TIME_TROUBLE:
            continue
        out.append((ply, rec))
    return out


def game_curve(score, color, mode, exclude_tt):
    mv = side_moves(score, color, mode, exclude_tt)
    key = "la" if mode == "a" else "lb"
    if not mv:
        return np.zeros(len(R)), 0
    return np.sum([r[key] for _, r in mv], axis=0), len(mv)


def my_color(g: dict, me: set) -> str:
    """me: set of (platform, lower-case user id)."""
    plat = g.get("platform", "lichess")
    return "w" if (plat, g["players"]["white"]["user"]["id"].lower()) in me else "b"


def result_for(g: dict, color: str) -> str:
    w = g.get("winner")
    if w is None:
        return "D"
    return "W" if (w == "white") == (color == "w") else "L"


def vs_opponents(pairs, me: set, line: dict | None, n_boot: int = 2000, seed: int = 5) -> dict | None:
    """You minus your opponents, from the same games. Each resample of whole games gives both
    estimates, so anything that shifts both sides alike (the time control, the rating level,
    Maia having no clock) cancels. Adding the difference to your opponents' real average rating
    gives an estimate that leans on their known ratings instead of on the correction."""
    P = [(m[0], t[0], g) for m, t, g in pairs if m[1] and t[1]]
    if len(P) < 8:
        return None
    Mi, Th = np.array([p[0] for p in P]), np.array([p[1] for p in P])
    ok = line and line.get("beta", 0) > 0.05
    cv = (lambda v: (np.asarray(v) - line["alpha"]) / line["beta"]) if ok else (lambda v: np.asarray(v))
    counts = np.random.default_rng(seed).multinomial(len(P), np.full(len(P), 1 / len(P)), size=n_boot)
    d = cv(peaks(counts @ Mi)) - cv(peaks(counts @ Th))
    d0 = float(cv(peak(Mi.sum(0))[0]) - cv(peak(Th.sum(0))[0]))
    side = lambda g, mine: g["players"]["white" if (my_color(g, me) == "w") == mine else "black"]["rating"]  # noqa: E731
    my_mean = float(np.mean([side(p[2], True) for p in P]))
    opp_mean = float(np.mean([side(p[2], False) for p in P]))
    lo, hi = float(np.percentile(d, 10)), float(np.percentile(d, 90))
    return {"n_games": len(P), "diff": round(d0, 1), "diff_ci80": [round(lo, 1), round(hi, 1)],
            "my_rating": round(my_mean, 1), "opp_rating": round(opp_mean, 1),
            "adjusted": round(opp_mean + d0, 1), "adjusted_ci80": [round(opp_mean + lo, 1), round(opp_mean + hi, 1)],
            "scale": "pool" if ok else "raw"}


def analyze(games: list[dict], scores: dict, evals: dict, me: set, pool: str,
            calibration: dict | None = None, current_rating: int | None = None, tau: float | None = None) -> dict:
    """tau: likelihood tempering for the time model, from validation players (else from your games)."""
    games = sorted(games, key=lambda g: g["createdAt"])   # chronological
    cal_all = (calibration or {}).get(pool, {}) if calibration else {}
    platform, speed = pool.split("_")
    res: dict = {"pool": pool, "platform": platform, "speed": speed, "ratings": RATINGS, "n_games": len(games)}

    # ---- aggregate estimates for me and for the opponents -----------------
    for who in ("me", "opp"):
        block = {}
        for subset, ex in (("all", False), ("no_tt", True)):
            for mode in ("a", "b"):
                per_game, n = [], 0
                for g in games:
                    c = my_color(g, me)
                    if who == "opp":
                        c = "b" if c == "w" else "w"
                    curve, k = game_curve(scores[g["id"]], c, mode, ex)
                    if k:
                        per_game.append(curve)
                        n += k
                per_game = np.array(per_game) if per_game else np.zeros((0, len(R)))
                block[f"{mode}_{subset}"] = summarize(per_game, n, cal_all.get(f"{mode}_{subset}"))
        res[who] = block

    my_r = [g["players"]["white" if my_color(g, me) == "w" else "black"]["rating"] for g in games]
    op_r = [g["players"]["black" if my_color(g, me) == "w" else "white"]["rating"] for g in games]
    res["actual"] = {"mean": round(float(np.mean(my_r)), 1) if my_r else None,
                     "first": my_r[0] if my_r else None, "last": my_r[-1] if my_r else None,
                     "min": min(my_r) if my_r else None, "max": max(my_r) if my_r else None,
                     "current": current_rating}
    res["opp_actual_mean"] = round(float(np.mean(op_r)), 1) if op_r else None

    # ---- per-game records (corrected onto the pool's own scale when a correction exists)
    def C(raw, variant):
        if raw is None:
            return None
        v = calibrate(raw, cal_all.get(variant))
        return round(v if v is not None else raw)
    res["calibrated"] = bool(cal_all.get("a_all"))
    hm = "a" if res["me"]["a_all"]["n_moves"] else "b"   # headline mode (b only if a is unavailable)
    rows, details = [], {}
    rolling_src, pair_src = [], []
    pg = {"me": {v: [] for v in VARIANTS}, "n_me": {v: [] for v in VARIANTS},
          "opp": {v: [] for v in VARIANTS[:2]}, "n_opp": {v: [] for v in VARIANTS[:2]}}
    for g in games:
        c = my_color(g, me)
        oc = "b" if c == "w" else "w"
        sc = scores[g["id"]]
        mine = {m: game_curve(sc, c, m, False) for m in ("a", "b")}
        theirs = {m: game_curve(sc, oc, m, False) for m in ("a", "b")}
        for v in VARIANTS:
            m, tt = v[0], v.endswith("no_tt")
            cm = mine[m] if not tt else game_curve(sc, c, m, True)
            pg["me"][v].append([round(float(x), 2) for x in cm[0]] if cm[1] else None)
            pg["n_me"][v].append(int(cm[1]))
            if not tt:
                ct = theirs[m]
                pg["opp"][v].append([round(float(x), 2) for x in ct[0]] if ct[1] else None)
                pg["n_opp"][v].append(int(ct[1]))
        rolling_src.append(mine[hm][0])
        pair_src.append((mine[hm], theirs[hm], g))
        ev = evals.get(g["id"])
        wpl = win_prob_losses(ev["cp"]) if ev else None
        my_w = [wpl[i] for i in range(len(wpl)) if (i % 2 == 0) == (c == "w")] if wpl else []
        op_w = [wpl[i] for i in range(len(wpl)) if (i % 2 == 0) != (c == "w")] if wpl else []
        P = g["players"]
        me_p, op_p = (P["white"], P["black"]) if c == "w" else (P["black"], P["white"])
        op = g.get("opening") or {}
        clk = g.get("clock") or {}
        row = {
            "id": g["id"], "ts": g["createdAt"],
            "date": dt.datetime.fromtimestamp(g["createdAt"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "color": c, "opp": op_p["user"]["name"], "my_rating": me_p["rating"], "opp_rating": op_p["rating"],
            "result": result_for(g, c), "status": g.get("status"),
            "opening": op.get("name", "?"), "eco": op.get("eco", ""),
            "tc": f"{clk.get('initial', 0) // 60}+{clk.get('increment', 0)}" if clk else "",
            "url": g.get("url", f"https://lichess.org/{g['id']}") + ("/black" if c == "b" and g.get("platform", "lichess") == "lichess" else ""),
            "est_a": C(peak(mine["a"][0])[0], "a_all") if mine["a"][1] else None,
            "est_b": C(peak(mine["b"][0])[0], "b_all") if mine["b"][1] else None,
            "opp_est_a": C(peak(theirs["a"][0])[0], "a_all") if theirs["a"][1] else None,
            "opp_est_b": C(peak(theirs["b"][0])[0], "b_all") if theirs["b"][1] else None,
            "est_a_edge": bool(mine["a"][1]) and peak(mine["a"][0])[1],
            "n_moves": mine[hm][1], "opp_n_moves": theirs[hm][1],
            "my_wpl": round(float(np.mean(my_w)), 2) if my_w else None,
            "my_blunders": sum(x >= SLIPS[2] for x in my_w) if wpl else None,
            "my_mistakes": sum(SLIPS[1] <= x < SLIPS[2] for x in my_w) if wpl else None,
            "opp_wpl": round(float(np.mean(op_w)), 2) if op_w else None,
            "eval_source": ev["source"] if ev else None,
            "plies": len(sc["plies"]),
        }
        rows.append(row)
        details[g["id"]] = game_detail(g, sc, ev, wpl)
    res["games"] = rows
    res["details"] = details
    res["pergame"] = pg            # aligned with res["games"] (oldest first), for any window of games
    res["vs_opp"] = vs_opponents(pair_src, me, cal_all.get(f"{hm}_all"))

    # ---- strength over time (see temporal.py) -------------------------------
    from . import temporal
    chrono = [i for i in sorted(range(len(games)), key=lambda i: games[i]["createdAt"]) if rows[i]["n_moves"]]
    res["timeline"] = None
    if len(chrono) >= 8:
        C = np.array([rolling_src[i] for i in chrono])
        line = cal_all.get(f"{hm}_all")
        own_tau = temporal.temper_factor(C)
        t = tau or own_tau or 0.5
        res["timeline"] = {
            "ids": [games[i]["id"] for i in chrono],
            "ratings_grid": RATINGS,
            "curves": [[round(float(v), 2) for v in c] for c in C],
            "track": temporal.track(C, t, line),
            "trend": temporal.linear_trend(C, t, line),
            "tau": round(float(t), 4), "tau_source": "validation players" if tau else ("your games" if own_tau else "default"),
            "recent_n": temporal.RECENT,
        }

    # ---- moves that pushed the estimate up / down ---------------------------
    est = res["me"][f"{hm}_all"]["estimate"] or 1500
    lo, hi = max(600, est - 300), min(2600, est + 300)
    infl = []
    for g in games:
        c = my_color(g, me)
        for ply, rec in side_moves(scores[g["id"]], c, hm, False):
            p_lo, p_hi = interp_curve(rec["l" + hm], lo), interp_curve(rec["l" + hm], hi)
            top_hi = (rec.get("top") or {}).get("2000") or []
            infl.append({"id": g["id"], "ply": ply, "san": rec["san"], "delta": round(p_hi - p_lo, 3),
                         "p_lo": round(float(np.exp(p_lo)), 4), "p_hi": round(float(np.exp(p_hi)), 4),
                         "clock": rec.get("clock"), "best_2000": top_hi[0][0] if top_hi else None})
    infl.sort(key=lambda x: x["delta"])
    res["influential"] = {"lo": lo, "hi": hi, "down": infl[:60], "up": infl[::-1][:60]}   # the report filters to the games shown

    # ---- win probability lost by phase and clock ----------------------------
    res["wp_games"] = [wp_game(g, scores[g["id"]]["plies"], win_prob_losses(evals[g["id"]]["cp"]), me)
                       if evals.get(g["id"]) else None for g in games]
    res["wp_cats"] = {"phase": PHASES, "clock": [b[2] for b in CLOCK_BUCKETS], "slips": SLIPS}
    src = [(evals.get(g["id"]) or {}).get("source", "none") for g in games]
    res["eval_sources"] = {k: src.count(k) for k in sorted(set(src))}
    return res


def wp_game(g: dict, plies: list, wpl: list, me: set) -> dict:
    """Per game and side: [moves, total win% lost, inaccuracies, mistakes, blunders] by game phase and
    by time left on the mover's clock. Summed over any set of games in the report."""
    c = my_color(g, me)
    out = {who: {"phase": {}, "clock": {}} for who in ("me", "opp")}

    def add(d, key, loss):
        a = d.setdefault(key, [0, 0.0, 0, 0, 0])
        a[0] += 1
        a[1] = round(a[1] + loss, 2)
        if loss >= SLIPS[2]:
            a[4] += 1
        elif loss >= SLIPS[1]:
            a[3] += 1
        elif loss >= SLIPS[0]:
            a[2] += 1
    b = chess.Board()
    for ply, rec in enumerate(plies):
        if ply < len(wpl):
            who = out["me" if rec["color"] == c else "opp"]
            add(who["phase"], phase_of(ply, g, b), wpl[ply])
            clk = rec.get("clock")
            if clk is not None:
                add(who["clock"], next(name for lo, hi, name in CLOCK_BUCKETS if lo <= clk < hi), wpl[ply])
        b.push(chess.Move.from_uci(rec["uci"]))
    return out


DETAIL_RATINGS = list(range(600, 2700, 200))      # 11 ratings kept for the move viewer
DETAIL_TOP = ("800", "1600", "2400")


def game_detail(g: dict, sc: dict, ev: dict | None, wpl: list | None) -> dict:
    """Compact per-game data for the viewer (positions are rebuilt in the browser from UCI moves)."""
    idx = [RATINGS.index(r) for r in DETAIL_RATINGS]
    la, top = [], []
    for rec in sc["plies"]:
        la.append([round(rec["la"][i] * 100) for i in idx] if "la" in rec else
                  ([round(rec["lb"][i] * 100) for i in idx] if "lb" in rec else None))
        t = rec.get("top")
        top.append("|".join(";".join(f"{san}:{round(p * 100)}" for san, p in t.get(r, [])) for r in DETAIL_TOP) if t else None)
    return {"uci": " ".join(r["uci"] for r in sc["plies"]), "san": " ".join(r["san"] for r in sc["plies"]),
            "clock": [None if r.get("clock") is None else round(r["clock"]) for r in sc["plies"]],
            "la": la, "la_mode": "a" if any("la" in r for r in sc["plies"]) else "b", "top": top,
            "skip": "".join({"opening": "o", "forced": "f"}.get(r.get("skip"), "-") for r in sc["plies"]),
            "cp": [round(x) for x in ev["cp"]] if ev else None,
            "wpl": [round(x, 1) for x in wpl] if wpl else None}
