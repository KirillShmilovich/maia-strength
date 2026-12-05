"""How playing strength changes from game to game.

Model
-----
Your (raw, Maia-scale) strength s_t may drift between games as a Gaussian random walk,
    s_t = s_{t-1} + N(0, sigma^2),
and game t's evidence about s_t is its Maia likelihood curve LL_t(s) (the sum of the log-
probabilities of your moves in that game at rating s).

Moves inside one game are correlated, so a raw game likelihood is overconfident. It is
tempered, exp(tau * LL_t(s)), with tau chosen so that the model's uncertainty for a fixed
strength matches the bootstrap over whole games (tau = model-based variance / bootstrap
variance of the estimate).

Inference is exact on a 5-point grid (forward filtering, backward smoothing, and backward
sampling of whole paths); game curves are interpolated with cubics between Maia's 100-point
ratings. The drift size sigma is not fixed in advance. Each candidate
value, including sigma = 0 ("your strength never changed"), is weighted by its marginal
likelihood: how well it predicted each game from the ones before it (Bayesian model
averaging, 50% prior weight on "no change"). The Bayes factor of drift vs no drift is the
evidence that your strength changed at all.
"""
from __future__ import annotations

import numpy as np

from .estimator import R, STEP, bootstrap, calibrate, peak

GRID = np.arange(600.0, 2600.0 + 1e-9, 5.0)
SIGMAS = (0.0, 5.0, 10.0, 20.0, 40.0)        # raw Maia points per game
PRIOR_STATIC = 0.5
RECENT = 25                                   # "change over the last N games"


def temper_factor(per_game: np.ndarray, n_boot: int = 1000) -> float | None:
    """Model-based variance of the estimate / bootstrap variance (1 if moves were independent)."""
    if per_game.shape[0] < 8:
        return None
    tot = per_game.sum(0)
    i = int(np.argmax(tot))
    if i in (0, len(R) - 1):
        return None
    curv = (tot[i - 1] - 2 * tot[i] + tot[i + 1]) / STEP ** 2
    if curv >= 0:
        return None
    bv = float(np.var(bootstrap(per_game, n_boot, seed=3)))
    if bv <= 0:
        return None
    return float(np.clip((-1.0 / curv) / bv, 0.02, 1.0))


def _tangents(per_game: np.ndarray) -> np.ndarray:
    """Slopes of each game's curve at the grid points (per grid step), for cubic interpolation."""
    m = np.empty_like(per_game)
    m[:, 1:-1] = (per_game[:, 2:] - per_game[:, :-2]) / 2
    m[:, 0] = per_game[:, 1] - per_game[:, 0]
    m[:, -1] = per_game[:, -1] - per_game[:, -2]
    return m


def interp_curves(per_game: np.ndarray, pos: np.ndarray, rows=None, M=None) -> np.ndarray:
    """Cubic Hermite interpolation of the per-game curves at fractional grid positions `pos`
    (clipped to the grid). Straight lines between grid points would make every in-between
    rating look slightly worse than the grid ratings (the curves bend downwards), which pulls
    fits onto grid values; a cubic follows the curvature instead. `rows` picks the game for each
    element of `pos` (default: pos has one row per game)."""
    if M is None:
        M = _tangents(per_game)
    if rows is None:
        rows = np.arange(per_game.shape[0])[:, None]
    pos = np.clip(pos, 0, per_game.shape[1] - 1)
    i0 = np.minimum(np.floor(pos).astype(int), per_game.shape[1] - 2)
    f = pos - i0
    f2, f3 = f * f, f * f * f
    return ((2 * f3 - 3 * f2 + 1) * per_game[rows, i0] + (f3 - 2 * f2 + f) * M[rows, i0]
            + (-2 * f3 + 3 * f2) * per_game[rows, i0 + 1] + (f3 - f2) * M[rows, i0 + 1])


def _kernel(sigma: float):
    if sigma == 0:
        return None
    d = GRID[None, :] - GRID[:, None]
    k = np.exp(-0.5 * (d / sigma) ** 2)
    return k / k.sum(1, keepdims=True)          # k[i, j] = P(next = j | now = i)


def _run(E: np.ndarray, logc: np.ndarray, K, n_paths: int, rng):
    """Forward-backward for one sigma. E: (T, S) emissions scaled to max 1, logc: their log scales."""
    T, S = E.shape
    alpha = np.empty((T, S))
    a = np.full(S, 1.0 / S) * E[0]
    logz = np.log(a.sum()) + logc[0]
    alpha[0] = a / a.sum()
    for t in range(1, T):
        pred = alpha[t - 1] if K is None else alpha[t - 1] @ K
        a = pred * E[t]
        s = a.sum()
        logz += np.log(s) + logc[t]
        alpha[t] = a / s
    beta = np.ones(S)
    gamma = np.empty((T, S))
    gamma[-1] = alpha[-1]
    for t in range(T - 2, -1, -1):
        nb = E[t + 1] * beta
        beta = nb if K is None else K @ nb
        beta /= beta.sum()
        g = alpha[t] * beta
        gamma[t] = g / g.sum()
    paths = None
    if n_paths:
        x = np.empty((n_paths, T), dtype=int)
        cdf = np.cumsum(alpha[-1])
        x[:, -1] = np.minimum(np.searchsorted(cdf, rng.random(n_paths) * cdf[-1]), S - 1)
        for t in range(T - 2, -1, -1):
            if K is None:
                x[:, t] = x[:, t + 1]
                continue
            w = alpha[t][None, :] * K[:, x[:, t + 1]].T
            c = np.cumsum(w, 1)
            u = rng.random(n_paths) * c[:, -1]
            x[:, t] = np.minimum((c < u[:, None]).sum(1), S - 1)
        paths = GRID[x]
    return float(logz), gamma, paths


def _quantiles(p: np.ndarray, qs=(0.1, 0.5, 0.9)) -> list[float]:
    c = np.cumsum(p)
    c /= c[-1]
    return [float(np.interp(q, c, GRID)) for q in qs]


def track(per_game: np.ndarray, tau: float, cal: dict | None = None, n_paths: int = 2000, seed: int = 0) -> dict:
    """Smoothed strength per game, current form, change estimates and evidence of change.

    per_game: (T, len(R)) log-likelihood curves in chronological order. Results are on the
    pool's rating scale when `cal` (raw = alpha + beta * rating) is given, else Maia's scale.
    """
    T = per_game.shape[0]
    rng = np.random.default_rng(seed)
    ll = interp_curves(per_game, np.broadcast_to((GRID - R[0]) / STEP, (T, len(GRID)))) * tau
    logc = ll.max(1)
    E = np.exp(ll - logc[:, None])
    runs = {s: _run(E, logc, _kernel(s), 0, rng) for s in SIGMAS}
    prior = {s: PRIOR_STATIC if s == 0 else (1 - PRIOR_STATIC) / (len(SIGMAS) - 1) for s in SIGMAS}
    lz = np.array([runs[s][0] + np.log(prior[s]) for s in SIGMAS])
    w = np.exp(lz - lz.max())
    w /= w.sum()
    post = dict(zip(SIGMAS, w))
    drift = np.array([runs[s][0] for s in SIGMAS if s > 0])
    log_bf = float(np.log(np.mean(np.exp(drift - drift.max()))) + drift.max() - runs[0.0][0])
    gamma = sum(post[s] * runs[s][1] for s in SIGMAS)
    counts = rng.multinomial(n_paths, w)
    paths = np.vstack([_run(E, logc, _kernel(s), int(n), rng)[2] for s, n in zip(SIGMAS, counts) if n])

    ok = cal is not None and cal.get("beta", 0) > 0.05
    to = (lambda v: (np.asarray(v) - cal["alpha"]) / cal["beta"]) if ok else (lambda v: np.asarray(v))
    dto = (lambda v: np.asarray(v) / cal["beta"]) if ok else (lambda v: np.asarray(v))

    def change(k):
        d = dto(paths[:, -1] - paths[:, -k])
        return {"games": int(k), "p10": float(np.percentile(d, 10)), "p50": float(np.percentile(d, 50)),
                "p90": float(np.percentile(d, 90)), "p_up": float((d > 0).mean())}

    bf = float(np.exp(log_bf))
    evidence = "strong" if bf >= 10 else "moderate" if bf >= 3 else "none"
    cur = to(_quantiles(gamma[-1], (0.025, 0.1, 0.5, 0.9, 0.975)))
    return {
        "tau": round(float(tau), 4), "sigma_post": {str(s): round(float(p), 4) for s, p in post.items()},
        "p_change": round(float(1 - post[0.0]), 4), "log10_bf": round(log_bf / np.log(10), 3), "evidence": evidence,
        "smooth": [[round(float(v), 1) for v in to(_quantiles(g))] for g in gamma],   # p10, p50, p90 per game
        "current": {"p025": float(cur[0]), "p10": float(cur[1]), "p50": float(cur[2]), "p90": float(cur[3]),
                    "p975": float(cur[4])},
        "change_all": change(T) if T > 1 else None,
        "change_recent": change(min(RECENT, T)) if T > RECENT else None,
        "scale": "pool" if ok else "raw",
    }


def linear_trend(per_game: np.ndarray, tau: float | None = None, cal: dict | None = None,
                 n_boot: int = 1000, seed: int = 4) -> dict | None:
    """Best straight line through strength over the games: s_t = a + b * x_t with x_t running from
    -1/2 (first game) to +1/2 (last), so b is the change from the first to the last game.

    Fitted by maximum likelihood on a grid. The 80% range comes from resampling whole games (each
    keeping its place in time) and refitting, like every other range in the report. `tau` is
    accepted for compatibility and not used: the resampling already measures game-to-game noise."""
    T = per_game.shape[0]
    if T < 8:
        return None
    x = (np.arange(T) - (T - 1) / 2) / max(T - 1, 1)
    A = np.arange(600.0, 2600.0 + 1e-9, 10.0)
    B = np.arange(-1200.0, 1200.0 + 1e-9, 10.0)
    rows, M = np.arange(T)[None, :], _tangents(per_game)
    L = np.empty((T, len(A), len(B)), np.float32)            # per-game log-likelihood of each line
    for j, b in enumerate(B):
        L[:, :, j] = interp_curves(per_game, (A[:, None] + b * x[None, :] - R[0]) / STEP, rows, M).T
    flat = L.reshape(T, -1)
    best = int(np.argmax(flat.sum(0)))
    ia, jb = divmod(best, len(B))
    rng = np.random.default_rng(seed)
    slopes = []
    for k in range(0, n_boot, 200):
        idx = rng.integers(0, T, size=(min(200, n_boot - k), T))
        W = np.stack([np.bincount(r, minlength=T) for r in idx]).astype(np.float32)
        slopes.append(B[np.argmax(W @ flat, 1) % len(B)])
    slopes = np.concatenate(slopes)
    ok = cal is not None and cal.get("beta", 0) > 0.05
    k = (1 / cal["beta"]) if ok else 1.0
    a_hat, b_hat = A[ia], B[jb]
    line = a_hat + b_hat * x
    return {"change": float(b_hat * k), "p10": float(np.percentile(slopes, 10) * k),
            "p90": float(np.percentile(slopes, 90) * k), "p_up": float((slopes > 0).mean()),
            "per100": float(b_hat * k * 100 / max(T - 1, 1)), "games": int(T),
            "edge": bool(jb in (0, len(B) - 1)),
            "line": [round(float(calibrate(v, cal) if ok else v), 1) for v in (line[0], line[-1])]}


def split_half(per_game: np.ndarray, cal: dict | None, n_boot: int = 400) -> dict | None:
    """Second half of the games minus the first half, with an 80% range from bootstrapping each half."""
    T = per_game.shape[0]
    if T < 8:
        return None
    h = T // 2
    a, b = per_game[:h], per_game[h:]
    c = (lambda v: calibrate(v, cal)) if cal else (lambda v: v)
    ea, eb = c(peak(a.sum(0))[0]), c(peak(b.sum(0))[0])
    if ea is None or eb is None:
        return None
    ba = np.array([c(v) for v in bootstrap(a, n_boot, seed=1)])
    bb = np.array([c(v) for v in bootstrap(b, n_boot, seed=2)])
    d = bb - ba
    return {"est": float(eb - ea), "p10": float(np.percentile(d, 10)), "p90": float(np.percentile(d, 90))}
