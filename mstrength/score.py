"""Score moves with Maia-3 at each candidate rating.

For each non-skipped move we store log P(played move | position, history, rating R)
at all candidate ratings, in two modes:

  la  (mode a)  self rating = R, opponent rating = the opponent's real rating
                (Chess.com ratings are first converted to the Lichess scale Maia
                was trained on; see conversion in validate.py)
  lb  (mode b)  "blind": self rating = opponent rating = R (no real ratings used)

Each (game, mode, colours, opponent-rating input) is cached separately, so blind
scores can be computed first and mode (a) later, once a rating conversion exists.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import chess
import torch

from . import RATINGS
from .maia import Maia3Scorer, index_to_move, move_to_index, positions_from_moves

TOP_RATINGS = (800, 1200, 1600, 2000, 2400)   # ratings at which we keep Maia's top-3 moves (mode a)
SKIP_PLIES = 10


def parse_moves(g: dict) -> list[chess.Move]:
    b = chess.Board()
    out = []
    for san in g["moves"].split():
        m = b.parse_san(san)
        out.append(m)
        b.push(m)
    return out


def clock_before(g: dict, ply: int) -> float | None:
    """Seconds on the mover's clock just before making move `ply` (0-based)."""
    clocks = g.get("clocks") or []
    if ply < 2:
        return float(g["clock"]["initial"]) if g.get("clock") else None
    if ply - 2 < len(clocks) and clocks[ply - 2] is not None:
        return clocks[ply - 2] / 100.0
    return None


def cache_key(scorer: Maia3Scorer, history_mode: str = "uci") -> str:
    h = hashlib.sha1(json.dumps([RATINGS, TOP_RATINGS, SKIP_PLIES]).encode()).hexdigest()[:6]
    prec = "bf16" if scorer.bf16 else "fp32"
    return f"{scorer.model_name}-{history_mode}-{prec}-{h}"


def base_plies(g: dict) -> list[dict]:
    """Per-ply info that needs no model: SAN, colour, clock, skip reason."""
    out = []
    b = chess.Board()
    for ply, mv in enumerate(parse_moves(g)):
        n_legal = b.legal_moves.count()
        rec = {"san": b.san(mv), "uci": mv.uci(), "color": "w" if b.turn == chess.WHITE else "b",
               "clock": clock_before(g, ply), "n_legal": n_legal,
               "skip": "opening" if ply < SKIP_PLIES else ("forced" if n_legal == 1 else None)}
        out.append(rec)
        b.push(mv)
    return out


@torch.inference_mode()
def score_game(g: dict, scorer: Maia3Scorer, mode: str, colors: str = "wb",
               rating_in: dict | None = None, history_mode: str = "uci", chunk: int = 64) -> dict:
    """Return {"l": {ply: [logp at each rating]}, "top": {ply: {rating: [[san,p]...]}}} for one mode."""
    nR = len(RATINGS)
    rating_in = rating_in or {"w": g["players"]["white"]["rating"], "b": g["players"]["black"]["rating"]}
    todo = []
    for ply, board, mv, toks, mask in positions_from_moves(parse_moves(g), history_mode=history_mode):
        color = "w" if board.turn == chess.WHITE else "b"
        if ply < SKIP_PLIES or color not in colors or int(mask.sum()) == 1:
            continue
        todo.append((ply, toks, mask, move_to_index(board, mv), board, color))
    res = {"l": {}, "top": {}}
    if not todo:
        return res
    toks = torch.stack([t[1] for t in todo]).repeat_interleave(nR, dim=0)
    masks = torch.stack([t[2] for t in todo]).repeat_interleave(nR, dim=0)
    played = torch.tensor([t[3] for t in todo]).repeat_interleave(nR)
    self_e = torch.tensor(RATINGS * len(todo))
    if mode == "a":
        opp_e = torch.tensor([rating_in["b" if t[5] == "w" else "w"] for t in todo]).repeat_interleave(nR)
    else:
        opp_e = self_e.clone()
    want_top = mode == "a"
    tr_pos = torch.tensor([RATINGS.index(r) for r in TOP_RATINGS])
    lp_played = torch.empty(len(played))
    top_v, top_i = {}, {}
    for s in range(0, len(played), chunk):
        sl = slice(s, s + chunk)
        lg = scorer.logits(toks[sl], self_e[sl], opp_e[sl]).masked_fill(~masks[sl], float("-inf"))
        lp = torch.log_softmax(lg, dim=-1)
        lp_played[sl] = lp.gather(1, played[sl].unsqueeze(1)).squeeze(1)
        if want_top:
            v, i = lp.topk(3, dim=-1)
            for j in range(lp.shape[0]):
                row = s + j
                if row % nR in tr_pos:
                    top_v[row], top_i[row] = v[j], i[j]
    lp_played = lp_played.view(len(todo), nR)
    for k, (ply, _, _, _, board, _) in enumerate(todo):
        res["l"][str(ply)] = [round(float(x), 4) for x in lp_played[k]]
        if want_top:
            t = {}
            for r, j in zip(TOP_RATINGS, tr_pos.tolist()):
                row = k * nR + j
                t[str(r)] = [[board.san(index_to_move(board, int(top_i[row][q]))), round(float(top_v[row][q].exp()), 4)]
                             for q in range(3) if torch.isfinite(top_v[row][q])]
            res["top"][str(ply)] = t
    return res


def _path(d: Path, g: dict, mode: str, colors: str, rating_in: dict | None) -> Path:
    if mode == "b":
        return d / f"{g['id']}.b.{colors}.json"
    r = rating_in or {"w": g["players"]["white"]["rating"], "b": g["players"]["black"]["rating"]}
    return d / f"{g['id']}.a.{colors}.{r['w']}-{r['b']}.json"


def score_games(games: list[dict], scorer: Maia3Scorer, cache_dir: Path, modes=("a", "b"),
                colors_of=lambda g: "wb", rating_in_of=lambda g: None, history_mode: str = "uci",
                progress: bool = True, label: str = "") -> None:
    """Compute and cache scores (nothing returned; use load_scores)."""
    d = cache_dir / "scores" / cache_key(scorer, history_mode)
    d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for g in games:
        for mode in modes:
            cols = colors_of(g)
            rin = rating_in_of(g) if mode == "a" else None
            p = _path(d, g, mode, cols, rin)
            alt = _path(d, g, mode, "wb", rin)
            if not p.exists() and not alt.exists():
                jobs.append((g, mode, cols, rin, p))
    if not jobs:
        return
    if progress:
        print(f"  scoring {label}{len(jobs)} game-modes ({len(games) * len(modes) - len(jobs)} cached)", flush=True)
    t0 = time.time()
    for i, (g, mode, cols, rin, p) in enumerate(jobs):
        res = score_game(g, scorer, mode, cols, rin, history_mode)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, separators=(",", ":")))
        tmp.rename(p)
        if progress and ((i + 1) % 25 == 0 or i + 1 == len(jobs)):
            el = time.time() - t0
            print(f"    {i + 1}/{len(jobs)}  {el / (i + 1):.1f}s each, ~{el / (i + 1) * (len(jobs) - i - 1) / 60:.0f} min left",
                  flush=True)


def load_scores(games: list[dict], scorer: Maia3Scorer, cache_dir: Path, modes=("a", "b"),
                colors_of=lambda g: "wb", rating_in_of=lambda g: None, history_mode: str = "uci") -> dict:
    """{game_id: {"id", "plies": [per-ply dict with la/lb/top where scored]}}."""
    d = cache_dir / "scores" / cache_key(scorer, history_mode)
    out = {}
    for g in games:
        plies = base_plies(g)
        for mode in modes:
            cols = colors_of(g)
            rin = rating_in_of(g) if mode == "a" else None
            p = _path(d, g, mode, cols, rin)
            if not p.exists():
                p = _path(d, g, mode, "wb", rin)
            if not p.exists():
                continue
            res = json.loads(p.read_text())
            key = "la" if mode == "a" else "lb"
            for ply, vals in res["l"].items():
                plies[int(ply)][key] = vals
            for ply, t in res.get("top", {}).items():
                plies[int(ply)]["top"] = t
        out[g["id"]] = {"id": g["id"], "plies": plies}
    return out
