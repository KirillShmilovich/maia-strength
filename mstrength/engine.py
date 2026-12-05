"""Win probability lost per move, from Lichess server evals or local Stockfish.

Win% follows Lichess (lila WinPercent): 50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1),
with cp clamped to +-1000 and mate scores mapped to +-1000.

If Lichess analysed the game, its evals (one per ply, White's point of view) are
used.  Otherwise the game is analysed locally with Stockfish at a fixed node
count.  The eval source is recorded per game.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import chess
import chess.engine

from .score import parse_moves

START_CP = 20  # eval of the initial position (White's view)


def win_pct(cp: float) -> float:
    cp = max(-1000.0, min(1000.0, cp))
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def _cp_from_lichess(e: dict) -> float:
    if "mate" in e:
        return 1000.0 if e["mate"] > 0 else -1000.0
    return float(e["eval"])


def find_stockfish() -> str | None:
    for c in ("stockfish", "/usr/games/stockfish", "/usr/local/bin/stockfish"):
        p = shutil.which(c) or (c if Path(c).exists() else None)
        if p:
            return p
    return None


def _terminal_cp(board: chess.Board) -> float | None:
    """Exact value for game-over positions (White's view)."""
    if board.is_checkmate():
        return -1000.0 if board.turn == chess.WHITE else 1000.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0
    return None


def lichess_evals(g: dict) -> list[float] | None:
    """cp after each ply from Lichess's server analysis, or None if incomplete."""
    an = g.get("analysis")
    n = len(g["moves"].split())
    if not an:
        return None
    moves = parse_moves(g)
    b = chess.Board()
    out = []
    for ply, mv in enumerate(moves):
        b.push(mv)
        t = _terminal_cp(b)
        if t is not None:
            out.append(t)
        elif ply < len(an) and ("eval" in an[ply] or "mate" in an[ply]):
            out.append(_cp_from_lichess(an[ply]))
        else:
            return None
    return out if len(out) == n else None


def stockfish_evals(g: dict, eng: chess.engine.SimpleEngine, nodes: int) -> list[float]:
    moves = parse_moves(g)
    b = chess.Board()
    out = []
    for mv in moves:
        b.push(mv)
        t = _terminal_cp(b)
        if t is not None:
            out.append(t)
            continue
        info = eng.analyse(b, chess.engine.Limit(nodes=nodes))
        out.append(float(info["score"].white().score(mate_score=1000)))
    return out


def evaluate_games(games: list[dict], cache_dir: Path, nodes: int = 100_000, use_stockfish: bool = True,
                   threads: int = 4, progress: bool = True) -> dict[str, dict]:
    """Return {game_id: {"source": ..., "cp": [cp after each ply, White's view]}}."""
    d = cache_dir / "evals"
    d.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    need = []
    for g in games:
        f = d / f"{g['id']}.json"
        if f.exists():
            out[g["id"]] = json.loads(f.read_text())
            continue
        cp = lichess_evals(g)
        if cp is not None:
            out[g["id"]] = {"source": "lichess", "cp": cp}
            f.write_text(json.dumps(out[g["id"]]))
        else:
            need.append(g)
    sf = find_stockfish() if use_stockfish else None
    if need and sf:
        if progress:
            print(f"  Stockfish: analysing {len(need)} games without Lichess evals ({nodes} nodes/position)")
        eng = chess.engine.SimpleEngine.popen_uci(sf)
        eng.configure({"Threads": threads, "Hash": 128})
        try:
            ver = eng.id.get("name", "Stockfish")
            for i, g in enumerate(need):
                cp = stockfish_evals(g, eng, nodes)
                out[g["id"]] = {"source": f"{ver} ({nodes // 1000}k nodes)", "cp": cp}
                (d / f"{g['id']}.json").write_text(json.dumps(out[g["id"]]))
                if progress and ((i + 1) % 10 == 0 or i + 1 == len(need)):
                    print(f"    {i + 1}/{len(need)}", flush=True)
        finally:
            eng.quit()
    elif need and progress:
        print(f"  {len(need)} games have no Lichess evals and Stockfish is unavailable/disabled: no win-prob stats for them")
    return out


def win_prob_losses(cp_after: list[float]) -> list[float]:
    """Win% lost by the mover on each ply (>= 0)."""
    out = []
    prev = START_CP
    for ply, cp in enumerate(cp_after):
        wb, wa = win_pct(prev), win_pct(cp)
        if ply % 2 == 0:   # white moved
            out.append(max(0.0, wb - wa))
        else:
            out.append(max(0.0, wa - wb))
        prev = cp
    return out


# --- port of Lichess's Divider (lila/modules/game/src/main/Divider.scala) -------------
def _majors_minors(b: chess.Board) -> int:
    return sum(len(b.pieces(pt, c)) for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
               for c in (True, False))


def _backrank_sparse(b: chess.Board) -> bool:
    w = sum(1 for sq in chess.SquareSet(chess.BB_RANK_1) if (p := b.piece_at(sq)) and p.color == chess.WHITE)
    k = sum(1 for sq in chess.SquareSet(chess.BB_RANK_8) if (p := b.piece_at(sq)) and p.color == chess.BLACK)
    return w < 4 or k < 4


def _region_score(white: int, black: int, y: int) -> int:
    table = {
        (0, 0): 0, (1, 0): 1 + (8 - y), (2, 0): 2 + (y - 2) if y > 2 else 0,
        (3, 0): 3 + (y - 1) if y > 1 else 0, (4, 0): 3 + (y - 1) if y > 1 else 0,
        (0, 1): 1 + y, (1, 1): 5 + abs(4 - y), (2, 1): 4 + y, (3, 1): 5 + y,
        (0, 2): 2 + (6 - y) if y < 6 else 0, (1, 2): 4 + (6 - y), (2, 2): 7,
        (0, 3): 3 + (7 - y) if y < 7 else 0, (1, 3): 5 + (6 - y), (0, 4): 3 + (7 - y) if y < 7 else 0,
    }
    return table.get((white, black), 0)


def _mixedness(b: chess.Board) -> int:
    total = 0
    for r in range(7):
        for f in range(7):
            w = k = 0
            for dr in (0, 1):
                for df in (0, 1):
                    p = b.piece_at(chess.square(f + df, r + dr))
                    if p:
                        if p.color == chess.WHITE:
                            w += 1
                        else:
                            k += 1
            total += _region_score(w, k, r + 1)
    return total


def divide(moves: list[chess.Move]) -> dict:
    """{'middle': ply, 'end': ply} like Lichess's game division (keys absent if not reached)."""
    b = chess.Board()
    boards = [b.copy(stack=False)]
    for mv in moves:
        b.push(mv)
        boards.append(b.copy(stack=False))
    mid = next((i for i, x in enumerate(boards)
                if _majors_minors(x) <= 10 or _backrank_sparse(x) or _mixedness(x) > 150), None)
    end = next((i for i, x in enumerate(boards) if _majors_minors(x) <= 6), None) if mid is not None else None
    out = {}
    if mid is not None and (end is None or mid < end):
        out["middle"] = mid
    if end is not None:
        out["end"] = end
    return out


def phase_of(ply: int, g: dict, board: chess.Board | None = None) -> str:
    """Phase of the move made at `ply`, from Lichess's division (or our port of it)."""
    div = g.get("division")
    if div is None:
        div = g["division"] = divide(parse_moves(g))
    mid, end = div.get("middle"), div.get("end")
    if end is not None and ply >= end:
        return "endgame"
    if mid is not None and ply >= mid:
        return "middlegame"
    if mid is None and end is None:
        return "opening" if ply < 20 else "middlegame"
    return "opening"
