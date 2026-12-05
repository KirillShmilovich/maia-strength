"""Sanity checks for the Maia-3 move-probability wrapper.

Run:  python -m pytest -q tests/test_maia.py     (or: python tests/test_maia.py)

`python tests/test_maia.py` prints a JSON summary. estimate.py runs the same checks once per model
(run_all) and caches the summary for the report.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import chess
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maia3.dataset import get_legal_moves_mask, tokenize_board  # noqa: E402
from mstrength.maia import (MOVE_INDEX, ALL_MOVES, Maia3Scorer, history_tokens,  # noqa: E402
                            move_to_index, positions_from_moves)

_SC = None


def scorer() -> Maia3Scorer:
    global _SC
    if _SC is None:
        _SC = Maia3Scorer(threads=4)
    return _SC


def use_scorer(sc: Maia3Scorer) -> None:
    """Run the checks against an existing scorer (estimate.py passes the model it is using)."""
    global _SC
    _SC = sc


def lp_for(board: chess.Board, elo=1500, opp=1500, hist=None):
    hist = hist or [tokenize_board(board)]
    toks = history_tokens(hist).unsqueeze(0)
    mask = get_legal_moves_mask(board, MOVE_INDEX).unsqueeze(0)
    e = torch.tensor([elo]); o = torch.tensor([opp])
    return scorer().log_probs(toks, mask, e, o)[0], scorer().logits(toks, e, o)[0]


FIXED = [
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",      # white en passant
    "rnbqkbnr/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq f3 0 3",      # black en passant
    "r3k2r/pppqbppp/2np1n2/4p3/4P3/2NP1N2/PPPQBPPP/R3K2R w KQkq - 0 8",   # both castlings, white
    "r3k2r/pppqbppp/2np1n2/4p3/4P3/2NP1N2/PPPQBPPP/R3K2R b KQkq - 0 8",   # both castlings, black
    "1n6/2P2k2/8/8/8/8/2p2K2/1N6 w - - 0 1",                              # promotions with capture
    "1n6/2P2k2/8/8/8/8/2p2K2/1N6 b - - 0 1",
]


def random_positions(n=300, seed=1):
    rng = random.Random(seed)
    out = [chess.Board(f) for f in FIXED]
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(0, 120)):
            moves = list(b.legal_moves)
            if not moves:
                break
            # bias towards promotions/castling so they actually show up
            special = [m for m in moves if m.promotion or b.is_castling(m) or b.is_en_passant(m)]
            b.push(rng.choice(special) if special and rng.random() < 0.7 else rng.choice(moves))
        if not b.is_game_over():
            out.append(b)
    return out


# ---------------------------------------------------------------------------
def test_every_legal_move_has_unique_index():
    seen_promo = seen_under = seen_castle = seen_ep = 0
    for b in random_positions():
        idx = [move_to_index(b, m) for m in b.legal_moves]
        assert len(set(idx)) == len(idx), f"index collision in {b.fen()}"
        mask = get_legal_moves_mask(b, MOVE_INDEX)
        assert int(mask.sum()) == b.legal_moves.count()
        for m in b.legal_moves:
            seen_promo += bool(m.promotion)
            seen_under += bool(m.promotion and m.promotion != chess.QUEEN)
            seen_castle += b.is_castling(m)
            seen_ep += b.is_en_passant(m)
    assert seen_promo and seen_under and seen_castle and seen_ep, (seen_promo, seen_under, seen_castle, seen_ep)


def test_probabilities_sum_to_one():
    worst = 0.0
    for b in random_positions(60, seed=2):
        lp, _ = lp_for(b, elo=random.choice([600, 1500, 2600]))
        s = float(lp.exp().sum())
        worst = max(worst, abs(s - 1))
        # no legal move gets zero probability, no illegal move gets any
        legal = {move_to_index(b, m) for m in b.legal_moves}
        assert all(math.isfinite(float(lp[i])) for i in legal)
        assert sum(1 for i in range(len(lp)) if math.isfinite(float(lp[i]))) == len(legal)
    assert worst < 1e-4, worst
    return worst


def _board_with_history(line: str):
    b = chess.Board(); hist = [tokenize_board(b)]
    for san in line.split():
        b.push_san(san); hist.append(tokenize_board(b))
    return b, hist


def test_castling_encoded_king_two_squares():
    """Castling is O-O = e1g1 (king two squares) in python-chess and in Maia's vocabulary.

    The model is trained with a legal-move mask, so raw logits of illegal moves
    (such as e1h1, king-takes-rook) are meaningless; the real check is that in
    Ruy Lopez positions where castling is the main human move, Maia gives O-O a
    large legal-move probability for both colours.
    """
    out = {}
    for name, line in [("white_O-O", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6"),
                       ("black_O-O", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3")]:
        b, hist = _board_with_history(line)
        m = b.parse_san("O-O")
        assert m.uci() in ("e1g1", "e8g8")
        assert move_to_index(b, m) == MOVE_INDEX["e1g1"]
        lp, _ = lp_for(b, 1500, 1500, hist=hist)
        p = float(lp[MOVE_INDEX["e1g1"]].exp())
        top = int(lp.argmax())
        assert p > 0.3 and top == MOVE_INDEX["e1g1"], (name, p)
        out[name] = round(p, 3)
    return out


def test_promotion_both_colors():
    w = chess.Board("8/4P3/8/8/8/8/k7/6K1 w - - 0 1")
    lp, _ = lp_for(w)
    pq = float(lp[move_to_index(w, chess.Move.from_uci("e7e8q"))].exp())
    pn = float(lp[move_to_index(w, chess.Move.from_uci("e7e8n"))].exp())
    assert pq > 0.8 and pq > pn, (pq, pn)
    bl = w.mirror()     # same position, colours swapped, black to move
    lpb, _ = lp_for(bl)
    pqb = float(lpb[move_to_index(bl, chess.Move.from_uci("e2e1q"))].exp())
    assert abs(pq - pqb) < 1e-5, (pq, pqb)
    # under-promotion: f8=N+ forks king g6 and queen d7 (the best move)
    u = chess.Board("8/3q1P2/6k1/8/8/8/8/K7 w - - 0 1")
    fn = chess.Move.from_uci("f7f8n")
    assert fn in u.legal_moves
    p_lo = float(lp_for(u, 800, 800)[0][move_to_index(u, fn)].exp())
    p_hi = float(lp_for(u, 2400, 2400)[0][move_to_index(u, fn)].exp())
    assert p_hi > p_lo, (p_lo, p_hi)
    ub = u.mirror()
    p_hi_b = float(lp_for(ub, 2400, 2400)[0][move_to_index(ub, chess.Move.from_uci("f2f1n"))].exp())
    assert abs(p_hi - p_hi_b) < 1e-5
    return {"white_e8=Q": round(pq, 4), "black_e1=Q": round(pqb, 4), "white_e8=N": round(pn, 5), "fork_f8=N_at_800": round(p_lo, 4), "fork_f8=N_at_2400": round(p_hi, 4), "fork_f1=N_black_2400": round(p_hi_b, 4)}


def test_colour_symmetry():
    """A position and its colour-mirror (black to move) give identical move probabilities."""
    worst = 0.0
    for b in random_positions(40, seed=3):
        lp, _ = lp_for(b, 1400, 1700)
        mb = b.mirror()
        lpm, _ = lp_for(mb, 1400, 1700)
        for m in b.legal_moves:
            mm = chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion)
            assert mm in mb.legal_moves
            worst = max(worst, abs(float(lp[move_to_index(b, m)]) - float(lpm[move_to_index(mb, mm)])))
    assert worst < 1e-4, worst
    return worst


# ---------------------------------------------------------------------------
def history_and_precision_check(games: list[dict], n_games=8):
    """Compare history encodings and fp32 vs bf16 on real games, at the players' actual ratings."""
    from mstrength.score import parse_moves
    res = {}
    sc = scorer()
    prev_bf16, sc.bf16 = sc.bf16, False   # compare in fp32, restore the caller's setting at the end
    rows = {"uci": [], "none": []}
    bf_diff = []
    illegal_mass = []
    for g in games[:n_games]:
        moves = parse_moves(g)
        r = {"w": g["players"]["white"]["rating"], "b": g["players"]["black"]["rating"]}
        for mode in ("uci", "none"):
            toks, masks, idx, se, oe = [], [], [], [], []
            for ply, b, mv, t, m in positions_from_moves(moves, history_mode=mode):
                if ply < 10 or b.legal_moves.count() < 2:
                    continue
                me, op = ("w", "b") if b.turn == chess.WHITE else ("b", "w")
                toks.append(t); masks.append(m); idx.append(move_to_index(b, mv))
                se.append(r[me]); oe.append(r[op])
            toks = torch.stack(toks); masks = torch.stack(masks)
            se = torch.tensor(se); oe = torch.tensor(oe); idx = torch.tensor(idx)
            lp = sc.log_probs(toks, masks, se, oe)
            rows[mode] += lp.gather(1, idx[:, None]).squeeze(1).tolist()
            if mode == "uci":
                raw = torch.softmax(sc.logits(toks, se, oe), -1)
                illegal_mass += (raw * (~masks)).sum(1).tolist()
                sc.bf16 = True
                lpb = sc.log_probs(toks, masks, se, oe)
                sc.bf16 = False
                bf_diff += (lpb.gather(1, idx[:, None]) - lp.gather(1, idx[:, None])).squeeze(1).tolist()
    for mode, v in rows.items():
        res[f"mean_logp_{mode}_history"] = sum(v) / len(v)
        res[f"top_match_proxy_{mode}"] = sum(math.exp(x) for x in v) / len(v)
    res["n_moves"] = len(rows["uci"])
    res["mean_illegal_mass_unmasked"] = sum(illegal_mass) / len(illegal_mass)
    res["bf16_mean_abs_logp_diff"] = sum(abs(x) for x in bf_diff) / len(bf_diff)
    res["bf16_mean_logp_bias"] = sum(bf_diff) / len(bf_diff)
    sc.bf16 = prev_bf16
    return res


def test_history_on_real_games():
    games = _games()
    if not games:
        return
    res = history_and_precision_check(games, 4)
    assert res["mean_logp_uci_history"] > res["mean_logp_none_history"]


def _games():
    p = ROOT / "data" / "cache" / "games"
    out = []
    for f in sorted(p.glob("*/*.ndjson")) if p.exists() else []:
        out += [json.loads(l) for l in f.open()][:20]
    from mstrength.lichess import usable
    return [g for g in out if usable(g)]


def run_all(games: list[dict] | None = None) -> dict:
    out = {"model": scorer().model_name}
    test_every_legal_move_has_unique_index(); out["unique_move_indices"] = "pass"
    out["prob_sum_max_error"] = test_probabilities_sum_to_one()
    out["castling"] = test_castling_encoded_king_two_squares()
    out["promotion"] = test_promotion_both_colors()
    out["colour_symmetry_max_logp_diff"] = test_colour_symmetry()
    games = _games() if games is None else games
    if games:
        out["real_games"] = history_and_precision_check(games, 8)
    return out


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2))
