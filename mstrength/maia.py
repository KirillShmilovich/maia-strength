"""Maia-3 wrapper that returns the full move distribution, not just the top move.

The released UCI engine (maia3/uci.py) samples a single move.  Here we reuse the
same tokenisation, legal-move mask and checkpoint loading, but expose:

* the log-probability of every legal move (softmax over the legal mask only),
* batching over many (position, self-rating, opponent-rating) triples, so one
  position can be scored at all 21 candidate ratings in one forward pass.

History encoding follows the authors' UCI `--use-uci-history` mode exactly:
the last 8 positions (current one last), each tokenised from the perspective
of the side to move *in that position*, padded at the front with the oldest
available position.
"""
from __future__ import annotations

import argparse
import os
from collections import deque
from dataclasses import dataclass

import chess
import torch

from maia3.dataset import get_legal_moves_mask, tokenize_board
from maia3.model_registry import apply_model_config, resolve_checkpoint_path, resolve_model_spec
from maia3.models import MAIA3Model
from maia3.utils import get_all_possible_moves, mirror_move

ALL_MOVES = get_all_possible_moves()          # 4096 from-to pairs + 256 promotions
MOVE_INDEX = {m: i for i, m in enumerate(ALL_MOVES)}
HISTORY = 8


def move_to_index(board: chess.Board, move: chess.Move) -> int:
    """Index of `move` in Maia's vocabulary (side-to-move perspective)."""
    uci = move.uci()
    if board.turn == chess.BLACK:
        uci = mirror_move(uci)
    return MOVE_INDEX[uci]


def index_to_move(board: chess.Board, idx: int) -> chess.Move:
    uci = ALL_MOVES[idx]
    if board.turn == chess.BLACK:
        uci = mirror_move(uci)
    return chess.Move.from_uci(uci)


def history_tokens(history: list[torch.Tensor], mode: str = "uci") -> torch.Tensor:
    """(64, 12*HISTORY) tensor from a list of per-position tokenisations.

    mode="uci": as the released engine (front-padded with the oldest position).
    mode="none": the current position repeated (what the engine does without
                 --use-uci-history).
    """
    if mode == "none":
        hist = [history[-1]] * HISTORY
    else:
        hist = list(history[-HISTORY:])
        if len(hist) < HISTORY:
            hist = [hist[0]] * (HISTORY - len(hist)) + hist
    return torch.cat(hist, dim=1)


@dataclass
class Position:
    """A position to score, with everything needed to batch it."""
    tokens: torch.Tensor        # (64, 96) float
    legal_mask: torch.Tensor    # (4352,) bool
    board: chess.Board


class Maia3Scorer:
    def __init__(self, model: str = "maia3-5m", device: str = "cpu", threads: int | None = None,
                 bf16: bool = False):
        if threads:
            torch.set_num_threads(threads)
        self.bf16 = bf16
        cfg = argparse.Namespace(
            device=device, history=HISTORY, use_padding=True, include_time_info=False,
            dim_emb=128, num_blocks=8, mlp_ratio=2.0, dropout=0.0, use_gab=True,
            use_relative_bias=False, use_absolute_pe=False, use_rms_norm=True,
            omit_qkv_biases=True, activation="gelu",
        )
        spec = resolve_model_spec(model)
        apply_model_config(cfg, spec)
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        try:  # use the cached checkpoint without touching the network
            path = resolve_checkpoint_path(spec, local_files_only=True)
        except Exception:
            path = resolve_checkpoint_path(spec)
        net = MAIA3Model(cfg)
        ckpt = torch.load(path, map_location=device, weights_only=True)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        sd = {k.replace("smolgen", "gab"): v for k, v in sd.items()}
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        net.eval()
        self.net = net.to(device)
        self.cfg = cfg
        self.device = device
        self.model_name = spec.name
        self.checkpoint = path

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def logits(self, tokens: torch.Tensor, self_elos: torch.Tensor, oppo_elos: torch.Tensor) -> torch.Tensor:
        """Raw move logits, shape (B, 4352)."""
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.bf16 and self.device == "cpu"):
            lm, _v, _p = self.net(tokens.to(self.device), self_elos.to(self.device), oppo_elos.to(self.device))
        return lm.float()

    @torch.inference_mode()
    def log_probs(self, tokens, legal_mask, self_elos, oppo_elos, chunk: int = 512) -> torch.Tensor:
        """Log-probabilities over the legal moves (illegal = -inf), shape (B, 4352)."""
        out = []
        for s in range(0, tokens.shape[0], chunk):
            lg = self.logits(tokens[s:s + chunk], self_elos[s:s + chunk], oppo_elos[s:s + chunk])
            lg = lg.masked_fill(~legal_mask[s:s + chunk].to(lg.device), float("-inf"))
            out.append(torch.log_softmax(lg, dim=-1).cpu())
        return torch.cat(out)

    @torch.inference_mode()
    def value_wdl(self, tokens, self_elos, oppo_elos) -> torch.Tensor:
        """Maia's value head: (B, 3) = [loss, draw, win] for the side to move."""
        _lm, v, _p = self.net(tokens.to(self.device), self_elos.to(self.device), oppo_elos.to(self.device))
        return torch.softmax(v.float(), dim=-1).cpu()


def positions_from_moves(moves: list[chess.Move], start: chess.Board | None = None,
                         history_mode: str = "uci"):
    """Yield (ply, board_before, move, tokens, legal_mask) for each move of a game."""
    board = (start or chess.Board()).copy()
    hist: deque = deque(maxlen=HISTORY)
    hist.append(tokenize_board(board))
    for ply, mv in enumerate(moves):
        toks = history_tokens(list(hist), history_mode)
        mask = get_legal_moves_mask(board, MOVE_INDEX)
        yield ply, board.copy(stack=False), mv, toks, mask
        board.push(mv)
        hist.append(tokenize_board(board))
