"""HumanFish System 1 + System 2 calculation-adjusted human move policy (pure-NumPy <0.1ms CPU inference).

Combines DSC-150M 1-ply intuition log-probabilities with a learned calculation-adjustment offset conditioned on
Stockfish move quality (drop, only-move gap, d6/d12 tactical visibility) and the mover's Elo + causal clock budget,
normalized via a single softmax over candidate moves plus an explicit 'other moves' bucket.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

EPS_P = 1e-5

CAND_FEATURES = [
    # System 1 (DSC-150M)
    "log_p_dsc",
    "p_dsc",
    "dsc_rank_norm",
    "dsc_outside_top5",
    "dsc_entropy",
    "dsc_top1_p",
    "dsc_top1_minus_top2",
    # Objective quality & tactical depth (Stockfish 19)
    "drop_mover",
    "log1p_drop10",
    "is_sf_best",
    "sf_gap_1_2",
    "is_d6_best",
    "is_d12_best",
    "sf_d6_agrees_best",
    "sf_d12_agrees_best",
    "sf_depth_gap_abs",
    "sf_cp_abs_norm",
    "in_check",
    "legal_move_count_log",
    "game_phase_norm",
    # Calculation budget (Elo + strictly causal clocks)
    "elo_mover_norm",
    "elo_diff_mover_norm",
    "log_clk_mover",
    "log_eff_spm_mover",
    "clk_ratio_log_mover",
    "is_time_trouble_mover",
    "tc_is_classical",
    "tc_is_rapid",
    "tc_is_blitz",
    # Bounded-rationality interactions
    "drop_x_log_clk",
    "drop_x_elo",
    "best_x_gap_x_log_clk",
    "best_x_d12",
    "best_x_d6",
    "best_x_not_d12",
    "hidden_best_signal",
]


def build_candidate_feature_matrix(
    cands: list[dict[str, Any]],
    ctx: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build (X [K, F], log_p_dsc [K], log_p_other) for K candidate moves in a position.

    Each item in `cands` must have keys:
      p_dsc (float), rank (int, 0..15), drop_mover (float), is_sf_best (0/1), is_d6_best (0/1), is_d12_best (0/1).
    `ctx` provides position-level context (elo_mover, elo_diff_mover, log_clk_mover, log_eff_spm_mover,
    clk_ratio_log_mover, is_time_trouble_mover, tc_is_classical, tc_is_rapid, tc_is_blitz,
    dsc_entropy, dsc_top1_p, dsc_top1_minus_top2, sf_gap_1_2, sf_d6_agrees_best, sf_d12_agrees_best,
    sf_depth_gap_abs, sf_cp_abs, in_check, legal_move_count, game_phase).
    """
    k = len(cands)
    x = np.zeros((k, len(CAND_FEATURES)), dtype=np.float32)
    log_p = np.zeros(k, dtype=np.float64)

    dsc_ent = float(ctx.get("dsc_entropy", 1.5))
    dsc_t1 = float(ctx.get("dsc_top1_p", 0.4))
    dsc_gap = float(ctx.get("dsc_top1_minus_top2", 0.15))
    sf_gap = float(ctx.get("sf_gap_1_2", 0.0))
    d6_ag = float(ctx.get("sf_d6_agrees_best", 0.5))
    d12_ag = float(ctx.get("sf_d12_agrees_best", 0.5))
    d_gap = float(ctx.get("sf_depth_gap_abs", 0.0))
    cp_norm = min(1.0, float(ctx.get("sf_cp_abs", 0.0)) / 500.0)
    in_chk = float(ctx.get("in_check", 0.0))
    lm_log = math.log1p(max(0.0, float(ctx.get("legal_move_count", 30.0))))
    ph_norm = float(ctx.get("game_phase", 12.0)) / 24.0

    elo_m_norm = (float(ctx.get("elo_mover", 2600.0)) - 2550.0) / 200.0
    elo_d_norm = float(ctx.get("elo_diff_mover", 0.0)) / 200.0
    log_clk = float(ctx.get("log_clk_mover", math.log1p(1800.0)))
    log_spm = float(ctx.get("log_eff_spm_mover", math.log1p(120.0)))
    clk_rat = float(ctx.get("clk_ratio_log_mover", 0.0))
    tt_m = float(ctx.get("is_time_trouble_mover", 0.0))
    tc_cl = float(ctx.get("tc_is_classical", 1.0))
    tc_rp = float(ctx.get("tc_is_rapid", 0.0))
    tc_bl = float(ctx.get("tc_is_blitz", 0.0))

    sum_p = 0.0
    for i, c in enumerate(cands):
        p = max(0.0, min(1.0, float(c["p_dsc"])))
        sum_p += p
        lp = math.log(max(p, EPS_P))
        log_p[i] = lp
        rk = int(c.get("rank", i))
        drop = max(0.0, float(c.get("drop_mover", 0.0)))
        is_b = float(c.get("is_sf_best", 0.0))
        is_d6 = float(c.get("is_d6_best", 0.0))
        is_d12 = float(c.get("is_d12_best", 0.0))

        x[i] = (
            lp,
            p,
            min(10.0, float(rk)) / 10.0,
            1.0 if rk >= 5 else 0.0,
            dsc_ent,
            dsc_t1,
            dsc_gap,
            drop,
            math.log1p(10.0 * drop),
            is_b,
            sf_gap,
            is_d6,
            is_d12,
            d6_ag,
            d12_ag,
            d_gap,
            cp_norm,
            in_chk,
            lm_log,
            ph_norm,
            elo_m_norm,
            elo_d_norm,
            log_clk,
            log_spm,
            clk_rat,
            tt_m,
            tc_cl,
            tc_rp,
            tc_bl,
            drop * log_clk,
            drop * elo_m_norm,
            is_b * sf_gap * log_clk,
            is_b * is_d12,
            is_b * is_d6,
            is_b * (1.0 - is_d12),
            is_b * sf_gap * (1.0 - p),
        )

    p_other = max(EPS_P, 1.0 - min(1.0 - EPS_P, sum_p))
    return x, log_p, math.log(p_other)


def _layernorm(z: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = z.mean(axis=-1, keepdims=True)
    var = ((z - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((z - mu) / np.sqrt(var + eps)) * gamma + beta


def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class MovePolicyModel:
    """Pure-NumPy System 1 + System 2 move policy reranker (<0.1ms CPU inference)."""

    def __init__(self, artifact: dict[str, Any]) -> None:
        self.version: str = artifact.get("version", "humanfish_move_policy")
        self.model_type: str = artifact["model_type"]
        self.mean = np.asarray(artifact["scaler_mean"], dtype=np.float64)
        self.scale = np.asarray(artifact["scaler_scale"], dtype=np.float64)
        self.alpha = float(artifact["alpha"])
        self.b_other = float(artifact["b_other"])
        self.w_lin = np.asarray(artifact["w_lin"], dtype=np.float64)
        self.b_lin = float(artifact["b_lin"])
        self.temp = float(artifact.get("temperature", 1.0))
        self.mlp: dict[str, np.ndarray] | None = artifact.get("mlp_weights")

    @classmethod
    def load(cls, path: Path | str) -> "MovePolicyModel":
        return cls(joblib.load(path))

    def predict_probs(
        self,
        cands: list[dict[str, Any]],
        ctx: dict[str, float],
    ) -> tuple[np.ndarray, float]:
        """Return (cand_probs [K], other_prob) summing to 1.0."""
        if not cands:
            return np.zeros(0, dtype=np.float64), 1.0
        x, log_p, log_other = build_candidate_feature_matrix(cands, ctx)
        xn = np.clip((x.astype(np.float64) - self.mean) / self.scale, -8.0, 8.0)
        offset = xn @ self.w_lin + self.b_lin
        if self.mlp is not None:
            m = self.mlp
            h = xn @ m["in_w"].T + m["in_b"]
            # Residual block(s)
            for bi in range(int(m["n_blocks"])):
                z = _layernorm(h, m[f"b{bi}_ln1_w"], m[f"b{bi}_ln1_b"])
                z = _silu(z)
                z = z @ m[f"b{bi}_fc1_w"].T + m[f"b{bi}_fc1_b"]
                z = _layernorm(z, m[f"b{bi}_ln2_w"], m[f"b{bi}_ln2_b"])
                z = _silu(z)
                z = z @ m[f"b{bi}_fc2_w"].T + m[f"b{bi}_fc2_b"]
                h = h + z
            h = _layernorm(h, m["out_ln_w"], m["out_ln_b"])
            h = _silu(h)
            offset = offset + (h @ m["out_w"].T + m["out_b"]).reshape(-1)

        logits = np.empty(len(cands) + 1, dtype=np.float64)
        logits[:-1] = (self.alpha * log_p + offset) / self.temp
        logits[-1] = (self.alpha * log_other + self.b_other) / self.temp
        logits -= logits.max()
        ex = np.exp(logits)
        probs = ex / ex.sum()
        return probs[:-1], float(probs[-1])
