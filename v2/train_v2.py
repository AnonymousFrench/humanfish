"""HumanFish training, hermetically separated feature groups, ensembling (LGBM + CatBoost + ResMLP), and calibration."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# Hermetically separated feature groups (zero cross-component contamination)
# ---------------------------------------------------------------------------

ELO_MOVE_TC = [
    "white_elo", "black_elo", "avg_elo", "elo_diff_white", "elo_mover", "elo_opp", "elo_diff_mover",
    "ply", "fullmove", "is_white_to_move", "tc_is_classical", "tc_is_rapid", "tc_is_blitz",
]

BOARD_STRUCT = [
    "mat_white", "mat_black", "mat_diff_white", "mat_diff_mover", "mat_imbalance_abs",
    "non_pawn_mat", "game_phase", "pawn_total", "pawn_diff_white", "piece_count_total",
    "queenless", "opp_color_bishops", "pure_opp_bishops", "rook_endgame",
    "in_check", "legal_move_count", "halfmove_clock",
    "has_castling_white", "has_castling_black", "is_repetition_2",
]

BASE_SF = [
    "sf_w_white", "sf_d_white", "sf_l_white", "sf_cp_white", "sf_cp_abs",
    "sf_exp_white", "sf_exp_mover", "sf_adv_x_elo_diff",
]

SF_SHARPNESS = [
    "sf_d6_w_white", "sf_d6_d_white", "sf_d6_l_white", "sf_d6_cp_white", "sf_d6_exp_white",
    "sf_d12_w_white", "sf_d12_d_white", "sf_d12_l_white", "sf_d12_cp_white", "sf_d12_exp_white",
    "sf_deep_depth",
    "sf_d12_minus_d6_mover", "sf_deep_minus_d12_mover",
    "sf_depth_gap_exp_mover", "sf_depth_gap_exp_white", "sf_depth_gap_abs",
    "sf_d6_agrees_best", "sf_d12_agrees_best",
    "sf_gap_1_2", "sf_gap_1_3", "sf_gap_1_5", "sf_num_good_02", "sf_num_good_05",
    "sf_is_only_move", "signed_only_move_white",
    "sf_draw_x_queenless", "sf_draw_x_opp_bishops",
]

CLOCK_PURE = [
    "tc_initial_s", "tc_increment_s", "tc_has_move40",
    "clk_white_s", "clk_black_s", "clk_mover_s", "clk_opp_s",
    "log_clk_white", "log_clk_black", "log_clk_mover", "log_clk_opp",
    "clk_diff_white_s", "clk_diff_mover_s",
    "clk_ratio_log_white", "clk_ratio_log_mover",
    "clk_frac_white", "clk_frac_black",
    "think_prev_white_s", "think_prev_black_s",
    "log_think_mover", "log_think_opp",
    "moves_to_40", "log_eff_spm_mover", "log_eff_spm_opp", "eff_spm_ratio_log_white",
    "is_time_trouble_white", "is_time_trouble_black",
    "is_time_trouble_mover", "is_time_trouble_opp",
]

CLOCK_SF_BASE_INTER = ["sf_adv_x_clk_ratio"]
CLOCK_SF_SHARP_INTER = ["only_move_x_tt_white"]

DSC_PURE = [
    "dsc_w_white", "dsc_d_white", "dsc_l_white", "dsc_exp_white", "dsc_exp_mover",
    "dsc_entropy", "dsc_eff_moves", "dsc_top1_p", "dsc_top2_p", "dsc_top3_p",
    "dsc_top1_minus_top2", "dsc_top5_mass",
]

DSC_SF_INTER = [
    "dsc_sf_disagree_white", "dsc_sf_disagree_abs", "dsc_d_minus_sf_d",
]

HUMAN_REGRET_CORE = [
    "human_covered_mass", "human_ev_w_white", "human_ev_d_white", "human_ev_l_white",
    "human_ev_exp_white", "human_ev_exp_mover", "human_ev_std",
    "expected_regret_mover", "signed_regret_white", "human_ev_minus_sf_exp_white",
    "p_human_finds_best", "p_human_good_02", "p_human_good_05",
    "p_human_blunder_05", "p_human_blunder_08", "p_human_blunder_15",
    "signed_blunder08_white", "human_worst_likely_drop",
    "regret_x_inv_elo_white", "regret_x_blitz",
    "opp_refute_gap", "opp_refute_obvious",
    "punishable_regret_mover", "signed_punishable_regret_white",
]

HUMAN_REGRET_SHARP_INTER = [
    "hidden_only_move_score", "signed_hidden_only_move_white",
]

CLOCK_REGRET_INTER = [
    "regret_x_tt_white", "punish_regret_x_tt_white", "regret_x_inv_logclk_white",
]

LC0_PURE = [
    "lc0_w_white", "lc0_d_white", "lc0_l_white", "lc0_exp_white", "lc0_exp_mover",
    "lc0_cp_white", "lc0_depth", "lc0_draw_x_opp_bishops",
]

LC0_SF_INTER = [
    "lc0_sf_disagree_white", "lc0_sf_disagree_abs", "lc0_d_minus_sf_d", "lc0_agrees_sf_best",
]

LC0_DSC_INTER = [
    "lc0_dsc_disagree_white", "lc0_dsc_disagree_abs", "lc0_dsc_agrees_top1", "p_human_plays_lc0_best",
]

THREE_ENGINE_INTER = [
    "consensus_exp_white", "engine_spread_exp",
]

CLOCK_LC0_INTER = ["lc0_adv_x_clk_ratio"]


def select_features(
    *,
    use_board: bool = True,
    use_sf_base: bool = True,
    use_sf_sharp: bool = True,
    use_clocks: bool = True,
    use_dsc: bool = True,
    use_regret: bool = True,
    use_lc0: bool = True,
) -> list[str]:
    """Build a strictly clean feature set where every interaction requires ALL parent components."""
    cols: list[str] = list(ELO_MOVE_TC)
    if use_board:
        cols += BOARD_STRUCT
    if use_sf_base:
        cols += BASE_SF
    if use_sf_base and use_sf_sharp:
        cols += SF_SHARPNESS
    if use_clocks:
        cols += CLOCK_PURE
        if use_sf_base:
            cols += CLOCK_SF_BASE_INTER
        if use_sf_base and use_sf_sharp:
            cols += CLOCK_SF_SHARP_INTER
    if use_dsc:
        cols += DSC_PURE
        if use_sf_base:
            cols += DSC_SF_INTER
    if use_regret and use_dsc and use_sf_base:
        cols += HUMAN_REGRET_CORE
        if use_sf_sharp:
            cols += HUMAN_REGRET_SHARP_INTER
        if use_clocks:
            cols += CLOCK_REGRET_INTER
    if use_lc0:
        cols += LC0_PURE if use_board else [c for c in LC0_PURE if c != "lc0_draw_x_opp_bishops"]
        if use_sf_base:
            cols += LC0_SF_INTER
        if use_dsc:
            cols += LC0_DSC_INTER
        if use_sf_base and use_dsc:
            cols += THREE_ENGINE_INTER
        if use_clocks:
            cols += CLOCK_LC0_INTER

    cols_u = list(dict.fromkeys(cols))
    assert_clean_feature_set(
        cols_u,
        use_board=use_board,
        use_sf_base=use_sf_base,
        use_sf_sharp=use_sf_sharp,
        use_clocks=use_clocks,
        use_dsc=use_dsc,
        use_regret=use_regret,
        use_lc0=use_lc0,
    )
    return cols_u


def assert_clean_feature_set(
    cols: list[str],
    *,
    use_board: bool,
    use_sf_base: bool,
    use_sf_sharp: bool,
    use_clocks: bool,
    use_dsc: bool,
    use_regret: bool,
    use_lc0: bool,
) -> None:
    """Automated guard proving zero cross-group leakage in any baseline or ablation."""
    def _check_forbidden(tokens: tuple[str, ...], comp: str) -> None:
        bad = [c for c in cols if any(tok in c for tok in tokens)]
        if bad:
            raise AssertionError(f"Feature leakage for excluded component '{comp}': {bad}")

    if not use_dsc:
        _check_forbidden(
            ("dsc", "human_", "p_human_", "regret", "punish", "opp_refute", "hidden_only", "consensus_exp", "engine_spread"),
            "dsc",
        )
    if not use_regret:
        _check_forbidden(
            ("human_ev", "human_covered", "human_worst", "p_human_finds", "p_human_good", "p_human_blunder", "regret", "punish", "opp_refute", "hidden_only"),
            "regret",
        )
    if not use_lc0:
        _check_forbidden(("lc0", "consensus_exp", "engine_spread"), "lc0")
    if not use_clocks:
        _check_forbidden(
            ("clk", "think_", "moves_to_40", "eff_spm", "time_trouble", "_tt_", "tc_initial", "tc_increment", "tc_has_move40"),
            "clocks",
        )
    if not use_sf_base:
        _check_forbidden(
            ("sf_", "human_ev", "human_covered", "human_worst", "p_human_finds", "p_human_good", "p_human_blunder", "regret", "punish", "opp_refute", "only_move", "consensus_exp", "engine_spread"),
            "sf_base",
        )
    if not use_sf_sharp:
        _check_forbidden(
            ("sf_d6", "sf_d12", "sf_deep", "sf_depth_gap", "sf_gap_", "sf_num_good", "only_move", "sf_draw_x"),
            "sf_sharp",
        )
    if not use_board:
        _check_forbidden(
            ("mat_", "non_pawn", "game_phase", "pawn_", "piece_count", "queenless", "opp_color_bishops", "pure_opp_bishops", "rook_endgame", "in_check", "legal_move", "halfmove_clock", "castling", "repetition"),
            "board",
        )


def clip_and_norm(probs: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p = np.clip(probs, eps, 1.0 - eps)
    return p / p.sum(axis=1, keepdims=True)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, base_entropy: float | None = None) -> dict[str, float]:
    p = clip_and_norm(probs, eps=1e-5)
    n = len(y_true)
    ll = float(-np.mean(np.log(p[np.arange(n), y_true])))
    y_oh = np.eye(3)[y_true]
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
    pred_score = p[:, 2] + 0.5 * p[:, 1]
    true_score = y_true * 0.5
    score_mae = float(np.mean(np.abs(pred_score - true_score)))
    acc3 = float(np.mean(np.argmax(p, axis=1) == y_true))
    dec_mask = y_true != 1
    dec_pick = float(np.mean((pred_score[dec_mask] > 0.5) == (y_true[dec_mask] == 2))) if dec_mask.any() else 0.0
    draw_bias = float(p[:, 1].mean() - (y_true == 1).mean())

    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        mask = (pred_score >= bins[i]) & (pred_score < bins[i + 1] if i < 9 else pred_score <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(pred_score[mask].mean() - true_score[mask].mean())

    out = {
        "n": int(n),
        "logloss": ll,
        "brier": brier,
        "score_mae": score_mae,
        "acc3": acc3,
        "dec_pick": dec_pick,
        "draw_bias": draw_bias,
        "ece": float(ece),
    }
    if base_entropy is not None and base_entropy > 0:
        out["norm_logloss"] = ll / base_entropy
    return out


def paired_game_bootstrap_ci(
    y_true: np.ndarray,
    game_ids: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    pa = clip_and_norm(probs_a, eps=1e-5)
    pb = clip_and_norm(probs_b, eps=1e-5)
    idx = np.arange(len(y_true))
    diff = (-np.log(pa[idx, y_true])) - (-np.log(pb[idx, y_true]))
    grp = pd.DataFrame({"gid": game_ids, "diff": diff}).groupby("gid")["diff"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy()
    cnts = grp["count"].to_numpy()
    ng = len(sums)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s = rng.integers(0, ng, size=ng)
        boots[b] = sums[s].sum() / cnts[s].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": float(diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p_a_better": float(np.mean(boots < 0.0))}


class TemperatureCalibrator:
    def __init__(self) -> None:
        self.temp = 1.0
        self.bias = np.zeros(3, dtype=np.float64)

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray) -> "TemperatureCalibrator":
        logits = np.log(clip_and_norm(probs_val, eps=1e-5))

        def loss_fn(params: np.ndarray) -> float:
            t = math.exp(params[0])
            b = np.array([params[1], params[2], 0.0])
            p = softmax(logits / t + b[None, :], axis=1)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_val)), y_val], 1e-7, 1.0))))

        res = minimize(loss_fn, x0=np.zeros(3), method="BFGS")
        self.temp = float(math.exp(res.x[0]))
        self.bias = np.array([res.x[1], res.x[2], 0.0], dtype=np.float64)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logits = np.log(clip_and_norm(probs, eps=1e-5))
        return softmax(logits / self.temp + self.bias[None, :], axis=1)


def fit_logistic_baseline(
    df_tr: pd.DataFrame, df_val: pd.DataFrame, df_te: pd.DataFrame, prob_cols: list[str], extra_cols: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    def _mk(d: pd.DataFrame) -> np.ndarray:
        p = clip_and_norm(d[prob_cols].to_numpy(dtype=np.float64), eps=1e-4)
        return np.hstack([np.log(p), d[extra_cols].to_numpy(dtype=np.float64)])

    sc = StandardScaler()
    x_tr = sc.fit_transform(_mk(df_tr))
    x_val = sc.transform(_mk(df_val))
    x_te = sc.transform(_mk(df_te))
    clf = LogisticRegression(C=0.5, max_iter=1000)
    clf.fit(x_tr, df_tr["label"].to_numpy())
    return clf.predict_proba(x_val), clf.predict_proba(x_te)


def fit_lgbm_v2(
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    cols: list[str],
    seeds: tuple[int, ...] = (42, 101, 202),
    n_jobs: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[lgb.Booster], TemperatureCalibrator]:
    x_tr = df_tr[cols].to_numpy(dtype=np.float32)
    y_tr = df_tr["label"].to_numpy(dtype=np.int32)
    x_val = df_val[cols].to_numpy(dtype=np.float32)
    y_val = df_val["label"].to_numpy(dtype=np.int32)
    x_te = df_te[cols].to_numpy(dtype=np.float32)

    val_p = np.zeros((len(df_val), 3), dtype=np.float64)
    te_p = np.zeros((len(df_te), 3), dtype=np.float64)
    boosters: list[lgb.Booster] = []

    for seed in seeds:
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.025,
            "num_leaves": 63,
            "max_depth": 8,
            "min_child_samples": 120,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "seed": seed,
            "feature_fraction_seed": seed + 7,
            "bagging_seed": seed + 13,
            "verbose": -1,
            "n_jobs": n_jobs,
        }
        dtr = lgb.Dataset(x_tr, label=y_tr, feature_name=cols)
        dval = lgb.Dataset(x_val, label=y_val, feature_name=cols, reference=dtr)
        b = lgb.train(
            params, dtr, num_boost_round=3000, valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        val_p += b.predict(x_val, num_iteration=b.best_iteration) / len(seeds)
        te_p += b.predict(x_te, num_iteration=b.best_iteration) / len(seeds)
        boosters.append(b)
    cal = TemperatureCalibrator().fit(val_p, y_val)
    return cal.transform(val_p), cal.transform(te_p), boosters, cal


def fit_catboost_v2(
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    cols: list[str],
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray, CatBoostClassifier]:
    x_tr = df_tr[cols].to_numpy(dtype=np.float32)
    y_tr = df_tr["label"].to_numpy(dtype=np.int32)
    x_val = df_val[cols].to_numpy(dtype=np.float32)
    y_val = df_val["label"].to_numpy(dtype=np.int32)
    x_te = df_te[cols].to_numpy(dtype=np.float32)

    cb = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=4000,
        learning_rate=0.035,
        depth=7,
        l2_leaf_reg=8.0,
        random_seed=42,
        task_type="GPU" if use_gpu else "CPU",
        early_stopping_rounds=100,
        verbose=500,
    )
    cb.fit(x_tr, y_tr, eval_set=(x_val, y_val), use_best_model=True)
    return cb.predict_proba(x_val), cb.predict_proba(x_te), cb


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TabularResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, n_blocks: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.in_proj(x)))


def fit_resmlp_v2(
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    cols: list[str],
    epochs: int = 18,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = RobustScaler()
    x_tr = np.clip(sc.fit_transform(df_tr[cols].to_numpy(dtype=np.float32)), -10.0, 10.0).astype(np.float32)
    x_val = np.clip(sc.transform(df_val[cols].to_numpy(dtype=np.float32)), -10.0, 10.0).astype(np.float32)
    x_te = np.clip(sc.transform(df_te[cols].to_numpy(dtype=np.float32)), -10.0, 10.0).astype(np.float32)
    y_tr = df_tr["label"].to_numpy(dtype=np.int64)
    y_val = df_val["label"].to_numpy(dtype=np.int64)

    torch.manual_seed(42)
    model = TabularResMLP(len(cols), hidden=256, n_blocks=3, dropout=0.18).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    x_tr_t = torch.from_numpy(x_tr)
    y_tr_t = torch.from_numpy(y_tr)
    x_val_t = torch.from_numpy(x_val).to(device)
    x_te_t = torch.from_numpy(x_te).to(device)

    best_loss = 1e9
    best_state = None
    n = len(x_tr)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr_t[idx].to(device, non_blocking=True)
            yb = y_tr_t[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            v_logits = model(x_val_t)
            v_loss = float(loss_fn(v_logits, torch.from_numpy(y_val).to(device)).item())
        if v_loss < best_loss:
            best_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        val_p = torch.softmax(model(x_val_t), dim=1).cpu().numpy()
        te_p = torch.softmax(model(x_te_t), dim=1).cpu().numpy()

    return val_p, te_p, {"state_dict": best_state, "scaler": sc, "in_dim": len(cols)}


def fit_blend_weights(val_list: list[np.ndarray], y_val: np.ndarray) -> tuple[np.ndarray, TemperatureCalibrator]:
    """Find optimal non-negative simplex log-prob blend weights + temperature calibration on val."""
    k = len(val_list)
    log_ps = [np.log(clip_and_norm(p, eps=1e-5)) for p in val_list]

    def loss_fn(raw_w: np.ndarray) -> float:
        w = softmax(raw_w)
        comb = sum(w[i] * log_ps[i] for i in range(k))
        p = softmax(comb, axis=1)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_val)), y_val], 1e-7, 1.0))))

    res = minimize(loss_fn, x0=np.zeros(k), method="BFGS")
    w = softmax(res.x)
    val_blend = softmax(sum(w[i] * log_ps[i] for i in range(k)), axis=1)
    cal = TemperatureCalibrator().fit(val_blend, y_val)
    return w, cal


def apply_blend(prob_list: list[np.ndarray], weights: np.ndarray, cal: TemperatureCalibrator) -> np.ndarray:
    log_ps = [np.log(clip_and_norm(p, eps=1e-5)) for p in prob_list]
    comb = softmax(sum(weights[i] * log_ps[i] for i in range(len(prob_list))), axis=1)
    return cal.transform(comb)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    files = sorted(args.shards_dir.glob("shard_*.parquet"))
    print(f"Loading {len(files)} shards from {args.shards_dir}...", flush=True)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"Loaded {len(df):,} positions ({df['game_id'].nunique():,} games) x {df.shape[1]} cols in {time.time() - t0:.1f}s", flush=True)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)
    y_val = df_val["label"].to_numpy(dtype=np.int32)
    y_te = df_te["label"].to_numpy(dtype=np.int32)
    gids_te = df_te["game_id"].to_numpy()

    counts = np.bincount(y_te, minlength=3) / len(y_te)
    base_ent = float(-np.sum(counts * np.log(np.clip(counts, 1e-12, 1.0))))
    print(f"Splits -> train: {len(df_tr):,} ({df_tr['game_id'].nunique():,}g), val: {len(df_val):,} ({df_val['game_id'].nunique():,}g), test: {len(df_te):,} ({df_te['game_id'].nunique():,}g)")

    sf_cols = ["sf_l_white", "sf_d_white", "sf_w_white"]
    dsc_cols = ["dsc_l_white", "dsc_d_white", "dsc_w_white"]
    lc0_cols = ["lc0_l_white", "lc0_d_white", "lc0_w_white"]
    ctx_cols = ["elo_diff_white", "avg_elo", "game_phase", "tc_is_classical", "tc_is_rapid", "tc_is_blitz", "is_white_to_move"]

    test_preds: dict[str, np.ndarray] = {}
    test_metrics: dict[str, dict[str, float]] = {}

    # 0. Raw Stockfish 19 (250k)
    test_preds["0_raw_sf19_250k"] = df_te[sf_cols].to_numpy(dtype=np.float64)
    test_metrics["0_raw_sf19_250k"] = compute_metrics(y_te, test_preds["0_raw_sf19_250k"], base_ent)

    # 1. Calibrated SF + Elo + TC (multinomial logistic)
    _, pt = fit_logistic_baseline(df_tr, df_val, df_te, sf_cols, ctx_cols)
    test_preds["1_cal_sf_elo_tc"] = pt
    test_metrics["1_cal_sf_elo_tc"] = compute_metrics(y_te, pt, base_ent)

    # 2. Raw DSC-150M WDL
    test_preds["2_raw_dsc150m"] = df_te[dsc_cols].to_numpy(dtype=np.float64)
    test_metrics["2_raw_dsc150m"] = compute_metrics(y_te, test_preds["2_raw_dsc150m"], base_ent)

    # 3. Raw Lc0 WDL
    test_preds["3_raw_lc0"] = df_te[lc0_cols].to_numpy(dtype=np.float64)
    test_metrics["3_raw_lc0"] = compute_metrics(y_te, test_preds["3_raw_lc0"], base_ent)

    # 4. CPU-servable No-Lc0 With-Time & Board-Only models
    feats_no_lc0 = select_features(use_lc0=False, use_clocks=True)
    print(f"[Training] 4_lgbm_no_lc0_with_time ({len(feats_no_lc0)} feats)...", flush=True)
    _, pt_nl, lgb_nl, cal_nl = fit_lgbm_v2(df_tr, df_val, df_te, feats_no_lc0, n_jobs=args.n_jobs)
    test_preds["4_lgbm_no_lc0_with_time"] = pt_nl
    test_metrics["4_lgbm_no_lc0_with_time"] = compute_metrics(y_te, pt_nl, base_ent)

    feats_no_lc0_nc = select_features(use_lc0=False, use_clocks=False)
    print(f"[Training] 4b_lgbm_no_lc0_board_only ({len(feats_no_lc0_nc)} feats)...", flush=True)
    _, pt_nl_nc, lgb_nl_nc, cal_nl_nc = fit_lgbm_v2(df_tr, df_val, df_te, feats_no_lc0_nc, n_jobs=args.n_jobs)
    test_preds["4b_lgbm_no_lc0_board_only"] = pt_nl_nc
    test_metrics["4b_lgbm_no_lc0_board_only"] = compute_metrics(y_te, pt_nl_nc, base_ent)

    # 5. Full Board-Only (all non-clock features)
    feats_board_only = select_features(use_clocks=False)
    print(f"[Training] 5_lgbm_full_board_only ({len(feats_board_only)} feats)...", flush=True)
    pv_bo_lgb, pt_bo_lgb, lgb_bo, _ = fit_lgbm_v2(df_tr, df_val, df_te, feats_board_only, n_jobs=args.n_jobs)
    test_preds["5_lgbm_full_board_only"] = pt_bo_lgb
    test_metrics["5_lgbm_full_board_only"] = compute_metrics(y_te, pt_bo_lgb, base_ent)

    # 6. Full With-Time (all 162 clean features)
    feats_full = select_features()
    print(f"[Training] 6_lgbm_full_with_time ({len(feats_full)} feats)...", flush=True)
    pv_lgb, pt_lgb, lgb_full, _ = fit_lgbm_v2(df_tr, df_val, df_te, feats_full, n_jobs=args.n_jobs)
    test_preds["6_lgbm_full_with_time"] = pt_lgb
    test_metrics["6_lgbm_full_with_time"] = compute_metrics(y_te, pt_lgb, base_ent)

    use_gpu = torch.cuda.is_available()
    print(f"[Training] 7_catboost_full_with_time (GPU={use_gpu})...", flush=True)
    pv_cb, pt_cb, cb_full = fit_catboost_v2(df_tr, df_val, df_te, feats_full, use_gpu=use_gpu)
    test_preds["7_catboost_full_with_time"] = pt_cb
    test_metrics["7_catboost_full_with_time"] = compute_metrics(y_te, pt_cb, base_ent)

    print("[Training] 7b_catboost_full_board_only...", flush=True)
    pv_bo_cb, pt_bo_cb, cb_bo = fit_catboost_v2(df_tr, df_val, df_te, feats_board_only, use_gpu=use_gpu)

    print("[Training] 8_resmlp_full_with_time...", flush=True)
    pv_mlp, pt_mlp, mlp_full_art = fit_resmlp_v2(df_tr, df_val, df_te, feats_full)
    test_preds["8_resmlp_full_with_time"] = pt_mlp
    test_metrics["8_resmlp_full_with_time"] = compute_metrics(y_te, pt_mlp, base_ent)

    print("[Training] 8b_resmlp_full_board_only...", flush=True)
    pv_bo_mlp, pt_bo_mlp, mlp_bo_art = fit_resmlp_v2(df_tr, df_val, df_te, feats_board_only)

    # 9. Blended Super-GM Ensembles (LGBM + CatBoost + ResMLP)
    w_full, cal_blend_full = fit_blend_weights([pv_lgb, pv_cb, pv_mlp], y_val)
    pt_blend_full = apply_blend([pt_lgb, pt_cb, pt_mlp], w_full, cal_blend_full)
    test_preds["9_supergm_ensemble_with_time"] = pt_blend_full
    test_metrics["9_supergm_ensemble_with_time"] = compute_metrics(y_te, pt_blend_full, base_ent)

    w_bo, cal_blend_bo = fit_blend_weights([pv_bo_lgb, pv_bo_cb, pv_bo_mlp], y_val)
    pt_blend_bo = apply_blend([pt_bo_lgb, pt_bo_cb, pt_bo_mlp], w_bo, cal_blend_bo)
    test_preds["9b_supergm_ensemble_board_only"] = pt_blend_bo
    test_metrics["9b_supergm_ensemble_board_only"] = compute_metrics(y_te, pt_blend_bo, base_ent)

    print(f"\nBlend weights (LGBM / CatBoost / ResMLP) -> With Time: {np.round(w_full, 3)} | Board Only: {np.round(w_bo, 3)}")
    print("\n=== SUPER-GM V2 OUT-OF-SAMPLE TEST BENCHMARK (2026-09 & 2026-10) ===")
    hdr = f"{'Model':<32} {'LogLoss':>8} {'NormLL':>8} {'Brier':>8} {'Acc3':>6} {'DecWin':>7} {'DrawBias':>9} {'ECE':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in test_metrics.items():
        print(
            f"{name:<32} {m['logloss']:8.4f} {m['norm_logloss']:8.4f} {m['brier']:8.4f} "
            f"{m['acc3']*100:5.1f}% {m['dec_pick']*100:6.1f}% {m['draw_bias']:+9.4f} {m['ece']:7.4f}"
        )

    boots: dict[str, Any] = {}
    for bname in [
        "1_cal_sf_elo_tc", "2_raw_dsc150m", "3_raw_lc0",
        "4_lgbm_no_lc0_with_time", "5_lgbm_full_board_only",
        "6_lgbm_full_with_time", "7_catboost_full_with_time", "9b_supergm_ensemble_board_only",
    ]:
        boots[bname] = paired_game_bootstrap_ci(y_te, gids_te, pt_blend_full, test_preds[bname])

    min_elo = np.minimum(df_te["white_elo"], df_te["black_elo"])
    slices = {
        "All Test": np.ones(len(df_te), dtype=bool),
        "Classical OTB": (df_te["tc_category"] == "classical").to_numpy(),
        "Rapid + Blitz": (df_te["tc_category"] != "classical").to_numpy(),
        "2600+ GM": (min_elo >= 2600).to_numpy(),
        "2700+ Super-GM": (min_elo >= 2700).to_numpy(),
        "Time Trouble (either)": ((df_te["is_time_trouble_mover"] > 0.5) | (df_te["is_time_trouble_opp"] > 0.5)).to_numpy(),
        "Sharp / High Regret": ((df_te["expected_regret_mover"] >= 0.03) | (df_te["sf_gap_1_2"] >= 0.08)).to_numpy(),
        "Near-Equal SF (|cp|<=80)": (df_te["sf_cp_abs"] <= 80).to_numpy(),
        "Lc0 vs SF Disagreement (>=8%)": (df_te["lc0_sf_disagree_abs"] >= 0.08).to_numpy(),
    }
    slice_rep: dict[str, Any] = {}
    for sname, mask in slices.items():
        if mask.sum() < 10:
            continue
        m_sf = compute_metrics(y_te[mask], test_preds["1_cal_sf_elo_tc"][mask])["logloss"]
        m_dsc = compute_metrics(y_te[mask], test_preds["2_raw_dsc150m"][mask])["logloss"]
        m_nl = compute_metrics(y_te[mask], test_preds["4_lgbm_no_lc0_with_time"][mask])["logloss"]
        m_bo = compute_metrics(y_te[mask], pt_blend_bo[mask])["logloss"]
        m_sg = compute_metrics(y_te[mask], pt_blend_full[mask])["logloss"]
        slice_rep[sname] = {"n": int(mask.sum()), "cal_sf": m_sf, "dsc150": m_dsc, "no_lc0": m_nl, "board_only": m_bo, "supergm": m_sg, "delta_sf": m_sg - m_sf}

    exp_h = pt_blend_full[:, 2] + 0.5 * pt_blend_full[:, 1]
    true_s = y_te * 0.5
    edges = [0.0, 0.15, 0.30, 0.42, 0.50, 0.58, 0.70, 0.85, 1.01]
    cal_rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (exp_h >= a) & (exp_h < b)
        if not m.any():
            continue
        cal_rows.append({
            "bin": f"[{int(a*100)}%, {int(min(b,1)*100)}%)",
            "n": int(m.sum()),
            "pred_exp": float(exp_h[m].mean()),
            "actual_exp": float(true_s[m].mean()),
            "pred_draw": float(pt_blend_full[m, 1].mean()),
            "actual_draw": float((y_te[m] == 1).mean()),
        })

    gains = np.zeros(len(feats_full), dtype=np.float64)
    for b in lgb_full:
        gains += b.feature_importance(importance_type="gain") / len(lgb_full)
    imp_df = pd.DataFrame({"feature": feats_full, "gain": gains}).sort_values("gain", ascending=False)
    tot = gains.sum()

    groups = {
        "DSC-150M Prior + Disagreement": set(DSC_PURE) | set(DSC_SF_INTER),
        "Leela Chess Zero (Lc0) + Disagreement": set(LC0_PURE) | set(LC0_SF_INTER) | set(LC0_DSC_INTER) | set(THREE_ENGINE_INTER) | set(CLOCK_LC0_INTER),
        "Stockfish 19 Base WDL/CP": set(BASE_SF),
        "SF Multi-Depth + MultiPV Sharpness": set(SF_SHARPNESS),
        "Human Policy Regret + 2-Ply Refutation": set(HUMAN_REGRET_CORE) | set(HUMAN_REGRET_SHARP_INTER) | set(CLOCK_REGRET_INTER),
        "Strictly Causal Clocks + Move-40": set(CLOCK_PURE) | set(CLOCK_SF_BASE_INTER) | set(CLOCK_SF_SHARP_INTER),
        "Elo + Board/Endgame + TC": set(ELO_MOVE_TC) | set(BOARD_STRUCT),
    }
    group_shares = {gname: float(imp_df[imp_df["feature"].isin(gcols)]["gain"].sum() / tot) for gname, gcols in groups.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cb_full.save_model(str(args.out_dir / "catboost_full.cbm"))
    cb_bo.save_model(str(args.out_dir / "catboost_board_only.cbm"))
    joblib.dump(
        {
            "version": "v2_supergm_full",
            "dsc_model_id": "dsc-150m",
            "lc0_net": "t3-512x15x16h-distill2",
            "feature_cols_full": feats_full,
            "feature_cols_board_only": feats_board_only,
            "lgb_full_str": [b.model_to_string() for b in lgb_full],
            "lgb_bo_str": [b.model_to_string() for b in lgb_bo],
            "mlp_full": mlp_full_art,
            "mlp_bo": mlp_bo_art,
            "blend_weights_full": w_full.tolist(),
            "cal_full_temp": cal_blend_full.temp,
            "cal_full_bias": cal_blend_full.bias.tolist(),
            "blend_weights_bo": w_bo.tolist(),
            "cal_bo_temp": cal_blend_bo.temp,
            "cal_bo_bias": cal_blend_bo.bias.tolist(),
        },
        args.out_dir / "supergm_v2_full_bundle.joblib",
    )

    joblib.dump(
        {
            "version": "v2_supergm_nolc0_cpu",
            "dsc_model_id": "dsc-150m",
            "feature_cols": feats_no_lc0,
            "boosters_str": [b.model_to_string() for b in lgb_nl],
            "calibrator_temp": cal_nl.temp,
            "calibrator_bias": cal_nl.bias.tolist(),
            "no_clock_feature_cols": feats_no_lc0_nc,
            "no_clock_boosters_str": [b.model_to_string() for b in lgb_nl_nc],
            "no_clock_calibrator_temp": cal_nl_nc.temp,
            "no_clock_calibrator_bias": cal_nl_nc.bias.tolist(),
            "sf_config": {"deep_nodes": 250000, "cand_nodes": 60000, "multipv": 5},
        },
        args.out_dir / "supergm_v2_cpu_bundle.joblib",
    )

    report = {
        "n_train": int(len(df_tr)),
        "n_val": int(len(df_val)),
        "n_test": int(len(df_te)),
        "n_features_full": int(len(feats_full)),
        "n_features_board_only": int(len(feats_board_only)),
        "n_features_cpu_nolc0": int(len(feats_no_lc0)),
        "test_metrics": test_metrics,
        "bootstrap_vs_supergm": boots,
        "slices": slice_rep,
        "calibration_table": cal_rows,
        "blend_weights": {"with_time": w_full.tolist(), "board_only": w_bo.tolist()},
        "group_gain_shares": group_shares,
        "top_features": imp_df.head(30).to_dict(orient="records"),
    }
    (args.out_dir / "eval_report_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved all v2 Super-GM artifacts to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
