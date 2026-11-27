"""Train, calibrate, and benchmark the Human Chess Eval Bar ablation ladder."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Labels: 0 = Black win, 1 = Draw, 2 = White win
EPS = 1e-6

BASE_SF = [
    "sf_w_white",
    "sf_d_white",
    "sf_l_white",
    "sf_cp_white",
    "sf_cp_abs",
    "sf_exp_white",
    "sf_exp_mover",
    "is_white_to_move",
]

ELO_BOARD_TC = [
    "white_elo",
    "black_elo",
    "avg_elo",
    "elo_diff_white",
    "elo_mover",
    "elo_opp",
    "elo_diff_mover",
    "ply",
    "fullmove",
    "tc_is_classical",
    "tc_is_rapid",
    "tc_is_blitz",
    "mat_white",
    "mat_black",
    "mat_diff_white",
    "mat_diff_mover",
    "mat_imbalance_abs",
    "non_pawn_mat",
    "game_phase",
    "pawn_total",
    "pawn_diff_white",
    "piece_count_total",
    "queenless",
    "opp_color_bishops",
    "pure_opp_bishops",
    "rook_endgame",
    "in_check",
    "legal_move_count",
    "halfmove_clock",
    "has_castling_white",
    "has_castling_black",
    "is_repetition_2",
    "sf_adv_x_elo_diff",
]

SF_SHARPNESS = [
    "sf_d5_w_white",
    "sf_d5_d_white",
    "sf_d5_l_white",
    "sf_d5_cp_white",
    "sf_d5_exp_white",
    "sf_deep_depth",
    "sf_depth_gap_exp_mover",
    "sf_depth_gap_exp_white",
    "sf_depth_gap_abs",
    "sf_d5_agrees_best",
    "sf_gap_1_2",
    "sf_gap_1_3",
    "sf_gap_1_5",
    "sf_num_good_02",
    "sf_num_good_05",
    "sf_is_only_move",
    "signed_only_move_white",
    "sf_draw_x_queenless",
    "sf_draw_x_opp_bishops",
]

DSC_FEATURES = [
    "dsc_w_white",
    "dsc_d_white",
    "dsc_l_white",
    "dsc_exp_white",
    "dsc_exp_mover",
    "dsc_entropy",
    "dsc_eff_moves",
    "dsc_top1_p",
    "dsc_top2_p",
    "dsc_top3_p",
    "dsc_top1_minus_top2",
    "dsc_top5_mass",
    "dsc_sf_disagree_white",
    "dsc_sf_disagree_abs",
    "dsc_d_minus_sf_d",
]

HUMAN_REGRET = [
    "human_covered_mass",
    "human_ev_w_white",
    "human_ev_d_white",
    "human_ev_l_white",
    "human_ev_exp_white",
    "human_ev_exp_mover",
    "human_ev_std",
    "expected_regret_mover",
    "signed_regret_white",
    "human_ev_minus_sf_exp_white",
    "p_human_finds_best",
    "p_human_good_02",
    "p_human_good_05",
    "p_human_blunder_05",
    "p_human_blunder_08",
    "p_human_blunder_15",
    "signed_blunder08_white",
    "human_worst_likely_drop",
    "hidden_only_move_score",
    "signed_hidden_only_move_white",
    "regret_x_inv_elo_white",
    "regret_x_blitz",
]

CLOCK_FEATURES = [
    "tc_initial_s",
    "tc_increment_s",
    "tc_has_move40",
    "clk_white_s",
    "clk_black_s",
    "clk_mover_s",
    "clk_opp_s",
    "log_clk_white",
    "log_clk_black",
    "log_clk_mover",
    "log_clk_opp",
    "clk_diff_white_s",
    "clk_diff_mover_s",
    "clk_ratio_log_white",
    "clk_ratio_log_mover",
    "clk_frac_white",
    "clk_frac_black",
    "think_prev_white_s",
    "think_prev_black_s",
    "log_think_mover",
    "log_think_opp",
    "moves_to_40",
    "log_eff_spm_mover",
    "log_eff_spm_opp",
    "eff_spm_ratio_log_white",
    "is_time_trouble_white",
    "is_time_trouble_black",
    "is_time_trouble_mover",
    "is_time_trouble_opp",
    "sf_adv_x_clk_ratio",
    "only_move_x_tt_white",
]

CLOCK_REGRET_INTER = [
    "regret_x_tt_white",
    "regret_x_inv_logclk_white",
]


def clip_and_norm(probs: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(probs, eps, 1.0 - eps)
    return p / p.sum(axis=1, keepdims=True)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, base_entropy: float | None = None) -> dict[str, float]:
    """Compute WDL log-loss, normalized log-loss, Brier, expected-score MSE/MAE, and calibration."""
    p = clip_and_norm(probs, eps=1e-5)
    n = len(y_true)
    ll_per = -np.log(p[np.arange(n), y_true])
    ll = float(ll_per.mean())

    # Multiclass Brier score (sum of squared errors across 3 classes)
    y_oh = np.eye(3)[y_true]
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))

    # Expected score: P(White win) + 0.5 * P(Draw), where class 2=W, 1=D, 0=B
    pred_score = p[:, 2] + 0.5 * p[:, 1]
    true_score = y_true * 0.5
    score_mse = float(np.mean((pred_score - true_score) ** 2))
    score_mae = float(np.mean(np.abs(pred_score - true_score)))

    # Draw calibration bias
    draw_pred = float(p[:, 1].mean())
    draw_true = float((y_true == 1).mean())
    draw_bias = draw_pred - draw_true

    # Expected-score ECE (10 equal-width bins)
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
        "score_mse": score_mse,
        "score_mae": score_mae,
        "draw_pred": draw_pred,
        "draw_true": draw_true,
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
    """Paired cluster bootstrap CI for logloss(A) - logloss(B) clustered by game_id.
    Negative delta means model A is BETTER (lower log-loss) than model B.
    """
    pa = clip_and_norm(probs_a, eps=1e-5)
    pb = clip_and_norm(probs_b, eps=1e-5)
    idx = np.arange(len(y_true))
    diff_per_row = (-np.log(pa[idx, y_true])) - (-np.log(pb[idx, y_true]))

    # Aggregate sum and count per game
    df_tmp = pd.DataFrame({"gid": game_ids, "diff": diff_per_row})
    grp = df_tmp.groupby("gid")["diff"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy()
    cnts = grp["count"].to_numpy()
    n_games = len(sums)

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = rng.integers(0, n_games, size=n_games)
        boot_deltas[b] = sums[sample].sum() / cnts[sample].sum()

    point = float(diff_per_row.mean())
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    p_better = float(np.mean(boot_deltas < 0.0))
    return {"delta": point, "ci_lo": float(lo), "ci_hi": float(hi), "p_a_better": p_better}


class TemperatureCalibrator:
    """Fits temperature T and 3-class additive logit bias b on validation set to minimize log-loss."""

    def __init__(self) -> None:
        self.temp: float = 1.0
        self.bias: np.ndarray = np.zeros(3, dtype=np.float64)

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray) -> "TemperatureCalibrator":
        logits = np.log(clip_and_norm(probs_val, eps=1e-5))

        def loss_fn(params: np.ndarray) -> float:
            log_t = params[0]
            b = np.array([params[1], params[2], 0.0])  # fix class 2 bias=0 for identifiability
            t = math.exp(log_t)
            scaled = logits / t + b[None, :]
            p = softmax(scaled, axis=1)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_val)), y_val], 1e-7, 1.0))))

        res = minimize(loss_fn, x0=np.zeros(3), method="BFGS")
        self.temp = float(math.exp(res.x[0]))
        self.bias = np.array([res.x[1], res.x[2], 0.0], dtype=np.float64)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logits = np.log(clip_and_norm(probs, eps=1e-5))
        return softmax(logits / self.temp + self.bias[None, :], axis=1)


def fit_logistic_baseline(
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    prob_cols: list[str],
    extra_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Calibrated multinomial logistic regression on log-probs + context features."""
    def _make_x(df: pd.DataFrame) -> np.ndarray:
        p = clip_and_norm(df[prob_cols].to_numpy(dtype=np.float64), eps=1e-4)
        log_p = np.log(p)
        ext = df[extra_cols].to_numpy(dtype=np.float64)
        return np.hstack([log_p, ext])

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(_make_x(df_tr))
    x_val = scaler.transform(_make_x(df_val))
    x_te = scaler.transform(_make_x(df_te))

    clf = LogisticRegression(C=0.5, max_iter=1000)
    clf.fit(x_tr, df_tr["label"].to_numpy())
    return clf.predict_proba(x_val), clf.predict_proba(x_te), (scaler, clf)


def fit_lgbm_ensemble(
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    feature_cols: list[str],
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
) -> tuple[np.ndarray, np.ndarray, list[lgb.Booster], TemperatureCalibrator]:
    """Train a 5-seed regularized LightGBM multiclass ensemble with early stopping + calibration."""
    x_tr = df_tr[feature_cols].to_numpy(dtype=np.float32)
    y_tr = df_tr["label"].to_numpy(dtype=np.int32)
    x_val = df_val[feature_cols].to_numpy(dtype=np.float32)
    y_val = df_val["label"].to_numpy(dtype=np.int32)
    x_te = df_te[feature_cols].to_numpy(dtype=np.float32)

    val_preds = np.zeros((len(df_val), 3), dtype=np.float64)
    te_preds = np.zeros((len(df_te), 3), dtype=np.float64)
    boosters: list[lgb.Booster] = []

    for seed in seeds:
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.025,
            "num_leaves": 23,
            "max_depth": 6,
            "min_child_samples": 45,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "seed": seed,
            "feature_fraction_seed": seed + 7,
            "bagging_seed": seed + 13,
            "verbose": -1,
            "n_jobs": 4,
        }
        dtr = lgb.Dataset(x_tr, label=y_tr, feature_name=feature_cols)
        dval = lgb.Dataset(x_val, label=y_val, feature_name=feature_cols, reference=dtr)
        booster = lgb.train(
            params,
            dtr,
            num_boost_round=1500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
        )
        val_preds += booster.predict(x_val, num_iteration=booster.best_iteration) / len(seeds)
        te_preds += booster.predict(x_te, num_iteration=booster.best_iteration) / len(seeds)
        boosters.append(booster)

    cal = TemperatureCalibrator().fit(val_preds, y_val)
    return cal.transform(val_preds), cal.transform(te_preds), boosters, cal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/home/pmux/human-eval-bar/data/full_features.parquet"))
    parser.add_argument("--artifacts", type=Path, default=Path("/home/pmux/human-eval-bar/artifacts"))
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    print(f"Loaded {len(df)} positions ({df['game_id'].nunique()} games), {df.shape[1]} columns.")
    assert df["label"].isin([0, 1, 2]).all()

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)

    y_te = df_te["label"].to_numpy()
    gids_te = df_te["game_id"].to_numpy()

    # Empirical prior entropy on test set (for normalized log-loss)
    counts = np.bincount(y_te, minlength=3) / len(y_te)
    base_entropy = float(-np.sum(counts * np.log(np.clip(counts, 1e-12, 1.0))))
    print(f"Split sizes -> train: {len(df_tr)} ({df_tr['game_id'].nunique()}g), val: {len(df_val)} ({df_val['game_id'].nunique()}g), test: {len(df_te)} ({df_te['game_id'].nunique()}g)")
    print(f"Test class dist (B/D/W): {counts[0]:.3f} / {counts[1]:.3f} / {counts[2]:.3f} | Prior entropy: {base_entropy:.4f}\n")

    test_preds: dict[str, np.ndarray] = {}
    val_metrics: dict[str, dict[str, float]] = {}
    test_metrics: dict[str, dict[str, float]] = {}

    # Order of columns matching labels [0=Black win, 1=Draw, 2=White win]
    sf_prob_cols = ["sf_l_white", "sf_d_white", "sf_w_white"]
    dsc_prob_cols = ["dsc_l_white", "dsc_d_white", "dsc_w_white"]
    ctx_cols = ["elo_diff_white", "avg_elo", "game_phase", "tc_is_classical", "tc_is_rapid", "tc_is_blitz", "is_white_to_move"]

    # 0. Raw Stockfish 19 WDL
    p_sf_raw_val = df_val[sf_prob_cols].to_numpy(dtype=np.float64)
    p_sf_raw_te = df_te[sf_prob_cols].to_numpy(dtype=np.float64)
    test_preds["0_raw_sf19"] = p_sf_raw_te
    val_metrics["0_raw_sf19"] = compute_metrics(df_val["label"].to_numpy(), p_sf_raw_val, base_entropy)
    test_metrics["0_raw_sf19"] = compute_metrics(y_te, p_sf_raw_te, base_entropy)

    # 1. Calibrated SF + Elo + TC (Logistic)
    p_sf_cal_val, p_sf_cal_te, _ = fit_logistic_baseline(df_tr, df_val, df_te, sf_prob_cols, ctx_cols)
    test_preds["1_cal_sf_elo_tc"] = p_sf_cal_te
    val_metrics["1_cal_sf_elo_tc"] = compute_metrics(df_val["label"].to_numpy(), p_sf_cal_val, base_entropy)
    test_metrics["1_cal_sf_elo_tc"] = compute_metrics(y_te, p_sf_cal_te, base_entropy)

    # 2. Raw DSC-23M WDL
    p_dsc_raw_val = df_val[dsc_prob_cols].to_numpy(dtype=np.float64)
    p_dsc_raw_te = df_te[dsc_prob_cols].to_numpy(dtype=np.float64)
    test_preds["2_raw_dsc23m"] = p_dsc_raw_te
    val_metrics["2_raw_dsc23m"] = compute_metrics(df_val["label"].to_numpy(), p_dsc_raw_val, base_entropy)
    test_metrics["2_raw_dsc23m"] = compute_metrics(y_te, p_dsc_raw_te, base_entropy)

    # 3. Calibrated DSC-23M + Elo + TC (Logistic)
    p_dsc_cal_val, p_dsc_cal_te, _ = fit_logistic_baseline(df_tr, df_val, df_te, dsc_prob_cols, ctx_cols)
    test_preds["3_cal_dsc_elo_tc"] = p_dsc_cal_te
    val_metrics["3_cal_dsc_elo_tc"] = compute_metrics(df_val["label"].to_numpy(), p_dsc_cal_val, base_entropy)
    test_metrics["3_cal_dsc_elo_tc"] = compute_metrics(y_te, p_dsc_cal_te, base_entropy)

    # 4. LGBM: Stockfish (WDL + MultiPV + Depth) + Elo + Board
    feats_sf_only = BASE_SF + ELO_BOARD_TC + SF_SHARPNESS
    pv, pt, _, _ = fit_lgbm_ensemble(df_tr, df_val, df_te, feats_sf_only)
    test_preds["4_lgbm_sf_only"] = pt
    val_metrics["4_lgbm_sf_only"] = compute_metrics(df_val["label"].to_numpy(), pv, base_entropy)
    test_metrics["4_lgbm_sf_only"] = compute_metrics(y_te, pt, base_entropy)

    # 5. LGBM: Stockfish + Clocks (no DSC)
    feats_sf_clocks = feats_sf_only + CLOCK_FEATURES
    pv, pt, _, _ = fit_lgbm_ensemble(df_tr, df_val, df_te, feats_sf_clocks)
    test_preds["5_lgbm_sf_clocks"] = pt
    val_metrics["5_lgbm_sf_clocks"] = compute_metrics(df_val["label"].to_numpy(), pv, base_entropy)
    test_metrics["5_lgbm_sf_clocks"] = compute_metrics(y_te, pt, base_entropy)

    # 6. LGBM: Stockfish + DSC + Human Regret (no Clocks)
    feats_sf_dsc = feats_sf_only + DSC_FEATURES + HUMAN_REGRET
    pv_nc, pt_nc, boosters_nc, cal_nc = fit_lgbm_ensemble(df_tr, df_val, df_te, feats_sf_dsc)
    test_preds["6_lgbm_sf_dsc_regret"] = pt_nc
    val_metrics["6_lgbm_sf_dsc_regret"] = compute_metrics(df_val["label"].to_numpy(), pv_nc, base_entropy)
    test_metrics["6_lgbm_sf_dsc_regret"] = compute_metrics(y_te, pt_nc, base_entropy)

    # 7. LGBM: FULL HYBRID (Stockfish + DSC + Human Regret + Clocks + Interactions)
    feats_full = feats_sf_only + DSC_FEATURES + HUMAN_REGRET + CLOCK_FEATURES + CLOCK_REGRET_INTER
    pv_full, pt_full, boosters_full, cal_full = fit_lgbm_ensemble(df_tr, df_val, df_te, feats_full)
    test_preds["7_full_hybrid"] = pt_full
    val_metrics["7_full_hybrid"] = compute_metrics(df_val["label"].to_numpy(), pv_full, base_entropy)
    test_metrics["7_full_hybrid"] = compute_metrics(y_te, pt_full, base_entropy)

    # Print main ablation table
    print("=== OUT-OF-SAMPLE TEST BENCHMARK (2026-09 & 2026-10 Broadcasts) ===")
    header = f"{'Model':<26} {'LogLoss':>8} {'NormLL':>8} {'Brier':>8} {'ScoreMAE':>9} {'DrawBias':>9} {'ECE':>7}"
    print(header)
    print("-" * len(header))
    for name, m in test_metrics.items():
        print(
            f"{name:<26} {m['logloss']:8.4f} {m['norm_logloss']:8.4f} {m['brier']:8.4f} "
            f"{m['score_mae']:9.4f} {m['draw_bias']:+9.4f} {m['ece']:7.4f}"
        )

    # Paired game-clustered bootstrap CIs vs baselines
    print("\n=== PAIRED GAME-CLUSTERED BOOTSTRAP 95% CI (Full Hybrid minus Baseline; <0 = Hybrid Better) ===")
    boot_results: dict[str, dict[str, float]] = {}
    for base_name in ["0_raw_sf19", "1_cal_sf_elo_tc", "2_raw_dsc23m", "3_cal_dsc_elo_tc", "4_lgbm_sf_only", "5_lgbm_sf_clocks", "6_lgbm_sf_dsc_regret"]:
        ci = paired_game_bootstrap_ci(y_te, gids_te, test_preds["7_full_hybrid"], test_preds[base_name])
        boot_results[base_name] = ci
        sig = "*" if ci["ci_hi"] < 0 else " "
        print(f"vs {base_name:<22}: delta={ci['delta']:+.4f}  95% CI [{ci['ci_lo']:+.4f}, {ci['ci_hi']:+.4f}]  P(better)={ci['p_a_better']:.3f} {sig}")

    # Sliced test performance
    print("\n=== SLICED TEST LOG-LOSS (Cal SF+Elo vs Raw DSC-23M vs Full Hybrid) ===")
    min_elo_te = np.minimum(df_te["white_elo"], df_te["black_elo"])
    slices = {
        "All Test": np.ones(len(df_te), dtype=bool),
        "Classical OTB": (df_te["tc_category"] == "classical").to_numpy(),
        "Rapid + Blitz": (df_te["tc_category"] != "classical").to_numpy(),
        "2600+ GM": (min_elo_te >= 2600).to_numpy(),
        "2700+ Super-GM": (min_elo_te >= 2700).to_numpy(),
        "Time Trouble (either)": ((df_te["is_time_trouble_mover"] > 0.5) | (df_te["is_time_trouble_opp"] > 0.5)).to_numpy(),
        "Sharp / High Regret": ((df_te["expected_regret_mover"] >= 0.03) | (df_te["sf_gap_1_2"] >= 0.08)).to_numpy(),
        "Near-Equal SF (|cp|<=80)": (df_te["sf_cp_abs"] <= 80).to_numpy(),
        "Winning/Losing (|cp|>=150)": (df_te["sf_cp_abs"] >= 150).to_numpy(),
    }
    slice_report: dict[str, Any] = {}
    print(f"{'Slice':<28} {'N':>5} {'CalSF':>8} {'DSC23M':>8} {'SF+Clk':>8} {'SF+DSC':>8} {'Hybrid':>8} {'Hyb-CalSF':>10}")
    print("-" * 92)
    for sname, mask in slices.items():
        if mask.sum() < 10:
            continue
        m_csf = compute_metrics(y_te[mask], test_preds["1_cal_sf_elo_tc"][mask])["logloss"]
        m_dsc = compute_metrics(y_te[mask], test_preds["2_raw_dsc23m"][mask])["logloss"]
        m_clk = compute_metrics(y_te[mask], test_preds["5_lgbm_sf_clocks"][mask])["logloss"]
        m_sfd = compute_metrics(y_te[mask], test_preds["6_lgbm_sf_dsc_regret"][mask])["logloss"]
        m_hyb = compute_metrics(y_te[mask], test_preds["7_full_hybrid"][mask])["logloss"]
        slice_report[sname] = {
            "n": int(mask.sum()),
            "cal_sf": m_csf,
            "raw_dsc": m_dsc,
            "sf_clocks": m_clk,
            "sf_dsc": m_sfd,
            "full_hybrid": m_hyb,
            "delta_vs_cal_sf": m_hyb - m_csf,
        }
        print(
            f"{sname:<28} {int(mask.sum()):5d} {m_csf:8.4f} {m_dsc:8.4f} {m_clk:8.4f} {m_sfd:8.4f} {m_hyb:8.4f} {m_hyb - m_csf:+10.4f}"
        )

    # Top feature importances (gain) averaged over 5-seed ensemble
    gains = np.zeros(len(feats_full), dtype=np.float64)
    for b in boosters_full:
        gains += b.feature_importance(importance_type="gain") / len(boosters_full)
    imp_df = pd.DataFrame({"feature": feats_full, "gain": gains}).sort_values("gain", ascending=False)
    print("\n=== TOP 20 FEATURES BY GAIN (Full Hybrid) ===")
    total_gain = gains.sum()
    for row in imp_df.head(20).itertuples(index=False):
        print(f"  {row.feature:<32} {row.gain:10.1f}  ({100.0 * row.gain / total_gain:5.2f}%)")

    # Feature group gain share
    groups = {
        "Stockfish Base WDL/CP": set(BASE_SF),
        "SF MultiPV + Depth Sharpness": set(SF_SHARPNESS),
        "DSC-23M Prior + Disagreement": set(DSC_FEATURES),
        "Human Policy Regret": set(HUMAN_REGRET),
        "Clocks + Move-40 + Clock*Regret": set(CLOCK_FEATURES) | set(CLOCK_REGRET_INTER),
        "Elo + Board/Endgame + TC": set(ELO_BOARD_TC),
    }
    print("\n=== GAIN SHARE BY FEATURE GROUP ===")
    group_shares: dict[str, float] = {}
    for gname, gcols in groups.items():
        share = float(imp_df[imp_df["feature"].isin(gcols)]["gain"].sum() / total_gain)
        group_shares[gname] = share
        print(f"  {gname:<34} {100.0 * share:5.2f}%")

    # Save model bundle & report
    args.artifacts.mkdir(parents=True, exist_ok=True)
    bundle = {
        "feature_cols": feats_full,
        "boosters_str": [b.model_to_string() for b in boosters_full],
        "calibrator_temp": cal_full.temp,
        "calibrator_bias": cal_full.bias.tolist(),
        "no_clock_feature_cols": feats_sf_dsc,
        "no_clock_boosters_str": [b.model_to_string() for b in boosters_nc],
        "no_clock_calibrator_temp": cal_nc.temp,
        "no_clock_calibrator_bias": cal_nc.bias.tolist(),
        "dsc_model_id": "dsc-23m",
        "sf_config": {"shallow_depth": 5, "deep_nodes": 40000, "cand_nodes": 12000, "multipv": 5},
    }
    joblib.dump(bundle, args.artifacts / "human_eval_model.joblib")

    report = {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "bootstrap_vs_full_hybrid": boot_results,
        "slices": slice_report,
        "top_features": imp_df.head(30).to_dict(orient="records"),
        "group_gain_shares": group_shares,
        "calibrator": {"temp": cal_full.temp, "bias": cal_full.bias.tolist()},
    }
    with open(args.artifacts / "eval_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"\nSaved model bundle to {args.artifacts / 'human_eval_model.joblib'}")
    print(f"Saved evaluation report to {args.artifacts / 'eval_report.json'}")


if __name__ == "__main__":
    main()
