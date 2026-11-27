"""Controlled same-learner ablations with strict zero-leakage assertions, event/player CIs, phase slices, and tail calibration."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier

from train_v2 import (
    TabularResMLP,
    TemperatureCalibrator,
    apply_blend,
    clip_and_norm,
    compute_metrics,
    fit_lgbm_v2,
    fit_logistic_baseline,
    select_features,
)

# Tail-resolved 11-bin edges for per-class reliability curves
TAIL_EDGES = [0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0001]


def normalize_event_cluster(event: str, month: str) -> str:
    """Group games into conservative tournament-level clusters (stripping per-round/board/player suffixes)."""
    s = (event or "").strip()
    if not s:
        return f"{month}:unknown"
    if ":" in s:
        left, _ = s.split(":", 1)
        if re.search(r"\b(round|board|game|match|semifinal|quarterfinal|final)\b", left, re.I):
            if "|" in left:
                s = left.split("|")[0].strip()
            else:
                s = f"{month}:generic_round_stream"
        else:
            s = left.strip()
    s = re.sub(r"\b(round|rd|r)\s*\d+\b", "", s, flags=re.I)
    s = re.sub(r"\b(group|pool|board|table)\s*[a-z0-9]+\b", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return f"{month}:{s[:48]}" if s else f"{month}:unknown"


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    clusters: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired cluster bootstrap CI for logloss(A) - logloss(B) (<0 means A is better)."""
    pa = clip_and_norm(probs_a, eps=1e-5)
    pb = clip_and_norm(probs_b, eps=1e-5)
    idx = np.arange(len(y_true))
    diff = (-np.log(pa[idx, y_true])) - (-np.log(pb[idx, y_true]))
    grp = pd.DataFrame({"c": clusters, "diff": diff}).groupby("c")["diff"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy()
    cnts = grp["count"].to_numpy()
    nc = len(sums)
    if nc < 2:
        pt = float(diff.mean())
        return {"delta": pt, "ci_lo": pt, "ci_hi": pt, "p_a_better": float(pt < 0), "n_clusters": int(nc)}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s = rng.integers(0, nc, size=nc)
        boots[b] = sums[s].sum() / cnts[s].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_a_better": float(np.mean(boots < 0.0)),
        "n_clusters": int(nc),
    }


def player_cluster_bootstrap_ci(
    y_true: np.ndarray,
    whites: np.ndarray,
    blacks: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 123,
) -> dict[str, float]:
    """Conservative player-level bootstrap: resamples unique players and averages their games' diffs."""
    pa = clip_and_norm(probs_a, eps=1e-5)
    pb = clip_and_norm(probs_b, eps=1e-5)
    idx = np.arange(len(y_true))
    diff = (-np.log(pa[idx, y_true])) - (-np.log(pb[idx, y_true]))
    df_p = pd.DataFrame({
        "player": np.concatenate([whites, blacks]),
        "diff": np.concatenate([diff, diff]),
    })
    grp = df_p.groupby("player")["diff"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy()
    cnts = grp["count"].to_numpy()
    np_u = len(sums)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s = rng.integers(0, np_u, size=np_u)
        boots[b] = sums[s].sum() / cnts[s].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_a_better": float(np.mean(boots < 0.0)),
        "n_players": int(np_u),
    }


def compute_per_class_calibration(y_true: np.ndarray, probs: np.ndarray, edges: list[float] = TAIL_EDGES) -> dict[str, Any]:
    """Compute explicit sample-weighted ECE and tail-resolved reliability bins for each class (W, D, B) + expected score."""
    p = clip_and_norm(probs, eps=1e-5)
    n = len(y_true)
    class_map = [("white_win", 2), ("draw", 1), ("black_win", 0)]
    out: dict[str, Any] = {"n": int(n), "bin_edges": edges[:-1] + [1.0], "classes": {}}

    for cname, cidx in class_map:
        pc = p[:, cidx]
        yc = (y_true == cidx).astype(np.float64)
        ece = 0.0
        max_err = 0.0
        bins_data = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (pc >= a) & (pc < b)
            cnt = int(m.sum())
            if cnt > 0:
                pm = float(pc[m].mean())
                ym = float(yc[m].mean())
                err = abs(pm - ym)
                ece += (cnt / n) * err
                if cnt >= 25:
                    max_err = max(max_err, err)
                bins_data.append({
                    "bin": f"[{int(round(a*100))}%, {int(round(min(b,1.0)*100))}%)",
                    "lo": float(a),
                    "hi": float(min(b, 1.0)),
                    "n": cnt,
                    "pred": round(pm, 4),
                    "actual": round(ym, 4),
                    "bias": round(pm - ym, 4),
                })
        tail_m = (pc < 0.15) | (pc >= 0.85)
        tail_ece = 0.0
        if tail_m.any():
            nt = int(tail_m.sum())
            for bd in bins_data:
                if bd["hi"] <= 0.151 or bd["lo"] >= 0.849:
                    tail_ece += (bd["n"] / nt) * abs(bd["pred"] - bd["actual"])
        out["classes"][cname] = {
            "ece": round(float(ece), 5),
            "tail_ece": round(float(tail_ece), 5),
            "max_bin_err_n25": round(float(max_err), 4),
            "mean_pred": round(float(pc.mean()), 4),
            "mean_actual": round(float(yc.mean()), 4),
            "bias": round(float(pc.mean() - yc.mean()), 4),
            "bins": bins_data,
        }

    exp_s = p[:, 2] + 0.5 * p[:, 1]
    true_s = y_true * 0.5
    ece_10 = 0.0
    for a, b in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        m = (exp_s >= a) & (exp_s < b if b < 1.0 else exp_s <= 1.0)
        if m.any():
            ece_10 += (m.sum() / n) * abs(exp_s[m].mean() - true_s[m].mean())
    out["expected_score_ece_10bin"] = round(float(ece_10), 5)
    out["macro_class_ece"] = round(
        float(np.mean([out["classes"][c]["ece"] for c in ("white_win", "draw", "black_win")])), 5
    )
    return out


def predict_frozen_supergm(df: pd.DataFrame, models_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Run our 100% FROZEN HumanFish Full (With Time) & Board-Only ensembles on a feature DataFrame."""
    bundle = joblib.load(models_dir / "supergm_v2_full_bundle.joblib")
    cb_full = CatBoostClassifier()
    cb_full.load_model(str(models_dir / "catboost_full.cbm"))
    cb_bo = CatBoostClassifier()
    cb_bo.load_model(str(models_dir / "catboost_board_only.cbm"))

    def _run_one(cols, lgb_strs, cb, mlp_art, w_list, t_val, b_list):
        x = df[cols].to_numpy(dtype=np.float32)
        lgbs = [lgb.Booster(model_str=s) for s in lgb_strs]
        p_lgb = sum(b.predict(x) for b in lgbs) / len(lgbs)
        p_cb = cb.predict_proba(x)
        m = TabularResMLP(mlp_art["in_dim"], hidden=256, n_blocks=3, dropout=0.18)
        m.load_state_dict(mlp_art["state_dict"])
        m.eval()
        xm = np.clip(mlp_art["scaler"].transform(x), -10.0, 10.0).astype(np.float32)
        with torch.inference_mode():
            p_mlp = torch.softmax(m(torch.from_numpy(xm)), dim=1).numpy()
        cal = TemperatureCalibrator()
        cal.temp = float(t_val)
        cal.bias = np.array(b_list, dtype=np.float64)
        return apply_blend([p_lgb, p_cb, p_mlp], np.array(w_list, dtype=np.float64), cal)

    p_full = _run_one(
        bundle["feature_cols_full"], bundle["lgb_full_str"], cb_full,
        bundle["mlp_full"], bundle["blend_weights_full"], bundle["cal_full_temp"], bundle["cal_full_bias"]
    )
    p_bo = _run_one(
        bundle["feature_cols_board_only"], bundle["lgb_bo_str"], cb_bo,
        bundle["mlp_bo"], bundle["blend_weights_bo"], bundle["cal_bo_temp"], bundle["cal_bo_bias"]
    )
    return p_full, p_bo


def build_slices(df: pd.DataFrame) -> dict[str, np.ndarray]:
    min_elo = np.minimum(df["white_elo"].to_numpy(), df["black_elo"].to_numpy())
    fm = df["fullmove"].to_numpy()
    ph = df["game_phase"].to_numpy()
    cp_abs = df["sf_cp_abs"].to_numpy()
    tt = ((df["is_time_trouble_mover"] > 0.5) | (df["is_time_trouble_opp"] > 0.5)).to_numpy()
    return {
        "All Positions": np.ones(len(df), dtype=bool),
        "Classical OTB": (df["tc_category"] == "classical").to_numpy(),
        "Rapid + Blitz": (df["tc_category"] != "classical").to_numpy(),
        "Opening (Moves 7-15)": (fm <= 15),
        "Early Middlegame (16-25)": (fm >= 16) & (fm <= 25),
        "Late Middlegame (26-40)": (fm >= 26) & (fm <= 40),
        "Endgame (Moves 41+)": (fm >= 41),
        "Full Board (phase >= 18)": (ph >= 18),
        "Reduced Middlegame (8-17)": (ph >= 8) & (ph <= 17),
        "Endgame Material (phase <= 7)": (ph <= 7),
        "Unclear / Equal (|cp| <= 80)": (cp_abs <= 80),
        "Pressuring (80 < |cp| <= 200)": (cp_abs > 80) & (cp_abs <= 200),
        "Decided (|cp| > 200)": (cp_abs > 200),
        "2400-2599 (min Elo < 2600)": (min_elo < 2600),
        "2600+ GM": (min_elo >= 2600),
        "2700+ Super-GM": (min_elo >= 2700),
        "Time Trouble (either)": tt,
        "Normal Clocks": ~tt,
        "Sharp / High Regret": ((df["expected_regret_mover"] >= 0.03) | (df["sf_gap_1_2"] >= 0.08)).to_numpy(),
        "Lc0 vs SF Split (>= 8%)": (df["lc0_sf_disagree_abs"] >= 0.08).to_numpy(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=14)
    args = parser.parse_args()

    t0 = time.time()
    files = sorted(args.shards_dir.glob("shard_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"Loaded {len(df):,} positions ({df['game_id'].nunique():,} games) in {time.time() - t0:.1f}s", flush=True)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)
    y_tr = df_tr["label"].to_numpy(dtype=np.int32)
    y_te = df_te["label"].to_numpy(dtype=np.int32)
    gids_te = df_te["game_id"].to_numpy()
    events_te = np.array([normalize_event_cluster(e, m) for e, m in zip(df_te["event"], df_te["month"])])
    whites_te = df_te["white"].to_numpy()
    blacks_te = df_te["black"].to_numpy()

    counts = np.bincount(y_te, minlength=3) / len(y_te)
    base_ent = float(-np.sum(counts * np.log(np.clip(counts, 1e-12, 1.0))))
    tr_prior = np.bincount(y_tr, minlength=3) / len(y_tr)

    p_sgm_full, p_sgm_bo = predict_frozen_supergm(df_te, args.models_dir)

    # Every single ablation is constructed via select_features(...) with automated zero-leakage assertions!
    ablation_specs: list[tuple[str, str, list[str]]] = [
        # Floors & same-learner baselines (ZERO DSC/regret/Lc0 leakage!)
        ("floor_elo_move_tc", "LGBM: Elo + Move + TC (No Board/Engine)", select_features(use_board=False, use_sf_base=False, use_sf_sharp=False, use_clocks=False, use_dsc=False, use_regret=False, use_lc0=False)),
        ("lgbm_sf19_base_elo_board", "LGBM: SF19 Base + Elo + Board + TC (Same-Learner Baseline)", select_features(use_sf_sharp=False, use_clocks=False, use_dsc=False, use_regret=False, use_lc0=False)),
        # Cumulative ladder (same 3-seed LGBM + val calibration)
        ("cum_1_sf19_sharpness", "LGBM: + SF19 Multi-Depth (d6/d12) & MultiPV=5", select_features(use_clocks=False, use_dsc=False, use_regret=False, use_lc0=False)),
        ("cum_2_clocks", "LGBM: + Strictly Causal OTB Clocks (SF19 + Clocks, Zero DSC)", select_features(use_dsc=False, use_regret=False, use_lc0=False)),
        ("cum_3_dsc150m", "LGBM: + DSC-150M GM Prior (No Regret)", select_features(use_regret=False, use_lc0=False)),
        ("cum_4_human_regret_2ply", "LGBM: + Human Regret & 2-Ply Refutation (No Lc0)", select_features(use_lc0=False)),
        ("cum_5_full_lgbm", "LGBM: + Leela Chess Zero (Full 162-Feat LGBM)", select_features()),
        # Hermetic Leave-One-Group-Out (LOGO) from Full LGBM — every derived feature removed!
        ("logo_minus_dsc150m", "Full LGBM minus ALL DSC-150M & Regret (SF19 + Lc0 + Clocks)", select_features(use_dsc=False, use_regret=False)),
        ("logo_minus_regret_2ply", "Full LGBM minus Human Regret & 2-Ply (Keeps DSC WDL Prior)", select_features(use_regret=False)),
        ("logo_minus_lc0", "Full LGBM minus Leela (Lc0)", select_features(use_lc0=False)),
        ("logo_minus_clocks", "Full LGBM minus Clocks (Board Only)", select_features(use_clocks=False)),
        ("logo_minus_all_sf_regret", "Full LGBM minus ALL Stockfish & Regret (DSC + Lc0 + Clocks)", select_features(use_sf_base=False, use_sf_sharp=False, use_regret=False)),
        ("logo_minus_sf_sharpness", "Full LGBM minus SF Multi-Depth & MultiPV", select_features(use_sf_sharp=False)),
    ]

    preds: dict[str, np.ndarray] = {}
    ablation_rows: list[dict[str, Any]] = []
    saved_baselines: dict[str, Any] = {}

    sf_cols = ["sf_l_white", "sf_d_white", "sf_w_white"]
    ctx_cols = ["elo_diff_white", "avg_elo", "game_phase", "tc_is_classical", "tc_is_rapid", "tc_is_blitz", "is_white_to_move"]
    _, p_log_sf = fit_logistic_baseline(df_tr, df_val, df_te, sf_cols, ctx_cols)
    preds["floor_class_prior"] = np.tile(tr_prior[None, :], (len(df_te), 1))
    preds["logistic_sf19_elo_tc"] = p_log_sf
    preds["raw_sf19"] = df_te[sf_cols].to_numpy(dtype=np.float64)
    preds["raw_dsc150m"] = df_te[["dsc_l_white", "dsc_d_white", "dsc_w_white"]].to_numpy(dtype=np.float64)
    preds["raw_lc0"] = df_te[["lc0_l_white", "lc0_d_white", "lc0_w_white"]].to_numpy(dtype=np.float64)
    preds["frozen_supergm_board_only"] = p_sgm_bo
    preds["frozen_supergm_full"] = p_sgm_full

    for key, label, cols_u in ablation_specs:
        t_m = time.time()
        print(f"[Ablation] {key} ({len(cols_u)} feats)...", flush=True)
        _, pt, boosters, cal = fit_lgbm_v2(df_tr, df_val, df_te, cols_u, seeds=(42, 101, 202), n_jobs=args.n_jobs)
        preds[key] = pt
        m = compute_metrics(y_te, pt, base_ent)
        cal_detail = compute_per_class_calibration(y_te, pt)
        print(f"  -> LL={m['logloss']:.4f} Brier={m['brier']:.4f} MacroECE={cal_detail['macro_class_ece']:.4f} ({time.time()-t_m:.1f}s)", flush=True)
        ablation_rows.append({
            "key": key,
            "label": label,
            "n_features": len(cols_u),
            **m,
            "macro_class_ece": cal_detail["macro_class_ece"],
        })
        if key in (
            "floor_elo_move_tc",
            "lgbm_sf19_base_elo_board",
            "cum_1_sf19_sharpness",
            "cum_2_clocks",
            "cum_4_human_regret_2ply",
            "cum_5_full_lgbm",
            "logo_minus_dsc150m",
        ):
            saved_baselines[key] = {
                "cols": cols_u,
                "boosters_str": [b.model_to_string() for b in boosters],
                "cal_temp": cal.temp,
                "cal_bias": cal.bias.tolist(),
            }

    for key, label, nf in [
        ("floor_class_prior", "Class Prior (Empirical Train W/D/L Frequencies)", 0),
        ("raw_sf19", "Raw Stockfish 19 WDL (250k nodes)", 3),
        ("logistic_sf19_elo_tc", "Multinomial Logistic: SF19 WDL + Elo + Phase + TC", 10),
        ("raw_dsc150m", "Raw DSC-150M Auxiliary WDL", 3),
        ("raw_lc0", "Raw Leela Chess Zero WDL (200 nodes)", 3),
        ("frozen_supergm_board_only", "HumanFish Ensemble — Board Only (Frozen)", len(select_features(use_clocks=False))),
        ("frozen_supergm_full", "HumanFish Full Ensemble — With Time (Frozen)", len(select_features())),
    ]:
        m = compute_metrics(y_te, preds[key], base_ent)
        cd = compute_per_class_calibration(y_te, preds[key])
        ablation_rows.append({"key": key, "label": label, "n_features": nf, **m, "macro_class_ece": cd["macro_class_ece"]})

    p_lgbm_full = preds["cum_5_full_lgbm"]
    p_lgbm_sf = preds["lgbm_sf19_base_elo_board"]
    ci_comparisons: dict[str, Any] = {}
    compare_pairs = [
        ("supergm_vs_elo_floor", p_sgm_full, preds["floor_elo_move_tc"], "HumanFish vs Elo+Move+TC Floor"),
        ("supergm_vs_logistic_sf", p_sgm_full, preds["logistic_sf19_elo_tc"], "HumanFish vs Logistic SF19+Elo+TC"),
        ("supergm_vs_lgbm_sf_base", p_sgm_full, p_lgbm_sf, "HumanFish vs Same-Learner LGBM SF19+Elo+Board"),
        ("supergm_vs_lgbm_sf_clocks", p_sgm_full, preds["cum_2_clocks"], "HumanFish vs Same-Learner LGBM SF19+Clocks (Clean)"),
        ("supergm_vs_raw_dsc150m", p_sgm_full, preds["raw_dsc150m"], "HumanFish vs Raw DSC-150M"),
        ("supergm_vs_board_only", p_sgm_full, p_sgm_bo, "HumanFish With Time vs Board Only"),
        ("logo_effect_dsc150m", p_lgbm_full, preds["logo_minus_dsc150m"], "Marginal effect of ALL DSC-150M + Regret (Clean LOGO)"),
        ("logo_effect_regret_2ply", p_lgbm_full, preds["logo_minus_regret_2ply"], "Marginal effect of Human Regret & 2-Ply (LOGO)"),
        ("logo_effect_lc0", p_lgbm_full, preds["logo_minus_lc0"], "Marginal effect of Leela Lc0 (Clean LOGO)"),
        ("logo_effect_clocks", p_lgbm_full, preds["logo_minus_clocks"], "Marginal effect of Strictly Causal Clocks (Clean LOGO)"),
        ("logo_effect_all_sf_regret", p_lgbm_full, preds["logo_minus_all_sf_regret"], "Marginal effect of All Stockfish & Regret (Clean LOGO)"),
        ("logo_effect_sf_sharpness", p_lgbm_full, preds["logo_minus_sf_sharpness"], "Marginal effect of SF Multi-Depth & MultiPV (Clean LOGO)"),
    ]
    print("\n=== CLUSTERED 95% CIs (Game vs Event vs Player; <0 = First Model Better) ===", flush=True)
    for cname, pa, pb, desc in compare_pairs:
        ci_g = cluster_bootstrap_ci(y_te, gids_te, pa, pb)
        ci_e = cluster_bootstrap_ci(y_te, events_te, pa, pb)
        ci_p = player_cluster_bootstrap_ci(y_te, whites_te, blacks_te, pa, pb)
        ci_comparisons[cname] = {"label": desc, "game_ci": ci_g, "event_ci": ci_e, "player_ci": ci_p}
        print(
            f"  {desc:<54} d={ci_e['delta']:+.4f} | Game[{ci_g['ci_lo']:+.4f},{ci_g['ci_hi']:+.4f}] "
            f"| Event[{ci_e['ci_lo']:+.4f},{ci_e['ci_hi']:+.4f}] | Player[{ci_p['ci_lo']:+.4f},{ci_p['ci_hi']:+.4f}]",
            flush=True,
        )

    slices = build_slices(df_te)
    slice_results: dict[str, Any] = {}
    for sname, mask in slices.items():
        if mask.sum() < 20:
            continue
        n_pos = int(mask.sum())
        n_g = int(len(np.unique(gids_te[mask])))
        n_ev = int(len(np.unique(events_te[mask])))
        ll_floor = compute_metrics(y_te[mask], preds["floor_elo_move_tc"][mask])["logloss"]
        ll_sf_lgb = compute_metrics(y_te[mask], p_lgbm_sf[mask])["logloss"]
        ll_sf_clk = compute_metrics(y_te[mask], preds["cum_2_clocks"][mask])["logloss"]
        ll_dsc = compute_metrics(y_te[mask], preds["raw_dsc150m"][mask])["logloss"]
        ll_bo = compute_metrics(y_te[mask], p_sgm_bo[mask])["logloss"]
        ll_sgm = compute_metrics(y_te[mask], p_sgm_full[mask])["logloss"]
        ci_ev = cluster_bootstrap_ci(y_te[mask], events_te[mask], p_sgm_full[mask], p_lgbm_sf[mask])
        ci_pl = player_cluster_bootstrap_ci(y_te[mask], whites_te[mask], blacks_te[mask], p_sgm_full[mask], p_lgbm_sf[mask])
        slice_results[sname] = {
            "n_pos": n_pos, "n_games": n_g, "n_events": n_ev,
            "elo_floor": round(ll_floor, 4),
            "lgbm_sf_base": round(ll_sf_lgb, 4),
            "lgbm_sf_clocks": round(ll_sf_clk, 4),
            "raw_dsc150m": round(ll_dsc, 4),
            "supergm_board_only": round(ll_bo, 4),
            "supergm_full": round(ll_sgm, 4),
            "delta_vs_lgbm_sf": round(ll_sgm - ll_sf_lgb, 4),
            "event_ci_vs_lgbm_sf": ci_ev,
            "player_ci_vs_lgbm_sf": ci_pl,
        }

    cal_overall = compute_per_class_calibration(y_te, p_sgm_full)
    cal_subgroups: dict[str, Any] = {}
    for sn in [
        "All Positions",
        "2400-2599 (min Elo < 2600)",
        "2600+ GM",
        "2700+ Super-GM",
        "Opening (Moves 7-15)",
        "Early Middlegame (16-25)",
        "Late Middlegame (26-40)",
        "Endgame (Moves 41+)",
        "Time Trouble (either)",
        "Normal Clocks",
    ]:
        c = compute_per_class_calibration(y_te[slices[sn]], p_sgm_full[slices[sn]])
        cal_subgroups[sn] = {
            "n": c["n"],
            "exp_ece_10": c["expected_score_ece_10bin"],
            "macro_class_ece": c["macro_class_ece"],
            "white_ece": c["classes"]["white_win"]["ece"],
            "white_tail_ece": c["classes"]["white_win"]["tail_ece"],
            "draw_ece": c["classes"]["draw"]["ece"],
            "draw_tail_ece": c["classes"]["draw"]["tail_ece"],
            "black_ece": c["classes"]["black_win"]["ece"],
            "black_tail_ece": c["classes"]["black_win"]["tail_ece"],
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit_report = {
        "dataset_summary": {
            "n_train": int(len(df_tr)),
            "n_val": int(len(df_val)),
            "n_dev_test": int(len(df_te)),
            "n_dev_test_games": int(len(np.unique(gids_te))),
            "n_dev_test_events": int(len(np.unique(events_te))),
            "n_dev_test_players": int(len(set(whites_te) | set(blacks_te))),
            "sampling_scheme": "6 positions per game drawn uniformly (1 per equal-length temporal bucket) across plies [12, total_plies - 1]; games < 16 plies or < 60% clock coverage excluded.",
        },
        "ablations": ablation_rows,
        "clustered_cis": ci_comparisons,
        "slices": slice_results,
        "calibration_overall": cal_overall,
        "calibration_subgroups": cal_subgroups,
    }
    (args.out_dir / "audit_report_dev.json").write_text(json.dumps(audit_report, indent=2))
    joblib.dump(saved_baselines, args.out_dir / "baseline_models.joblib")
    print(f"\nSaved audit_report_dev.json and baseline_models.joblib to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
