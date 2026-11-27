"""Audit DSC-150M stacking leakage, test clean No-DSC re-blending, validate board move arrows & tempting traps, and log TC mix."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from audit_ablations import predict_frozen_supergm
from train_v2 import clip_and_norm, compute_metrics, fit_lgbm_v2, select_features


def dsc_split_audit(df: pd.DataFrame, name: str) -> dict[str, Any]:
    y = df["label"].to_numpy(dtype=np.int32)
    p = clip_and_norm(df[["dsc_l_white", "dsc_d_white", "dsc_w_white"]].to_numpy(dtype=np.float64), eps=1e-5)
    m = compute_metrics(y, p)

    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    actual_probs = []
    for actual, js in zip(df["actual_move_uci"], df["dsc_top_moves_json"]):
        mvs = json.loads(js)
        ucis = [u for u, _ in mvs]
        if ucis and actual == ucis[0]:
            top1_hits += 1
        if actual in ucis[:3]:
            top3_hits += 1
        if actual in ucis[:5]:
            top5_hits += 1
        pr = next((float(prob) for u, prob in mvs if u == actual), None)
        if pr is not None:
            actual_probs.append(pr)

    n = len(df)
    return {
        "slice": name,
        "n": int(n),
        "n_games": int(df["game_id"].nunique()),
        "dsc_wdl_logloss": round(m["logloss"], 4),
        "dsc_wdl_brier": round(m["brier"], 4),
        "dsc_top1_acc": round(top1_hits / max(1, n), 4),
        "dsc_top3_acc": round(top3_hits / max(1, n), 4),
        "dsc_top5_acc": round(top5_hits / max(1, n), 4),
        "mean_p_when_in_top5": round(float(np.mean(actual_probs)) if actual_probs else 0.0, 4),
    }


def validate_move_arrows(df: pd.DataFrame, split_label: str) -> dict[str, Any]:
    cand_probs: list[float] = []
    cand_played: list[int] = []
    top1_hit = 0
    top3_hit = 0
    sf_best_pred_probs: list[float] = []
    sf_best_actual_hits: list[int] = []

    for row in df[["actual_move_uci", "dsc_top_moves_json", "sf_best_move_uci", "p_human_finds_best"]].itertuples(index=False):
        mvs = json.loads(row.dsc_top_moves_json)
        ucis = [u for u, _ in mvs]
        if ucis and row.actual_move_uci == ucis[0]:
            top1_hit += 1
        if row.actual_move_uci in ucis[:3]:
            top3_hit += 1
        for u, pr in mvs[:4]:
            cand_probs.append(float(pr))
            cand_played.append(1 if u == row.actual_move_uci else 0)
        if row.sf_best_move_uci:
            sf_best_pred_probs.append(float(row.p_human_finds_best))
            sf_best_actual_hits.append(1 if row.actual_move_uci == row.sf_best_move_uci else 0)

    cp = np.array(cand_probs, dtype=np.float64)
    cy = np.array(cand_played, dtype=np.float64)
    edges = [0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0001]
    bins = []
    ece = 0.0
    n_pairs = len(cp)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (cp >= a) & (cp < b)
        cnt = int(m.sum())
        if cnt > 0:
            pm = float(cp[m].mean())
            ym = float(cy[m].mean())
            ece += (cnt / n_pairs) * abs(pm - ym)
            bins.append({
                "bin": f"[{int(round(a*100))}%, {int(round(min(b,1.0)*100))}%)",
                "n": cnt,
                "pred_prob": round(pm, 4),
                "actual_play_rate": round(ym, 4),
                "bias": round(pm - ym, 4),
            })

    sp = np.array(sf_best_pred_probs, dtype=np.float64)
    sy = np.array(sf_best_actual_hits, dtype=np.float64)

    trap_mask = (df["p_human_blunder_08"].to_numpy() >= 0.25)
    trap_check = {}
    if trap_mask.any():
        trap_pred_best = float(sp[trap_mask].mean())
        trap_act_best = float(sy[trap_mask].mean())
        trap_check = {
            "n_trap_positions": int(trap_mask.sum()),
            "pred_p_finds_sf_best": round(trap_pred_best, 4),
            "actual_finds_sf_best": round(trap_act_best, 4),
            "pred_p_misses_sf_best": round(1.0 - trap_pred_best, 4),
            "actual_misses_sf_best": round(1.0 - trap_act_best, 4),
        }

    only_mask = (df["sf_gap_1_2"].to_numpy() >= 0.08)
    obvious_only = only_mask & (df["p_human_finds_best"].to_numpy() >= 0.70)
    hidden_only = only_mask & (df["p_human_finds_best"].to_numpy() < 0.30)
    only_move_check = {
        "n_only_move_total": int(only_mask.sum()),
        "obvious_only_n": int(obvious_only.sum()),
        "obvious_only_pred_find": round(float(sp[obvious_only].mean()), 4) if obvious_only.any() else None,
        "obvious_only_actual_find": round(float(sy[obvious_only].mean()), 4) if obvious_only.any() else None,
        "hidden_only_n": int(hidden_only.sum()),
        "hidden_only_pred_find": round(float(sp[hidden_only].mean()), 4) if hidden_only.any() else None,
        "hidden_only_actual_find": round(float(sy[hidden_only].mean()), 4) if hidden_only.any() else None,
    }

    return {
        "split": split_label,
        "n_positions": int(len(df)),
        "n_arrow_pairs": int(n_pairs),
        "top1_move_acc": round(top1_hit / max(1, len(df)), 4),
        "top3_move_acc": round(top3_hit / max(1, len(df)), 4),
        "arrow_prob_ece": round(float(ece), 5),
        "arrow_bins": bins,
        "sf_best_pred_mean": round(float(sp.mean()), 4),
        "sf_best_actual_mean": round(float(sy.mean()), 4),
        "trap_check": trap_check,
        "only_move_check": only_move_check,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--nov-parquet", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=14)
    args = parser.parse_args()

    t0 = time.time()
    files = sorted(args.shards_dir.glob("shard_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df_nov = pd.read_parquet(args.nov_parquet)
    print(f"Loaded {len(df):,} main rows + {len(df_nov):,} Nov 2026 rows in {time.time()-t0:.1f}s", flush=True)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)

    tc_mix = {}
    for nm, sub in [("train", df_tr), ("val", df_val), ("dev_test", df_te), ("prospective_nov2026", df_nov)]:
        vc = sub["tc_category"].value_counts().to_dict()
        tot = len(sub)
        tc_mix[nm] = {
            "n": int(tot),
            "n_games": int(sub["game_id"].nunique()),
            "classical_n": int(vc.get("classical", 0)),
            "classical_pct": round(100.0 * vc.get("classical", 0) / tot, 1),
            "rapid_n": int(vc.get("rapid", 0)),
            "rapid_pct": round(100.0 * vc.get("rapid", 0) / tot, 1),
            "blitz_n": int(vc.get("blitz", 0)),
            "blitz_pct": round(100.0 * vc.get("blitz", 0) / tot, 1),
        }

    df_tr_s = df_tr.sample(n=min(100000, len(df_tr)), random_state=42)
    leak_rows = [
        dsc_split_audit(df_tr_s, "Train (2020-01..2026-06, All)"),
        dsc_split_audit(df_tr_s[df_tr_s["tc_category"] == "classical"], "Train — Classical OTB (overlaps TWIC)"),
        dsc_split_audit(df_tr_s[df_tr_s["tc_category"] != "classical"], "Train — Rapid + Blitz"),
        dsc_split_audit(df_val, "Val (2026-07..2026-08, All)"),
        dsc_split_audit(df_val[df_val["tc_category"] == "classical"], "Val — Classical OTB"),
        dsc_split_audit(df_te, "Dev-Test (2026-09..2026-10, All)"),
        dsc_split_audit(df_te[df_te["tc_category"] == "classical"], "Dev-Test — Classical OTB"),
        dsc_split_audit(df_te[df_te["tc_category"] != "classical"], "Dev-Test — Rapid + Blitz"),
        dsc_split_audit(df_nov, "Prospective Nov 2026 (All)"),
        dsc_split_audit(df_nov[df_nov["tc_category"] == "classical"], "Prospective Nov 2026 — Classical OTB"),
    ]

    # Hermetically clean No-DSC (SF19 + Lc0 + Clocks, ZERO DSC or regret features!)
    cols_no_dsc = select_features(use_dsc=False, use_regret=False)
    print(f"\n[Stacking Mitigation Test] Fitting Clean No-DSC (SF19+Lc0+Clocks, {len(cols_no_dsc)} feats) LGBM...", flush=True)
    pv_nd, pt_nd, b_nd, cal_nd = fit_lgbm_v2(df_tr, df_val, df_te, cols_no_dsc, seeds=(42, 101, 202), n_jobs=args.n_jobs)
    pnov_nd = cal_nd.transform(sum(b.predict(df_nov[cols_no_dsc].to_numpy(dtype=np.float32)) for b in b_nd) / len(b_nd))

    pv_full, _ = predict_frozen_supergm(df_val, args.models_dir)
    pt_full, _ = predict_frozen_supergm(df_te, args.models_dir)
    pnov_full, _ = predict_frozen_supergm(df_nov, args.models_dir)

    y_val = df_val["label"].to_numpy(dtype=np.int32)
    y_te = df_te["label"].to_numpy(dtype=np.int32)
    y_nov = df_nov["label"].to_numpy(dtype=np.int32)
    lv_f, lv_n = np.log(clip_and_norm(pv_full)), np.log(clip_and_norm(pv_nd))
    res = minimize(lambda a: float(-np.mean(np.log(np.clip(softmax((1 - a[0]) * lv_f + a[0] * lv_n, axis=1)[np.arange(len(y_val)), y_val], 1e-7, 1.0)))), x0=[0.1], bounds=[(0.0, 1.0)])
    alpha_opt = float(res.x[0])

    pt_mit = softmax((1 - alpha_opt) * np.log(clip_and_norm(pt_full)) + alpha_opt * np.log(clip_and_norm(pt_nd)), axis=1)
    pnov_mit = softmax((1 - alpha_opt) * np.log(clip_and_norm(pnov_full)) + alpha_opt * np.log(clip_and_norm(pnov_nd)), axis=1)

    mitigation = {
        "optimal_nodsc_weight_on_val": round(alpha_opt, 4),
        "dev_test_nodsc_ll": round(compute_metrics(y_te, pt_nd)["logloss"], 4),
        "dev_test_frozen_full_ll": round(compute_metrics(y_te, pt_full)["logloss"], 4),
        "dev_test_reblended_ll": round(compute_metrics(y_te, pt_mit)["logloss"], 4),
        "nov2026_nodsc_ll": round(compute_metrics(y_nov, pnov_nd)["logloss"], 4),
        "nov2026_frozen_full_ll": round(compute_metrics(y_nov, pnov_full)["logloss"], 4),
        "nov2026_reblended_ll": round(compute_metrics(y_nov, pnov_mit)["logloss"], 4),
    }
    print("  Mitigation test:", mitigation, flush=True)

    arrows_dev = validate_move_arrows(df_te, "Dev-Test (2026-09/10)")
    arrows_nov = validate_move_arrows(df_nov, "Prospective Nov 2026")

    out_obj = {
        "time_control_mix": tc_mix,
        "dsc_stacking_leakage_audit": leak_rows,
        "stacking_mitigation_test": mitigation,
        "move_arrow_validation": {"dev_test": arrows_dev, "prospective_nov2026": arrows_nov},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
