"""True post-freeze prospective holdout: score frozen HumanFish ONCE on November 2026 Lichess broadcasts."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from scipy.special import softmax

from audit_ablations import (
    build_slices,
    cluster_bootstrap_ci,
    compute_per_class_calibration,
    player_cluster_bootstrap_ci,
    predict_frozen_supergm,
)
from clock_utils import (
    compute_clock_features,
    infer_time_control_causal,
    is_human_game,
    parse_clk_seconds,
)
from cpu_worker import process_shard
from gpu_worker import run_dsc_on_df, run_lc0_on_df
from train_v2 import clip_and_norm, compute_metrics

HDR = {"User-Agent": "humanfish-prospective-nov2026/1.0"}
RESULT_TO_LABEL = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}
NOV1_2026_MS = 1793491200000


def sample_plies(num_plies: int, n_samples: int, rng: random.Random) -> list[int]:
    lo = 12
    hi = num_plies - 1
    if hi <= lo:
        return []
    cands = list(range(lo, hi + 1))
    if len(cands) <= n_samples:
        return cands
    chosen = []
    span = len(cands)
    for k in range(n_samples):
        a = int(k * span / n_samples)
        b = max(a + 1, int((k + 1) * span / n_samples))
        chosen.append(cands[rng.randrange(a, b)])
    return sorted(set(chosen))


def fetch_november_2026_positions(max_games: int = 450, plies_per_game: int = 6, seed: int = 202611) -> pd.DataFrame:
    rng = random.Random(seed)
    tours: dict[str, tuple[str, int]] = {}
    for page in range(1, 13):
        r = requests.get(f"https://lichess.org/api/broadcast/top?page={page}", headers=HDR, timeout=15)
        if r.status_code != 200:
            break
        d = r.json()
        buckets = [d.get("active", [])]
        past = d.get("past", {})
        if isinstance(past, dict):
            buckets.append(past.get("currentPageResults", []))
        elif isinstance(past, list):
            buckets.append(past)
        for items in buckets:
            for it in items:
                t = it.get("tour", {})
                rd = it.get("round", {})
                tid = t.get("id")
                tier = int(t.get("tier") or 0)
                starts = rd.get("startsAt", 0) or (t.get("dates", [0])[0] if t.get("dates") else 0)
                if tid and tier >= 3 and starts >= NOV1_2026_MS:
                    tours[tid] = (t.get("name", ""), tier)
        time.sleep(0.15)

    ordered = sorted(tours.items(), key=lambda kv: -kv[1][1])
    print(f"[Nov 2026] Found {len(ordered)} tier>=3 tournaments; fetching PGNs...", flush=True)

    seen_games: set[str] = set()
    rows: list[dict[str, Any]] = []
    n_games_kept = 0
    tours_used = 0

    for tid, (tname, tier) in ordered:
        if n_games_kept >= max_games:
            break
        pgn_text = ""
        for attempt in range(4):
            r = requests.get(f"https://lichess.org/api/broadcast/{tid}.pgn", headers=HDR, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** (attempt + 1))
                continue
            if r.status_code == 200:
                pgn_text = r.text
            break
        time.sleep(0.25)
        if not pgn_text:
            continue

        stream = io.StringIO(pgn_text)
        t_added = 0
        while True:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            hdr = dict(game.headers)
            if not is_human_game(hdr, min_elo=2400, max_elo=2900):
                continue
            dt = hdr.get("Date", "")
            utc_dt = hdr.get("UTCDate", dt)
            if not (dt.startswith("2026.11") or utc_dt.startswith("2026.11")):
                continue

            board = game.board()
            if board.fen() != chess.STARTING_FEN:
                continue
            moves_uci, w_clks, b_clks = [], [], []
            node = game
            ply = 0
            ok = True
            while node.variations:
                node = node.variation(0)
                mv = node.move
                if mv not in board.legal_moves:
                    ok = False
                    break
                board.push(mv)
                moves_uci.append(mv.uci())
                (w_clks if ply % 2 == 0 else b_clks).append(parse_clk_seconds(node.comment))
                ply += 1
            if not ok or len(moves_uci) < 16:
                continue
            if sum(c is not None for c in w_clks) < 0.6 * len(w_clks) or sum(c is not None for c in b_clks) < 0.6 * len(b_clks):
                continue

            fp = f"{dt}|{hdr.get('White','')}|{hdr.get('Black','')}|{' '.join(moves_uci[:20])}"
            gid = hashlib.blake2b(fp.encode("utf-8"), digest_size=8).hexdigest()
            if gid in seen_games:
                continue
            seen_games.add(gid)

            tc_hdr = hdr.get("TimeControl", "")
            we, be = int(hdr["WhiteElo"]), int(hdr["BlackElo"])
            for p_idx in sample_plies(len(moves_uci), plies_per_game, rng):
                is_w = (p_idx % 2 == 0)
                tc_c = infer_time_control_causal(tc_hdr, w_clks, b_clks, ply=p_idx, is_white_to_move=is_w)
                clk_f = compute_clock_features(p_idx, is_w, w_clks, b_clks, tc=tc_c)
                row = {
                    "game_id": gid,
                    "tour_id": tid,
                    "tour_name": tname,
                    "month": "2026-11",
                    "split": "prospective_nov2026",
                    "date": dt,
                    "event": hdr.get("Event", tname),
                    "white": hdr.get("White", ""),
                    "black": hdr.get("Black", ""),
                    "white_elo": we,
                    "black_elo": be,
                    "avg_elo": 0.5 * (we + be),
                    "elo_diff_white": we - be,
                    "elo_mover": we if is_w else be,
                    "elo_opp": be if is_w else we,
                    "elo_diff_mover": (we - be) if is_w else (be - we),
                    "result": hdr["Result"],
                    "label": RESULT_TO_LABEL[hdr["Result"]],
                    "tc_category": tc_c.category,
                    "ply": p_idx,
                    "fullmove": p_idx // 2 + 1,
                    "is_white_to_move": int(is_w),
                    "total_plies": len(moves_uci),
                    "moves_before_uci": " ".join(moves_uci[:p_idx]),
                    "actual_move_uci": moves_uci[p_idx],
                }
                row.update(clk_f)
                rows.append(row)
            t_added += 1
            n_games_kept += 1
            if n_games_kept >= max_games:
                break

        if t_added > 0:
            tours_used += 1
            print(f"  [tier={tier}] {tname[:48]:<48} +{t_added:3d} games (total={n_games_kept})", flush=True)

    df = pd.DataFrame(rows)
    print(f"[Nov 2026] Collected {len(df)} positions from {n_games_kept} games across {tours_used} tournaments.", flush=True)
    return df


def predict_saved_baseline(df: pd.DataFrame, art: dict[str, Any]) -> np.ndarray:
    x = df[art["cols"]].to_numpy(dtype=np.float32)
    lgbs = [lgb.Booster(model_str=s) for s in art["boosters_str"]]
    raw = sum(b.predict(x) for b in lgbs) / len(lgbs)
    p = clip_and_norm(raw, eps=1e-5)
    return softmax(np.log(p) / float(art["cal_temp"]) + np.array(art["cal_bias"], dtype=np.float64)[None, :], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-dir", type=Path, default=Path("/tmp/bin"))
    parser.add_argument("--models-dir", type=Path, default=Path("/tmp/models"))
    parser.add_argument("--baselines-path", type=Path, default=None)
    parser.add_argument("--features-parquet", type=Path, default=None, help="Pre-extracted causal Nov 2026 parquet")
    parser.add_argument("--gcs-prefix", default="gs://claudetests-482301-human-eval-bar/v2")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/nov_out"))
    parser.add_argument("--max-games", type=int, default=450)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.features_parquet is not None:
        df_full = pd.read_parquet(args.features_parquet)
        print(f"[Nov 2026] Loaded pre-extracted causal parquet: {len(df_full)} rows", flush=True)
    else:
        from chessds_dsc import DSC

        df_raw = fetch_november_2026_positions(max_games=args.max_games, plies_per_game=6, seed=202611)
        if len(df_raw) < 100:
            raise RuntimeError(f"Too few November 2026 positions collected: {len(df_raw)}")
        dsc = DSC.load(checkpoint_path=args.bin_dir / "dsc-150m-v1.safetensors", device="cuda")
        dsc_df = run_dsc_on_df(df_raw, dsc, batch_size=128)
        lc0_df = run_lc0_on_df(df_raw, str(args.bin_dir / "lc0-cuda"), str(args.bin_dir / "lc0_net.pb.gz"), nodes=200, n_engines=4)
        df_gpu = pd.concat([df_raw.reset_index(drop=True), dsc_df, lc0_df], axis=1)
        df_full = process_shard(df_gpu, str(args.bin_dir / "stockfish19"), workers=4, deep_nodes=250000, cand_nodes=60000)
        df_full.to_parquet(args.out_dir / "prospective_nov2026_features.parquet", index=False)

    if args.baselines_path is not None:
        baselines = joblib.load(args.baselines_path)
    else:
        base_uri = f"{args.gcs_prefix}/audit/baseline_models.joblib"
        base_local = args.models_dir / "baseline_models.joblib"
        subprocess.run(["gcloud", "storage", "cp", base_uri, str(base_local)], check=True)
        baselines = joblib.load(base_local)

    y = df_full["label"].to_numpy(dtype=np.int32)
    gids = df_full["game_id"].to_numpy()
    tours = df_full["tour_id"].to_numpy()
    whites = df_full["white"].to_numpy()
    blacks = df_full["black"].to_numpy()
    cnts = np.bincount(y, minlength=3) / len(y)
    base_ent = float(-np.sum(cnts * np.log(np.clip(cnts, 1e-12, 1.0))))

    p_sgm_full, p_sgm_bo = predict_frozen_supergm(df_full, args.models_dir)
    preds = {
        "raw_sf19": df_full[["sf_l_white", "sf_d_white", "sf_w_white"]].to_numpy(dtype=np.float64),
        "raw_dsc150m": df_full[["dsc_l_white", "dsc_d_white", "dsc_w_white"]].to_numpy(dtype=np.float64),
        "raw_lc0": df_full[["lc0_l_white", "lc0_d_white", "lc0_w_white"]].to_numpy(dtype=np.float64),
        "floor_elo_move_tc": predict_saved_baseline(df_full, baselines["floor_elo_move_tc"]),
        "lgbm_sf19_base_elo_board": predict_saved_baseline(df_full, baselines["lgbm_sf19_base_elo_board"]),
        "lgbm_sf19_clocks": predict_saved_baseline(df_full, baselines["cum_2_clocks"]),
        "lgbm_no_dsc_sf19_lc0_clocks": predict_saved_baseline(df_full, baselines["logo_minus_dsc150m"]),
        "lgbm_no_lc0_with_time": predict_saved_baseline(df_full, baselines["cum_4_human_regret_2ply"]),
        "frozen_supergm_board_only": p_sgm_bo,
        "frozen_supergm_full": p_sgm_full,
    }

    metrics = {}
    print("\n=== PROSPECTIVE POST-FREEZE HOLDOUT (NOVEMBER 2026) ===", flush=True)
    for k, p in preds.items():
        m = compute_metrics(y, p, base_ent)
        cd = compute_per_class_calibration(y, p)
        metrics[k] = {**m, "macro_class_ece": cd["macro_class_ece"], "white_ece": cd["classes"]["white_win"]["ece"], "draw_ece": cd["classes"]["draw"]["ece"], "black_ece": cd["classes"]["black_win"]["ece"]}
        print(f"  {k:<30} LL={m['logloss']:.4f} Norm={m['norm_logloss']:.4f} Brier={m['brier']:.4f} Dec={m['dec_pick']*100:.1f}% ExpECE={m['ece']:.4f} MacroECE={cd['macro_class_ece']:.4f}", flush=True)

    cis = {}
    for bkey, desc in [
        ("floor_elo_move_tc", "Frozen HumanFish vs Elo+Move+TC Floor"),
        ("lgbm_sf19_base_elo_board", "Frozen HumanFish vs Same-Learner LGBM SF19+Elo+Board"),
        ("lgbm_sf19_clocks", "Frozen HumanFish vs Same-Learner LGBM SF19+Clocks (Clean)"),
        ("lgbm_no_dsc_sf19_lc0_clocks", "Frozen HumanFish vs Clean No-DSC (SF19+Lc0+Clocks)"),
        ("raw_dsc150m", "Frozen HumanFish vs Raw DSC-150M"),
        ("frozen_supergm_board_only", "Frozen HumanFish With Time vs Board Only"),
        ("lgbm_no_lc0_with_time", "Frozen HumanFish vs No-Lc0 With Time"),
    ]:
        ci_e = cluster_bootstrap_ci(y, tours, p_sgm_full, preds[bkey])
        ci_p = player_cluster_bootstrap_ci(y, whites, blacks, p_sgm_full, preds[bkey])
        ci_g = cluster_bootstrap_ci(y, gids, p_sgm_full, preds[bkey])
        cis[bkey] = {"label": desc, "tour_ci": ci_e, "player_ci": ci_p, "game_ci": ci_g}
        print(f"  CI {desc:<56} d={ci_e['delta']:+.4f} Tour[{ci_e['ci_lo']:+.4f},{ci_e['ci_hi']:+.4f}] P={ci_e['p_a_better']:.3f}", flush=True)

    slices = build_slices(df_full)
    slice_rep = {}
    for sname, mask in slices.items():
        if mask.sum() < 20:
            continue
        ll_sf = compute_metrics(y[mask], preds["lgbm_sf19_base_elo_board"][mask])["logloss"]
        ll_sgm = compute_metrics(y[mask], p_sgm_full[mask])["logloss"]
        ci_t = cluster_bootstrap_ci(y[mask], tours[mask], p_sgm_full[mask], preds["lgbm_sf19_base_elo_board"][mask])
        slice_rep[sname] = {
            "n_pos": int(mask.sum()),
            "n_games": int(len(np.unique(gids[mask]))),
            "n_tours": int(len(np.unique(tours[mask]))),
            "lgbm_sf_base": round(ll_sf, 4),
            "supergm_full": round(ll_sgm, 4),
            "delta": round(ll_sgm - ll_sf, 4),
            "tour_ci": ci_t,
        }

    cal_nov = compute_per_class_calibration(y, p_sgm_full)
    report = {
        "summary": {
            "window": "2026-11-01 to 2026-11-26 (strictly post-freeze prospective holdout)",
            "n_positions": int(len(df_full)),
            "n_games": int(len(np.unique(gids))),
            "n_tournaments": int(len(np.unique(tours))),
            "n_players": int(len(set(whites) | set(blacks))),
            "tournaments_included": sorted(df_full["tour_name"].unique().tolist())[:25],
            "n_classical_pos": int((df_full["tc_category"] == "classical").sum()),
            "n_2600plus_pos": int((np.minimum(df_full["white_elo"], df_full["black_elo"]) >= 2600).sum()),
            "n_2700plus_pos": int((np.minimum(df_full["white_elo"], df_full["black_elo"]) >= 2700).sum()),
        },
        "metrics": metrics,
        "clustered_cis": cis,
        "slices": slice_rep,
        "calibration_overall": cal_nov,
    }
    (args.out_dir / "prospective_nov2026_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved prospective_nov2026_report.json to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
