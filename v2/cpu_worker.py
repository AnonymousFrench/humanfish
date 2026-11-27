"""CPU Spot worker: Deep Stockfish 19 + DSC-150M human regret + 2-ply opponent refutation + Lc0 cross-features."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import pandas as pd

from features_core import compute_board_features, replay_board


def gcs_exists(uri: str) -> bool:
    r = subprocess.run(["gcloud", "storage", "ls", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def _wdl_to_probs(wdl_obj: chess.engine.Wdl) -> tuple[float, float, float]:
    w = wdl_obj.wins / 1000.0
    d = wdl_obj.draws / 1000.0
    l = wdl_obj.losses / 1000.0
    s = w + d + l
    if s <= 0:
        return 0.333, 0.334, 0.333
    return w / s, d / s, l / s


def _score_cp(score_obj: chess.engine.Score, clip: float = 1500.0) -> float:
    cp = score_obj.score(mate_score=int(clip))
    if cp is None:
        return 0.0
    return float(max(-clip, min(clip, cp)))


def evaluate_one_position_v2(
    engine: chess.engine.SimpleEngine,
    rec: dict[str, Any],
    deep_nodes: int,
    cand_nodes: int,
) -> dict[str, Any]:
    board = replay_board(rec["moves_before_uci"])
    board_feats = compute_board_features(board)
    is_white = board.turn == chess.WHITE
    sign_mover_to_white = 1.0 if is_white else -1.0

    # 1. Shallow depth 6
    info_d6 = engine.analyse(board, chess.engine.Limit(depth=6))
    d6_w, d6_d, d6_l = _wdl_to_probs(info_d6["wdl"].white())
    d6_wm, d6_dm, _ = _wdl_to_probs(info_d6["wdl"].pov(board.turn))
    d6_cp_w = _score_cp(info_d6["score"].white())
    d6_exp_w = d6_w + 0.5 * d6_d
    d6_exp_m = d6_wm + 0.5 * d6_dm
    d6_best_uci = info_d6["pv"][0].uci() if info_d6.get("pv") else ""

    # 2. Medium depth 12
    info_d12 = engine.analyse(board, chess.engine.Limit(depth=12))
    d12_w, d12_d, d12_l = _wdl_to_probs(info_d12["wdl"].white())
    d12_wm, d12_dm, _ = _wdl_to_probs(info_d12["wdl"].pov(board.turn))
    d12_cp_w = _score_cp(info_d12["score"].white())
    d12_exp_w = d12_w + 0.5 * d12_d
    d12_exp_m = d12_wm + 0.5 * d12_dm
    d12_best_uci = info_d12["pv"][0].uci() if info_d12.get("pv") else ""

    # 3. Deep MultiPV=5 (250k nodes)
    n_legal = board.legal_moves.count()
    k_pv = min(5, max(1, n_legal))
    infos = engine.analyse(board, chess.engine.Limit(nodes=deep_nodes), multipv=k_pv)
    if not isinstance(infos, list):
        infos = [infos]

    move_evals: dict[str, tuple[float, float, float, float, float]] = {}
    pv_exps_m: list[float] = []
    pv_best_uci = ""
    deep_depth = 0
    for idx, info in enumerate(infos):
        w_w, d_w, l_w = _wdl_to_probs(info["wdl"].white())
        w_m, d_m, _ = _wdl_to_probs(info["wdl"].pov(board.turn))
        exp_m = w_m + 0.5 * d_m
        cp_w = _score_cp(info["score"].white())
        pv_exps_m.append(exp_m)
        pv = info.get("pv")
        if pv:
            uci = pv[0].uci()
            move_evals[uci] = (w_w, d_w, l_w, exp_m, cp_w)
            if idx == 0:
                pv_best_uci = uci
                deep_depth = int(info.get("depth", 0))

    sf_w, sf_d, sf_l = _wdl_to_probs(infos[0]["wdl"].white())
    sf_cp_w = _score_cp(infos[0]["score"].white())
    sf_exp_w = sf_w + 0.5 * sf_d
    sf_exp_m = pv_exps_m[0]

    def _pv_gap(idx: int) -> float:
        return max(0.0, pv_exps_m[0] - pv_exps_m[idx]) if len(pv_exps_m) > idx else 0.0

    gap_1_2 = _pv_gap(1)
    gap_1_3 = _pv_gap(2)
    gap_1_5 = _pv_gap(min(4, len(pv_exps_m) - 1)) if len(pv_exps_m) > 1 else 0.0
    num_good_02 = float(sum(1 for e in pv_exps_m if (sf_exp_m - e) <= 0.02))
    num_good_05 = float(sum(1 for e in pv_exps_m if (sf_exp_m - e) <= 0.05))
    is_only_move = float(len(pv_exps_m) > 1 and gap_1_2 >= 0.08)

    # 4. Evaluate top-5 DSC-150M human candidate moves not already in MultiPV=5
    dsc_top_moves: list[tuple[str, float]] = json.loads(rec["dsc_top_moves_json"])
    for uci, prob in dsc_top_moves:
        if prob < 0.03 or uci in move_evals:
            continue
        try:
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                continue
            info_c = engine.analyse(board, chess.engine.Limit(nodes=cand_nodes), root_moves=[mv])
            w_w, d_w, l_w = _wdl_to_probs(info_c["wdl"].white())
            w_m, d_m, _ = _wdl_to_probs(info_c["wdl"].pov(board.turn))
            cp_w = _score_cp(info_c["score"].white())
            move_evals[uci] = (w_w, d_w, l_w, w_m + 0.5 * d_m, cp_w)
        except Exception:
            continue

    covered_mass = 0.0
    ev_w_num = ev_d_num = ev_l_num = ev_m_num = 0.0
    p_finds_best = p_good_02 = p_good_05 = p_blunder_05 = p_blunder_08 = p_blunder_15 = 0.0
    p_plays_lc0 = 0.0
    worst_likely_drop = 0.0
    eval_pairs: list[tuple[float, float]] = []
    tempting_blunder_uci = ""
    tempting_blunder_prob = 0.0
    tempting_blunder_true_exp_m = sf_exp_m
    lc0_best_uci = rec.get("lc0_best_move_uci", "")

    for uci, prob in dsc_top_moves:
        if uci == lc0_best_uci:
            p_plays_lc0 += prob
        if uci not in move_evals:
            continue
        w_w, d_w, l_w, exp_m, _ = move_evals[uci]
        drop = max(0.0, sf_exp_m - exp_m)
        covered_mass += prob
        ev_w_num += prob * w_w
        ev_d_num += prob * d_w
        ev_l_num += prob * l_w
        ev_m_num += prob * exp_m
        eval_pairs.append((prob, exp_m))

        if uci == pv_best_uci:
            p_finds_best += prob
        if drop <= 0.02:
            p_good_02 += prob
        if drop <= 0.05:
            p_good_05 += prob
        if drop >= 0.05:
            p_blunder_05 += prob
            if prob >= 0.08 and prob > tempting_blunder_prob:
                tempting_blunder_uci = uci
                tempting_blunder_prob = prob
                tempting_blunder_true_exp_m = exp_m
        if drop >= 0.08:
            p_blunder_08 += prob
        if drop >= 0.15:
            p_blunder_15 += prob
        if prob >= 0.10 and drop > worst_likely_drop:
            worst_likely_drop = drop

    if covered_mass > 1e-6:
        human_ev_w = ev_w_num / covered_mass
        human_ev_d = ev_d_num / covered_mass
        human_ev_l = ev_l_num / covered_mass
        human_ev_exp_m = ev_m_num / covered_mass
        human_ev_exp_w = human_ev_w + 0.5 * human_ev_d
        var_m = sum((p / covered_mass) * ((e - human_ev_exp_m) ** 2) for p, e in eval_pairs)
        human_ev_std = math.sqrt(max(0.0, var_m))
        p_good_02_norm = p_good_02 / covered_mass
        p_good_05_norm = p_good_05 / covered_mass
        p_blunder_05_norm = p_blunder_05 / covered_mass
        p_blunder_08_norm = p_blunder_08 / covered_mass
        p_blunder_15_norm = p_blunder_15 / covered_mass
    else:
        human_ev_w, human_ev_d, human_ev_l = sf_w, sf_d, sf_l
        human_ev_exp_m = sf_exp_m
        human_ev_exp_w = sf_exp_w
        human_ev_std = 0.0
        p_good_02_norm = p_good_05_norm = 1.0
        p_blunder_05_norm = p_blunder_08_norm = p_blunder_15_norm = 0.0

    expected_regret_m = max(0.0, sf_exp_m - human_ev_exp_m)

    # 5. 2-Ply Opponent Refutation Check: if a tempting blunder exists, how obvious is the refutation at depth 6?
    opp_refute_gap = 0.0
    opp_refute_obvious = 1.0
    punishable_regret_m = expected_regret_m
    if tempting_blunder_uci:
        try:
            b2 = board.copy(stack=False)
            b2.push_uci(tempting_blunder_uci)
            if not b2.is_game_over():
                info_opp_d6 = engine.analyse(b2, chess.engine.Limit(depth=6))
                # Opponent's perspective at depth 6 vs true deep eval for opponent (= 1 - tempting_blunder_true_exp_m)
                ow, od, _ = _wdl_to_probs(info_opp_d6["wdl"].pov(b2.turn))
                opp_d6_exp = ow + 0.5 * od
                opp_true_exp = 1.0 - tempting_blunder_true_exp_m
                opp_refute_gap = max(0.0, opp_true_exp - opp_d6_exp)
                opp_refute_obvious = float(opp_refute_gap < 0.06)
                # Discount regret when opponent's refutation is hidden beyond depth 6
                punishable_regret_m = expected_regret_m * max(0.25, 1.0 - 2.0 * opp_refute_gap)
        except Exception:
            pass

    regret_sign_white = -sign_mover_to_white
    signed_regret_white = regret_sign_white * expected_regret_m
    signed_punishable_regret_white = regret_sign_white * punishable_regret_m
    signed_blunder08_white = regret_sign_white * p_blunder_08_norm
    signed_only_move_white = regret_sign_white * gap_1_2

    dsc_exp_w = float(rec["dsc_exp_white"])
    dsc_d_w = float(rec["dsc_d_white"])
    lc0_exp_w = float(rec["lc0_exp_white"])
    lc0_d_w = float(rec["lc0_d_white"])

    # Cross-engine disagreement & consensus features
    dsc_sf_disagree_w = dsc_exp_w - sf_exp_w
    lc0_sf_disagree_w = lc0_exp_w - sf_exp_w
    lc0_dsc_disagree_w = lc0_exp_w - dsc_exp_w
    consensus_exp_w = (sf_exp_w + lc0_exp_w + dsc_exp_w) / 3.0
    engine_spread_exp = max(sf_exp_w, lc0_exp_w, dsc_exp_w) - min(sf_exp_w, lc0_exp_w, dsc_exp_w)

    tt_mover = float(rec["is_time_trouble_mover"])
    log_clk_mover = float(rec["log_clk_mover"])
    clk_ratio = float(rec["clk_ratio_log_white"])
    sf_adv = sf_exp_w - 0.5
    lc0_adv = lc0_exp_w - 0.5
    hidden_only = gap_1_2 * (1.0 - p_good_05_norm)

    out = {
        **board_feats,
        # Shallow d6 & medium d12 SF
        "sf_d6_w_white": d6_w,
        "sf_d6_d_white": d6_d,
        "sf_d6_l_white": d6_l,
        "sf_d6_cp_white": d6_cp_w,
        "sf_d6_exp_white": d6_exp_w,
        "sf_d12_w_white": d12_w,
        "sf_d12_d_white": d12_d,
        "sf_d12_l_white": d12_l,
        "sf_d12_cp_white": d12_cp_w,
        "sf_d12_exp_white": d12_exp_w,
        # Deep SF
        "sf_w_white": sf_w,
        "sf_d_white": sf_d,
        "sf_l_white": sf_l,
        "sf_cp_white": sf_cp_w,
        "sf_cp_abs": abs(sf_cp_w),
        "sf_exp_white": sf_exp_w,
        "sf_exp_mover": sf_exp_m,
        "sf_deep_depth": float(deep_depth),
        # Multi-depth discrepancies (shallow -> medium -> deep)
        "sf_d12_minus_d6_mover": d12_exp_m - d6_exp_m,
        "sf_deep_minus_d12_mover": sf_exp_m - d12_exp_m,
        "sf_depth_gap_exp_mover": sf_exp_m - d6_exp_m,
        "sf_depth_gap_exp_white": sf_exp_w - d6_exp_w,
        "sf_depth_gap_abs": abs(sf_exp_m - d6_exp_m),
        "sf_d6_agrees_best": float(d6_best_uci == pv_best_uci and pv_best_uci != ""),
        "sf_d12_agrees_best": float(d12_best_uci == pv_best_uci and pv_best_uci != ""),
        # MultiPV sharpness
        "sf_gap_1_2": gap_1_2,
        "sf_gap_1_3": gap_1_3,
        "sf_gap_1_5": gap_1_5,
        "sf_num_good_02": num_good_02,
        "sf_num_good_05": num_good_05,
        "sf_is_only_move": is_only_move,
        "signed_only_move_white": signed_only_move_white,
        # DSC-150M human policy regret
        "human_covered_mass": covered_mass,
        "human_ev_w_white": human_ev_w,
        "human_ev_d_white": human_ev_d,
        "human_ev_l_white": human_ev_l,
        "human_ev_exp_white": human_ev_exp_w,
        "human_ev_exp_mover": human_ev_exp_m,
        "human_ev_std": human_ev_std,
        "expected_regret_mover": expected_regret_m,
        "signed_regret_white": signed_regret_white,
        "human_ev_minus_sf_exp_white": human_ev_exp_w - sf_exp_w,
        "p_human_finds_best": p_finds_best,
        "p_human_good_02": p_good_02_norm,
        "p_human_good_05": p_good_05_norm,
        "p_human_blunder_05": p_blunder_05_norm,
        "p_human_blunder_08": p_blunder_08_norm,
        "p_human_blunder_15": p_blunder_15_norm,
        "signed_blunder08_white": signed_blunder08_white,
        "human_worst_likely_drop": worst_likely_drop,
        # 2-ply opponent refutation
        "opp_refute_gap": opp_refute_gap,
        "opp_refute_obvious": opp_refute_obvious,
        "punishable_regret_mover": punishable_regret_m,
        "signed_punishable_regret_white": signed_punishable_regret_white,
        # Cross-engine (Stockfish vs Lc0 vs DSC-150M)
        "dsc_sf_disagree_white": dsc_sf_disagree_w,
        "dsc_sf_disagree_abs": abs(dsc_sf_disagree_w),
        "dsc_d_minus_sf_d": dsc_d_w - sf_d,
        "lc0_sf_disagree_white": lc0_sf_disagree_w,
        "lc0_sf_disagree_abs": abs(lc0_sf_disagree_w),
        "lc0_d_minus_sf_d": lc0_d_w - sf_d,
        "lc0_dsc_disagree_white": lc0_dsc_disagree_w,
        "lc0_dsc_disagree_abs": abs(lc0_dsc_disagree_w),
        "lc0_agrees_sf_best": float(lc0_best_uci == pv_best_uci and pv_best_uci != ""),
        "lc0_dsc_agrees_top1": float(lc0_best_uci == rec.get("dsc_top1_uci", "") and lc0_best_uci != ""),
        "p_human_plays_lc0_best": p_plays_lc0,
        "consensus_exp_white": consensus_exp_w,
        "engine_spread_exp": engine_spread_exp,
        # High-signal interactions
        "regret_x_tt_white": signed_regret_white * tt_mover,
        "punish_regret_x_tt_white": signed_punishable_regret_white * tt_mover,
        "regret_x_inv_logclk_white": signed_regret_white / (1.0 + log_clk_mover),
        "regret_x_inv_elo_white": signed_regret_white * max(0.0, (2850.0 - float(rec["elo_mover"])) / 400.0),
        "sf_adv_x_clk_ratio": sf_adv * clk_ratio,
        "lc0_adv_x_clk_ratio": lc0_adv * clk_ratio,
        "sf_adv_x_elo_diff": sf_adv * (float(rec["elo_diff_white"]) / 200.0),
        "only_move_x_tt_white": signed_only_move_white * tt_mover,
        "sf_draw_x_queenless": sf_d * board_feats["queenless"],
        "sf_draw_x_opp_bishops": sf_d * board_feats["opp_color_bishops"],
        "lc0_draw_x_opp_bishops": lc0_d_w * board_feats["opp_color_bishops"],
        "hidden_only_move_score": hidden_only,
        "signed_hidden_only_move_white": regret_sign_white * hidden_only,
        "regret_x_blitz": expected_regret_m * float(rec["tc_is_blitz"]),
        "sf_best_move_uci": pv_best_uci,
        "sf_d6_best_uci": d6_best_uci,
        "sf_d12_best_uci": d12_best_uci,
    }
    return out


def _worker_main(
    wid: int,
    items: list[tuple[int, dict[str, Any]]],
    sf_path: str,
    deep_nodes: int,
    cand_nodes: int,
    out_path: str,
) -> None:
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
    rows: list[dict[str, Any]] = []
    try:
        for orig_idx, rec in items:
            res = evaluate_one_position_v2(engine, rec, deep_nodes=deep_nodes, cand_nodes=cand_nodes)
            res["_orig_idx"] = orig_idx
            rows.append(res)
    finally:
        try:
            engine.quit()
        except Exception:
            pass
    pd.DataFrame(rows).to_parquet(out_path, index=False)


def process_shard(
    df: pd.DataFrame,
    sf_path: str,
    workers: int,
    deep_nodes: int,
    cand_nodes: int,
) -> pd.DataFrame:
    cols_needed = [
        "moves_before_uci",
        "dsc_top_moves_json",
        "dsc_top1_uci",
        "dsc_exp_white",
        "dsc_d_white",
        "lc0_exp_white",
        "lc0_d_white",
        "lc0_best_move_uci",
        "is_time_trouble_mover",
        "log_clk_mover",
        "clk_ratio_log_white",
        "elo_mover",
        "elo_diff_white",
        "tc_is_blitz",
    ]
    records = df[cols_needed].to_dict(orient="records")
    n = len(records)
    nw = min(workers, max(1, n))
    shards: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(nw)]
    for i, r in enumerate(records):
        shards[i % nw].append((i, r))

    ctx = mp.get_context("spawn")
    tmp_paths = [f"/tmp/sf_v2_{os.getpid()}_{w}.parquet" for w in range(nw)]
    procs: list[mp.Process] = []
    t0 = time.time()
    for w in range(nw):
        p = ctx.Process(target=_worker_main, args=(w, shards[w], sf_path, deep_nodes, cand_nodes, tmp_paths[w]))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"SF worker exited with {p.exitcode}")

    dfs = [pd.read_parquet(tp) for tp in tmp_paths]
    for tp in tmp_paths:
        try:
            os.remove(tp)
        except OSError:
            pass
    sf_df = pd.concat(dfs, ignore_index=True).sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    elapsed = time.time() - t0
    print(f"  [SF19 {deep_nodes}n x{nw}] {n} pos in {elapsed:.1f}s ({n / max(elapsed, 1e-6):.1f} pos/s)", flush=True)
    return pd.concat([df.reset_index(drop=True), sf_df], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gcs-prefix", default="gs://claudetests-482301-human-eval-bar/v2")
    parser.add_argument("--sf-path", default="/tmp/bin/stockfish19")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/cpu_work"))
    parser.add_argument("--shards", type=str, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 32) - 2))
    parser.add_argument("--deep-nodes", type=int, default=250000)
    parser.add_argument("--cand-nodes", type=int, default=60000)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    shard_ids = [int(x.strip()) for x in args.shards.split(",") if x.strip()]

    for sid in shard_ids:
        out_uri = f"{args.gcs_prefix}/full_done/shard_{sid:03d}.parquet"
        if gcs_exists(out_uri):
            print(f"[Shard {sid:03d}] Already exists at {out_uri}, skipping.", flush=True)
            continue

        in_uri = f"{args.gcs_prefix}/gpu_done/shard_{sid:03d}.parquet"
        # Wait up to 40 min for GPU shard if launched in parallel
        waited = 0
        while not gcs_exists(in_uri):
            if waited % 60 == 0:
                print(f"[Shard {sid:03d}] Waiting for {in_uri} ({waited}s)...", flush=True)
            time.sleep(15)
            waited += 15
            if waited > 2400:
                raise TimeoutError(f"Timed out waiting for {in_uri}")

        local_in = args.work_dir / f"gpu_{sid:03d}.parquet"
        local_out = args.work_dir / f"full_{sid:03d}.parquet"
        subprocess.run(["gcloud", "storage", "cp", in_uri, str(local_in)], check=True)
        df = pd.read_parquet(local_in)
        full = process_shard(df, args.sf_path, args.workers, args.deep_nodes, args.cand_nodes)
        full.to_parquet(local_out, index=False)
        subprocess.run(["gcloud", "storage", "cp", str(local_out), out_uri], check=True)
        print(f"[Shard {sid:03d}] Uploaded {len(full)} rows x {full.shape[1]} cols to {out_uri}", flush=True)
        try:
            local_in.unlink(missing_ok=True)
            local_out.unlink(missing_ok=True)
        except OSError:
            pass

    print("ALL ASSIGNED CPU SHARDS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
