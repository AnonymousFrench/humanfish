"""Re-score and enrich all curated HumanFish game traces with leak-free ensembles, strictly causal clocks,
exact DSC-150M candidate arrow probabilities, 2-ordering Shapley waterfalls, and previewable PVs."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import joblib
import lightgbm as lgb
import numpy as np
import torch
from catboost import CatBoostClassifier

from clock_utils import compute_clock_features, infer_time_control_causal
from cpu_worker import evaluate_one_position_v2
from train_v2 import TabularResMLP, TemperatureCalibrator, apply_blend


def _wdl_probs(wdl_obj: chess.engine.Wdl) -> tuple[float, float, float]:
    w, d, l = wdl_obj.wins / 1000.0, wdl_obj.draws / 1000.0, wdl_obj.losses / 1000.0
    s = w + d + l
    return (w / s, d / s, l / s) if s > 0 else (0.333, 0.334, 0.333)


def _score_cp(score_obj: chess.engine.Score, clip: float = 1500.0) -> float:
    cp = score_obj.score(mate_score=int(clip))
    return float(max(-clip, min(clip, cp if cp is not None else 0)))


def pv_to_steps(board: chess.Board, pv_moves: list[chess.Move], max_plies: int = 4) -> list[dict[str, str]]:
    b = board.copy(stack=False)
    steps: list[dict[str, str]] = []
    for mv in pv_moves[:max_plies]:
        if mv not in b.legal_moves:
            break
        san = b.san(mv)
        b.push(mv)
        steps.append({"uci": mv.uci(), "san": san, "fen": b.fen()})
    return steps


def classify_driver(
    board_d: float,
    elo_d: float,
    clk_d: float,
    total_d: float,
    cands: list[dict[str, Any]],
    lc0_sf_gap: float,
    hidden_only: float,
) -> tuple[str, str]:
    if abs(total_d) < 0.04:
        return "Aligned", "Stockfish and HumanFish broadly agree here."

    tempting_err = max(
        (c["drop_mover"] for c in cands if c["prob"] >= 0.12 and c["drop_mover"] >= 0.05),
        default=0.0,
    )
    parts = [
        ("Clock pressure", abs(clk_d), clk_d),
        ("Rating gap", abs(elo_d), elo_d),
        ("Board practicality", abs(board_d), board_d),
    ]
    parts.sort(key=lambda x: -x[1])
    top_name, _, _ = parts[0]

    if top_name == "Clock pressure" and abs(clk_d) >= 0.55 * (abs(board_d) + abs(elo_d) + abs(clk_d)):
        return "Clock pressure dominant", "Most of the divergence comes from the clock imbalance."
    if top_name == "Rating gap" and abs(elo_d) >= 0.50 * (abs(board_d) + abs(elo_d) + abs(clk_d)):
        return "Rating gap dominant", "Driven primarily by the Elo strength gap in an unbalanced fight."
    if tempting_err >= 0.07 or hidden_only >= 0.08:
        return "Immediate trap / only-move", "Natural GM candidates lose significant eval compared to Stockfish's best move."
    if abs(lc0_sf_gap) >= 0.06:
        return "Engine split (Lc0 vs SF19)", "Leela and Stockfish disagree on practical compensation or fortress chances."
    if abs(board_d) >= 0.05 and abs(clk_d) >= 0.04:
        return "Board practicality + clock", "Both structural conversion difficulty and clock pressure pull away from Stockfish."
    return "Long-term conversion / positional", "No single 1-move trap; practical conversion/fortress odds diverge over the full game."


def reconstruct_clocks(frames: list[dict[str, Any]], initial_s: float) -> tuple[list[float | None], list[float | None]]:
    max_ply = max(int(f["ply"]) for f in frames)
    n_moves = max_ply // 2 + 2
    w_clks: list[float | None] = [None] * n_moves
    b_clks: list[float | None] = [None] * n_moves
    for i in range(min(4, n_moves)):
        w_clks[i] = float(initial_s)
        b_clks[i] = float(initial_s)
    for f in frames:
        p = int(f["ply"])
        mi = p // 2
        diag = f.get("diagnostics", {})
        cw = diag.get("clk_white_s")
        cb = diag.get("clk_black_s")
        if p % 2 == 0:
            if mi - 1 >= 0:
                if cw is not None:
                    w_clks[mi - 1] = float(cw)
                if cb is not None:
                    b_clks[mi - 1] = float(cb)
        else:
            if cw is not None and mi < n_moves:
                w_clks[mi] = float(cw)
            if cb is not None and mi - 1 >= 0:
                b_clks[mi - 1] = float(cb)
    return w_clks, b_clks


def dsc_to_feats(pred: Any, is_white: bool) -> tuple[dict[str, Any], list[tuple[str, float]]]:
    w_m, d_m, l_m = float(pred.wdl.win), float(pred.wdl.draw), float(pred.wdl.loss)
    dw, dd, dl = (w_m, d_m, l_m) if is_white else (l_m, d_m, w_m)
    mv_items = sorted(pred.moves.items(), key=lambda kv: -kv[1])
    probs = [float(p) for _, p in mv_items if p > 0.0]
    ent = -sum(p * math.log(p + 1e-12) for p in probs)
    top5 = [(u, float(p)) for u, p in mv_items[:5]]
    feats = {
        "dsc_w_white": dw,
        "dsc_d_white": dd,
        "dsc_l_white": dl,
        "dsc_exp_white": dw + 0.5 * dd,
        "dsc_exp_mover": w_m + 0.5 * d_m,
        "dsc_entropy": ent,
        "dsc_eff_moves": math.exp(ent),
        "dsc_top1_p": top5[0][1] if len(top5) >= 1 else 0.0,
        "dsc_top2_p": top5[1][1] if len(top5) >= 2 else 0.0,
        "dsc_top3_p": top5[2][1] if len(top5) >= 3 else 0.0,
        "dsc_top1_minus_top2": (top5[0][1] - top5[1][1]) if len(top5) >= 2 else (top5[0][1] if top5 else 0.0),
        "dsc_top5_mass": sum(p for _, p in top5),
        "dsc_top1_uci": top5[0][0] if top5 else "",
        "dsc_top_moves_json": json.dumps(top5),
    }
    return feats, top5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--bin-dir", type=Path, default=Path("/tmp/bin"))
    parser.add_argument("--traces-in", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from chessds_dsc import DSC

    bundle = joblib.load(args.models_dir / "supergm_v2_full_bundle.joblib")
    cols_full = bundle["feature_cols_full"]
    cols_bo = bundle["feature_cols_board_only"]
    lgb_full = [lgb.Booster(model_str=s) for s in bundle["lgb_full_str"]]
    lgb_bo = [lgb.Booster(model_str=s) for s in bundle["lgb_bo_str"]]
    cb_full = CatBoostClassifier()
    cb_full.load_model(str(args.models_dir / "catboost_full.cbm"))
    cb_bo = CatBoostClassifier()
    cb_bo.load_model(str(args.models_dir / "catboost_board_only.cbm"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_mlp(art: dict[str, Any]) -> tuple[TabularResMLP, Any]:
        m = TabularResMLP(art["in_dim"], hidden=256, n_blocks=3, dropout=0.18).to(device)
        m.load_state_dict(art["state_dict"])
        m.eval()
        return m, art["scaler"]

    mlp_full, sc_full = _load_mlp(bundle["mlp_full"])
    mlp_bo, sc_bo = _load_mlp(bundle["mlp_bo"])

    cal_full = TemperatureCalibrator()
    cal_full.temp = float(bundle["cal_full_temp"])
    cal_full.bias = np.array(bundle["cal_full_bias"], dtype=np.float64)
    w_full = np.array(bundle["blend_weights_full"], dtype=np.float64)

    cal_bo = TemperatureCalibrator()
    cal_bo.temp = float(bundle["cal_bo_temp"])
    cal_bo.bias = np.array(bundle["cal_bo_bias"], dtype=np.float64)
    w_bo = np.array(bundle["blend_weights_bo"], dtype=np.float64)

    def _predict(row: dict[str, Any], use_clocks: bool) -> tuple[float, float, float]:
        cols = cols_full if use_clocks else cols_bo
        lgbs = lgb_full if use_clocks else lgb_bo
        cb = cb_full if use_clocks else cb_bo
        mlp, sc = (mlp_full, sc_full) if use_clocks else (mlp_bo, sc_bo)
        w = w_full if use_clocks else w_bo
        cal = cal_full if use_clocks else cal_bo
        x = np.array([[float(row[c]) for c in cols]], dtype=np.float32)
        p_lgb = sum(b.predict(x) for b in lgbs) / len(lgbs)
        p_cb = cb.predict_proba(x)
        xm = np.clip(sc.transform(x), -10.0, 10.0).astype(np.float32)
        with torch.inference_mode():
            p_mlp = torch.softmax(mlp(torch.from_numpy(xm).to(device)), dim=1).cpu().numpy()
        p = apply_blend([p_lgb, p_cb, p_mlp], w, cal)[0]
        return float(p[2]), float(p[1]), float(p[0])

    dsc = DSC.load(checkpoint_path=args.bin_dir / "dsc-150m-v1.safetensors", device="cuda")
    lc0 = chess.engine.SimpleEngine.popen_uci(
        [str(args.bin_dir / "lc0-cuda"), f"--weights={args.bin_dir / 'lc0_net.pb.gz'}", "--backend=cuda-fp16", "--threads=2", "--minibatch-size=64"]
    )
    lc0.configure({"UCI_ShowWDL": True})
    sf = chess.engine.SimpleEngine.popen_uci(str(args.bin_dir / "stockfish19"))
    sf.configure({"Threads": 8, "Hash": 256, "UCI_ShowWDL": True})

    traces = json.loads(args.traces_in.read_text())
    t0 = time.time()

    import cpu_worker as cw

    try:
        for gi, tr in enumerate(traces):
            meta = tr["meta"]
            frames = tr["frames"]
            we, be = float(meta["white_elo"]), float(meta["black_elo"])
            avg_elo = 0.5 * (we + be)
            tc_str = meta.get("tc_category", "classical")
            if tc_str not in ("classical", "rapid", "blitz"):
                tc_str = "classical"
            init_s = float(meta.get("tc_initial_s", 5400.0))
            tc_hdr = str(meta.get("time_control") or "")
            w_clks, b_clks = reconstruct_clocks(frames, initial_s=init_s)

            prev_uci = ""
            for f in frames:
                board = chess.Board(f["fen"])
                is_white = board.turn == chess.WHITE
                ply = int(f["ply"])
                fullmove = int(f["fullmove"])
                f["prev_move_uci"] = prev_uci
                prev_uci = f.get("played_uci", "")

                # Strictly causal clock features for this ply
                tc_c = infer_time_control_causal(tc_hdr, w_clks, b_clks, ply=ply, is_white_to_move=is_white)
                clk_f = compute_clock_features(ply=ply, is_white_to_move=is_white, white_clks=w_clks, black_clks=b_clks, tc=tc_c)

                # 1. Actual-Elo DSC-150M prediction (full move probability dict for exact arrow probs!)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred_act = dsc.predict(board, white_elo=we, black_elo=be, time_control=tc_str, rating_system="fide")
                dsc_act, top5_act = dsc_to_feats(pred_act, is_white)

                # 2. Lc0 200-node eval + 4-ply PV
                info_l = lc0.analyse(board, chess.engine.Limit(nodes=200))
                lc0_pv_moves = info_l.get("pv", [])
                lc0_pv_steps = pv_to_steps(board, lc0_pv_moves, max_plies=4)
                lw, ld, ll = _wdl_probs(info_l["wdl"].white())
                l_exp_w = lw + 0.5 * ld
                l_exp_m = l_exp_w if is_white else (1.0 - l_exp_w)
                lc0_cp = round(_score_cp(info_l["score"].white()), 1)
                lc0_best_uci = lc0_pv_moves[0].uci() if lc0_pv_moves else ""

                # 3. Full Stockfish 19 features at actual Elos + causal clocks
                rec_act: dict[str, Any] = {
                    "moves_before_uci": "",
                    "white_elo": we, "black_elo": be, "avg_elo": avg_elo,
                    "elo_diff_white": we - be,
                    "elo_mover": we if is_white else be,
                    "elo_opp": be if is_white else we,
                    "elo_diff_mover": (we - be) if is_white else (be - we),
                    "ply": float(ply), "fullmove": float(fullmove), "is_white_to_move": float(is_white),
                    **clk_f,
                    **dsc_act,
                    "lc0_w_white": lw, "lc0_d_white": ld, "lc0_l_white": ll,
                    "lc0_exp_white": l_exp_w, "lc0_exp_mover": l_exp_m,
                    "lc0_cp_white": lc0_cp, "lc0_depth": float(info_l.get("depth", 8)),
                    "lc0_best_move_uci": lc0_best_uci,
                }
                orig_rep = cw.replay_board
                cw.replay_board = lambda _: board.copy(stack=False)
                try:
                    sf_act = evaluate_one_position_v2(sf, rec_act, deep_nodes=180000, cand_nodes=45000)
                finally:
                    cw.replay_board = orig_rep
                rec_act.update(sf_act)

                wt_w, wt_d, wt_b = _predict(rec_act, use_clocks=True)
                bo_w, bo_d, bo_b = _predict(rec_act, use_clocks=False)

                # 4. Counterfactual Equal-Elo record (both Board-Only and With-Time for exact 2-ordering Shapley!)
                if abs(we - be) >= 5.0:
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        pred_eq = dsc.predict(board, white_elo=avg_elo, black_elo=avg_elo, time_control=tc_str, rating_system="fide")
                    dsc_eq, _ = dsc_to_feats(pred_eq, is_white)
                    rec_eq = dict(rec_act)
                    rec_eq.update({
                        "white_elo": avg_elo, "black_elo": avg_elo, "avg_elo": avg_elo,
                        "elo_diff_white": 0.0, "elo_mover": avg_elo, "elo_opp": avg_elo, "elo_diff_mover": 0.0,
                        **dsc_eq,
                    })
                    cw.replay_board = lambda _: board.copy(stack=False)
                    try:
                        sf_eq = evaluate_one_position_v2(sf, rec_eq, deep_nodes=120000, cand_nodes=35000)
                    finally:
                        cw.replay_board = orig_rep
                    rec_eq.update(sf_eq)
                else:
                    rec_eq = rec_act

                eq_bo_w, eq_bo_d, _ = _predict(rec_eq, use_clocks=False)
                eq_wt_w, eq_wt_d, _ = _predict(rec_eq, use_clocks=True)

                sf_exp = float(rec_act["sf_exp_white"])
                wt_exp = wt_w + 0.5 * wt_d
                bo_exp = bo_w + 0.5 * bo_d
                eq_bo_exp = eq_bo_w + 0.5 * eq_bo_d
                eq_wt_exp = eq_wt_w + 0.5 * eq_wt_d

                # Exact 2-ordering Shapley attribution for {Rating Gap, Clock Pressure} on top of equal-Elo board baseline
                board_d = eq_bo_exp - sf_exp
                elo_d = 0.5 * ((bo_exp - eq_bo_exp) + (wt_exp - eq_wt_exp))
                clk_d = 0.5 * ((eq_wt_exp - eq_bo_exp) + (wt_exp - bo_exp))
                tot_d = wt_exp - sf_exp

                # 5. Stockfish 4-ply PV + exact DSC-150M probability on ALL candidate arrows (ZERO hardcoded 0.01!)
                info_sf = sf.analyse(board, chess.engine.Limit(nodes=100000))
                sf_pv_moves = info_sf.get("pv", [])
                sf_pv_steps = pv_to_steps(board, sf_pv_moves, max_plies=4)
                sf_best_uci = sf_pv_moves[0].uci() if sf_pv_moves else rec_act.get("sf_best_move_uci", "")
                sf_wm, sf_dm, _ = _wdl_probs(info_sf["wdl"].pov(board.turn))
                sf_exp_m = sf_wm + 0.5 * sf_dm

                top_san = []
                for u, pr in top5_act:
                    try:
                        sn = board.san(chess.Move.from_uci(u))
                    except Exception:
                        sn = u
                    top_san.append({"uci": u, "san": sn, "prob": round(pr, 4)})

                raw_top = list(top_san[:4])
                seen_ucis = {m["uci"] for m in raw_top}
                if sf_best_uci and sf_best_uci not in seen_ucis:
                    try:
                        bsan = board.san(chess.Move.from_uci(sf_best_uci))
                    except Exception:
                        bsan = sf_best_uci
                    exact_p = float(pred_act.moves.get(sf_best_uci, 0.0))
                    raw_top.append({"uci": sf_best_uci, "san": bsan, "prob": round(exact_p, 4)})

                cands: list[dict[str, Any]] = []
                for m in raw_top:
                    uci = m["uci"]
                    try:
                        mv = chess.Move.from_uci(uci)
                        if mv not in board.legal_moves:
                            continue
                        ic = sf.analyse(board, chess.engine.Limit(nodes=45000), root_moves=[mv])
                        cw_w, cd_w, _ = _wdl_probs(ic["wdl"].white())
                        cw_m, cd_m, _ = _wdl_probs(ic["wdl"].pov(board.turn))
                        exp_m = cw_m + 0.5 * cd_m
                        exp_w = cw_w + 0.5 * cd_w
                        cp_w = _score_cp(ic["score"].white())
                        drop = max(0.0, sf_exp_m - exp_m)
                        grade = "best" if drop <= 0.02 else ("inaccuracy" if drop <= 0.07 else "blunder")
                        b_after = board.copy(stack=False)
                        b_after.push(mv)
                        ref_pv = pv_to_steps(b_after, ic.get("pv", [])[1:], max_plies=3)
                        cands.append({
                            "uci": uci,
                            "san": m["san"],
                            "prob": round(float(m["prob"]), 4),
                            "is_sf_best": (uci == sf_best_uci),
                            "is_played": (uci == f.get("played_uci", "")),
                            "cp_white": round(cp_w, 1),
                            "exp_white": round(exp_w, 4),
                            "drop_mover": round(drop, 4),
                            "grade": grade,
                            "after_fen": b_after.fen(),
                            "refutation": ref_pv,
                        })
                    except Exception:
                        continue

                tempting = [c for c in cands if c["prob"] >= 0.10 and c["drop_mover"] >= 0.04]
                if tempting:
                    t_mv = max(tempting, key=lambda c: c["prob"])
                    human_line_label = f"Tempting GM move ({int(round(t_mv['prob']*100))}% prob, -{t_mv['drop_mover']*100:.0f} pp)"
                    human_steps = [{"uci": t_mv["uci"], "san": t_mv["san"], "fen": t_mv["after_fen"]}] + t_mv["refutation"][:3]
                    human_line_cp = t_mv["cp_white"]
                else:
                    human_line_label = "Likely GM continuation (DSC-150M)"
                    b_roll = board.copy(stack=False)
                    human_steps = []
                    for step_i in range(4):
                        if b_roll.is_game_over():
                            break
                        if step_i == 0 and top5_act:
                            top_u = top5_act[0][0]
                        else:
                            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                                pr = dsc.predict(b_roll, white_elo=we, black_elo=be, time_control=tc_str, rating_system="fide")
                            if not pr.moves:
                                break
                            top_u = max(pr.moves.items(), key=lambda kv: kv[1])[0]
                        mv_r = chess.Move.from_uci(top_u)
                        if mv_r not in b_roll.legal_moves:
                            break
                        san_r = b_roll.san(mv_r)
                        b_roll.push(mv_r)
                        human_steps.append({"uci": top_u, "san": san_r, "fen": b_roll.fen()})
                    if human_steps and not b_roll.is_game_over():
                        i_end = sf.analyse(b_roll, chess.engine.Limit(nodes=40000))
                        human_line_cp = round(_score_cp(i_end["score"].white()), 1)
                    else:
                        human_line_cp = round(rec_act["sf_cp_white"], 1)

                best_san = ""
                if sf_best_uci:
                    try:
                        best_san = board.san(chess.Move.from_uci(sf_best_uci))
                    except Exception:
                        best_san = sf_best_uci

                # Update frame predictions & diagnostics with retrained leak-free models!
                f["human"] = {"white": round(wt_w, 4), "draw": round(wt_d, 4), "black": round(wt_b, 4), "expected_score": round(wt_exp, 4)}
                f["human_no_clock"] = {"white": round(bo_w, 4), "draw": round(bo_d, 4), "black": round(bo_b, 4), "expected_score": round(bo_exp, 4)}
                f["stockfish"] = {
                    "white": round(rec_act["sf_w_white"], 4), "draw": round(rec_act["sf_d_white"], 4), "black": round(rec_act["sf_l_white"], 4),
                    "expected_score": round(sf_exp, 4), "cp_white": round(rec_act["sf_cp_white"], 1),
                    "best_move_san": best_san, "best_move_uci": sf_best_uci,
                }
                f["lc0"] = {"white": round(lw, 4), "draw": round(ld, 4), "black": round(ll, 4), "expected_score": round(l_exp_w, 4), "cp_white": lc0_cp}
                f["dsc"] = {"white": round(dsc_act["dsc_w_white"], 4), "draw": round(dsc_act["dsc_d_white"], 4), "black": round(dsc_act["dsc_l_white"], 4), "expected_score": round(dsc_act["dsc_exp_white"], 4)}
                f["diagnostics"] = {
                    "expected_regret_mover": round(rec_act["expected_regret_mover"], 4),
                    "p_human_finds_best": round(rec_act["p_human_finds_best"], 4),
                    "p_human_good_05": round(rec_act["p_human_good_05"], 4),
                    "p_human_blunder_08": round(rec_act["p_human_blunder_08"], 4),
                    "sf_gap_1_2": round(rec_act["sf_gap_1_2"], 4),
                    "hidden_only_move_score": round(rec_act["hidden_only_move_score"], 4),
                    "sf_depth_gap_abs": round(rec_act["sf_depth_gap_abs"], 4),
                    "opp_refute_gap": round(rec_act["opp_refute_gap"], 4),
                    "lc0_sf_disagree_white": round(rec_act["lc0_sf_disagree_white"], 4),
                    "top_human_moves": top_san,
                    "clk_white_s": round(clk_f["clk_white_s"], 1),
                    "clk_black_s": round(clk_f["clk_black_s"], 1),
                    "moves_to_40": int(clk_f["moves_to_40"]),
                }

                tag, summary = classify_driver(
                    board_d=board_d,
                    elo_d=elo_d,
                    clk_d=clk_d,
                    total_d=tot_d,
                    cands=cands,
                    lc0_sf_gap=float(rec_act["lc0_sf_disagree_white"]),
                    hidden_only=float(rec_act["hidden_only_move_score"]),
                )
                f["explanation"] = {
                    "driver_tag": tag,
                    "driver_summary": summary,
                    "waterfall": {
                        "sf_exp": round(sf_exp, 4),
                        "eq_elo_board_exp": round(eq_bo_exp, 4),
                        "eq_elo_with_time_exp": round(eq_wt_exp, 4),
                        "actual_elo_board_exp": round(bo_exp, 4),
                        "elo_delta_board_only": round(bo_exp - eq_bo_exp, 4),
                        "with_time_exp": round(wt_exp, 4),
                        "board_delta": round(board_d, 4),
                        "elo_delta": round(elo_d, 4),
                        "clock_delta": round(clk_d, 4),
                        "total_delta": round(tot_d, 4),
                    },
                    "candidates": cands,
                    "lines": {
                        "sf_pv": {"label": "Stockfish 19 best line", "cp_white": round(rec_act["sf_cp_white"], 1), "steps": sf_pv_steps},
                        "human_line": {"label": human_line_label, "cp_white": human_line_cp, "steps": human_steps},
                        "lc0_pv": {"label": "Leela (Lc0) best line", "cp_white": lc0_cp, "steps": lc0_pv_steps},
                    },
                }

            print(f"[{gi+1}/{len(traces)}] Re-scored & enriched {meta['white']} vs {meta['black']} ({len(frames)} plies, elapsed {time.time()-t0:.0f}s)", flush=True)
    finally:
        lc0.quit()
        sf.quit()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(traces))
    print(f"Saved enriched traces to {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
