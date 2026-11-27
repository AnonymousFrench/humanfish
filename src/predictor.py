"""Live inference wrapper for HumanFish (calibrated human chess outcome & move policy)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import chess
import chess.engine
import joblib
import lightgbm as lgb
import numpy as np
from scipy.special import softmax

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "v2"))
from clock_utils import TimeControlInfo
from move_policy import MovePolicyModel
from cpu_worker import evaluate_one_position_v2
from features_core import extract_dsc_summary

DEFAULT_MODEL = BASE_DIR / "artifacts" / "humanfish_cpu_bundle.joblib"
FALLBACK_MODEL = BASE_DIR / "artifacts" / "supergm_v2_cpu_bundle.joblib"
DEFAULT_DSC_WEIGHTS = BASE_DIR / "artifacts" / "v2_bin" / "dsc-150m-v1.safetensors"
DEFAULT_MOVE_POLICY = BASE_DIR / "artifacts" / "humanfish_move_policy.joblib"
FALLBACK_MOVE_POLICY = BASE_DIR / "artifacts" / "move_policy_v2.joblib"
DEFAULT_SF = str(BASE_DIR / "bin" / "stockfish" / "stockfish-linux-x86-64-universal")


def _wdl_probs(wdl_obj: chess.engine.Wdl) -> tuple[float, float, float]:
    w, d, l = wdl_obj.wins / 1000.0, wdl_obj.draws / 1000.0, wdl_obj.losses / 1000.0
    s = w + d + l
    return (w / s, d / s, l / s) if s > 0 else (0.333, 0.334, 0.333)


def _score_cp(score_obj: chess.engine.Score, clip: float = 1500.0) -> float:
    cp = score_obj.score(mate_score=int(clip))
    return float(max(-clip, min(clip, cp if cp is not None else 0)))


def _pv_to_steps(board: chess.Board, pv_moves: list[chess.Move], max_plies: int = 4) -> list[dict[str, str]]:
    b = board.copy(stack=False)
    steps: list[dict[str, str]] = []
    for mv in pv_moves[:max_plies]:
        if mv not in b.legal_moves:
            break
        san = b.san(mv)
        b.push(mv)
        steps.append({"uci": mv.uci(), "san": san, "fen": b.fen()})
    return steps


def _classify_driver(
    board_d: float,
    elo_d: float,
    clk_d: float,
    total_d: float,
    cands: list[dict[str, Any]],
    hidden_only: float,
) -> tuple[str, str]:
    if abs(total_d) < 0.04:
        return "Aligned", "Stockfish and HumanFish broadly agree here."

    tempting_err = max(
        (c["drop_mover"] for c in cands if c["prob"] >= 0.12 and c["drop_mover"] >= 0.05),
        default=0.0,
    )
    parts = [
        ("Clock pressure", abs(clk_d)),
        ("Rating gap", abs(elo_d)),
        ("Board practicality", abs(board_d)),
    ]
    parts.sort(key=lambda x: -x[1])
    top_name = parts[0][0]
    denom = abs(board_d) + abs(elo_d) + abs(clk_d) + 1e-6

    if top_name == "Clock pressure" and abs(clk_d) >= 0.55 * denom:
        return "Clock pressure dominant", "Most of the divergence comes from the clock imbalance."
    if top_name == "Rating gap" and abs(elo_d) >= 0.50 * denom:
        return "Rating gap dominant", "Driven primarily by the Elo rating gap in a sharp fight."
    if tempting_err >= 0.07 or hidden_only >= 0.08:
        return "Immediate trap / only-move", "Natural GM candidates lose significant eval compared to Stockfish's best move."
    if abs(board_d) >= 0.05 and abs(clk_d) >= 0.04:
        return "Board practicality + clock", "Both structural conversion difficulty and clock pressure pull away from Stockfish."
    return "Long-term conversion / positional", "No single 1-move trap; practical conversion/fortress odds diverge over the full game."


class HumanFishPredictor:
    """Runs DSC-150M + Stockfish 19 (d6/d12/deep + 2-ply refutation) + calibrated v2 LightGBM ensembles."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        dsc_weights: Path = DEFAULT_DSC_WEIGHTS,
        sf_path: str = DEFAULT_SF,
        sf_threads: int = 2,
        move_policy_path: Path = DEFAULT_MOVE_POLICY,
    ) -> None:
        from chessds_dsc import DSC

        resolved_model = model_path if model_path.exists() else FALLBACK_MODEL
        bundle = joblib.load(resolved_model)
        self.feature_cols: list[str] = bundle["feature_cols"]
        self.boosters: list[lgb.Booster] = [lgb.Booster(model_str=s) for s in bundle["boosters_str"]]
        self.cal_temp: float = float(bundle["calibrator_temp"])
        self.cal_bias: np.ndarray = np.array(bundle["calibrator_bias"], dtype=np.float64)

        self.nc_feature_cols: list[str] = bundle["no_clock_feature_cols"]
        self.nc_boosters: list[lgb.Booster] = [lgb.Booster(model_str=s) for s in bundle["no_clock_boosters_str"]]
        self.nc_cal_temp: float = float(bundle["no_clock_calibrator_temp"])
        self.nc_cal_bias: np.ndarray = np.array(bundle["no_clock_calibrator_bias"], dtype=np.float64)

        if dsc_weights.exists():
            self.dsc = DSC.load(checkpoint_path=dsc_weights, device="cpu")
        else:
            self.dsc = DSC.load("dsc-150m", device="cpu")

        self.engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        self.engine.configure({"Threads": sf_threads, "Hash": 64, "UCI_ShowWDL": True})
        resolved_mp = move_policy_path if move_policy_path.exists() else FALLBACK_MOVE_POLICY
        self.move_policy: MovePolicyModel | None = (
            MovePolicyModel.load(resolved_mp) if resolved_mp.exists() else None
        )

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:
            pass

    def _predict_calibrated(self, row: dict[str, Any], use_clocks: bool = True) -> tuple[float, float, float]:
        cols = self.feature_cols if use_clocks else self.nc_feature_cols
        boosters = self.boosters if use_clocks else self.nc_boosters
        temp = self.cal_temp if use_clocks else self.nc_cal_temp
        bias = self.cal_bias if use_clocks else self.nc_cal_bias
        x = np.array([[float(row[c]) for c in cols]], dtype=np.float32)
        raw = np.zeros((1, 3), dtype=np.float64)
        for b in boosters:
            raw += b.predict(x) / len(boosters)
        p = np.clip(raw, 1e-5, 1.0 - 1e-5)
        p = p / p.sum(axis=1, keepdims=True)
        cal = softmax(np.log(p) / temp + bias[None, :], axis=1)[0]
        return float(cal[2]), float(cal[1]), float(cal[0])

    def evaluate_position(
        self,
        board: chess.Board,
        white_elo: int = 2750,
        black_elo: int = 2750,
        clk_white_s: float = 3600.0,
        clk_black_s: float = 3600.0,
        tc: TimeControlInfo | None = None,
        think_prev_white_s: float = 30.0,
        think_prev_black_s: float = 30.0,
        ply: int | None = None,
        deep_nodes: int = 120000,
        include_lines: bool = True,
        played_uci: str = "",
    ) -> dict[str, Any]:
        if tc is None:
            tc = TimeControlInfo(initial_s=5400.0, increment_s=30.0, has_move40_bonus=True, category="classical")

        is_white = board.turn == chess.WHITE
        if ply is None:
            ply = len(board.move_stack) if board.move_stack else max(0, (board.fullmove_number - 1) * 2 + (0 if is_white else 1))
        fullmove = ply // 2 + 1

        clk_w = max(0.0, float(clk_white_s))
        clk_b = max(0.0, float(clk_black_s))
        clk_m = clk_w if is_white else clk_b
        clk_o = clk_b if is_white else clk_w
        think_m = think_prev_white_s if is_white else think_prev_black_s
        think_o = think_prev_black_s if is_white else think_prev_white_s

        moves_to_40 = max(0, 40 - fullmove + 1) if (tc.has_move40_bonus and fullmove <= 40) else 0
        denom = float(moves_to_40) if moves_to_40 > 0 else 20.0
        tt_thresh = 180.0 if tc.category == "classical" else (60.0 if tc.category == "rapid" else 20.0)

        tc_str = tc.category if tc.category in ("classical", "rapid", "blitz") else "classical"
        pred = self.dsc.predict(
            board,
            white_elo=float(white_elo),
            black_elo=float(black_elo),
            time_control=tc_str,
            rating_system="fide",
        )
        dsc_feats, top5 = extract_dsc_summary(pred, is_white_to_move=is_white, top_k=5)

        rec: dict[str, Any] = {
            "moves_before_uci": " ".join(m.uci() for m in board.move_stack),
            "white_elo": float(white_elo),
            "black_elo": float(black_elo),
            "avg_elo": 0.5 * (white_elo + black_elo),
            "elo_diff_white": float(white_elo - black_elo),
            "elo_mover": float(white_elo if is_white else black_elo),
            "elo_opp": float(black_elo if is_white else white_elo),
            "elo_diff_mover": float((white_elo - black_elo) if is_white else (black_elo - white_elo)),
            "ply": float(ply),
            "fullmove": float(fullmove),
            "is_white_to_move": float(is_white),
            "tc_initial_s": tc.initial_s,
            "tc_increment_s": tc.increment_s,
            "tc_has_move40": float(tc.has_move40_bonus),
            "tc_is_classical": float(tc.category == "classical"),
            "tc_is_rapid": float(tc.category == "rapid"),
            "tc_is_blitz": float(tc.category == "blitz"),
            "clk_white_s": clk_w,
            "clk_black_s": clk_b,
            "clk_mover_s": clk_m,
            "clk_opp_s": clk_o,
            "log_clk_white": math.log1p(clk_w),
            "log_clk_black": math.log1p(clk_b),
            "log_clk_mover": math.log1p(clk_m),
            "log_clk_opp": math.log1p(clk_o),
            "clk_diff_white_s": clk_w - clk_b,
            "clk_diff_mover_s": clk_m - clk_o,
            "clk_ratio_log_white": math.log((clk_w + 10.0) / (clk_b + 10.0)),
            "clk_ratio_log_mover": math.log((clk_m + 10.0) / (clk_o + 10.0)),
            "clk_frac_white": clk_w / max(tc.initial_s, 60.0),
            "clk_frac_black": clk_b / max(tc.initial_s, 60.0),
            "think_prev_white_s": float(think_prev_white_s),
            "think_prev_black_s": float(think_prev_black_s),
            "log_think_mover": math.log1p(max(0.0, think_m)),
            "log_think_opp": math.log1p(max(0.0, think_o)),
            "moves_to_40": float(moves_to_40),
            "log_eff_spm_mover": math.log1p(clk_m / denom + tc.increment_s),
            "log_eff_spm_opp": math.log1p(clk_o / denom + tc.increment_s),
            "eff_spm_ratio_log_white": math.log(
                ((clk_w / denom + tc.increment_s) + 1.0) / ((clk_b / denom + tc.increment_s) + 1.0)
            ),
            "is_time_trouble_white": float(clk_w < tt_thresh),
            "is_time_trouble_black": float(clk_b < tt_thresh),
            "is_time_trouble_mover": float(clk_m < tt_thresh),
            "is_time_trouble_opp": float(clk_o < tt_thresh),
            **dsc_feats,
            "dsc_top1_uci": top5[0][0] if top5 else "",
            "dsc_top_moves_json": json.dumps(top5),
            "lc0_exp_white": dsc_feats["dsc_exp_white"],
            "lc0_d_white": dsc_feats["dsc_d_white"],
            "lc0_best_move_uci": "",
        }

        if board.move_stack:
            sf_out = evaluate_one_position_v2(self.engine, rec, deep_nodes=deep_nodes, cand_nodes=35000)
        else:
            import cpu_worker as cw
            orig_replay = cw.replay_board
            cw.replay_board = lambda _: board.copy(stack=False)
            try:
                sf_out = evaluate_one_position_v2(self.engine, rec, deep_nodes=deep_nodes, cand_nodes=35000)
            finally:
                cw.replay_board = orig_replay

        rec.update(sf_out)
        h_w, h_d, h_b = self._predict_calibrated(rec, use_clocks=True)
        nc_w, nc_d, nc_b = self._predict_calibrated(rec, use_clocks=False)

        # Counterfactual equal-Elo board-only prediction (re-running DSC-150M at equal Elo for exact Elo decomposition)
        avg_e = 0.5 * (white_elo + black_elo)
        rec_eq = dict(rec)
        if abs(white_elo - black_elo) >= 5:
            pred_eq = self.dsc.predict(board, white_elo=avg_e, black_elo=avg_e, time_control=tc_str, rating_system="fide")
            dsc_eq, _ = extract_dsc_summary(pred_eq, is_white_to_move=is_white, top_k=5)
            rec_eq.update(dsc_eq)
            rec_eq["dsc_sf_disagree_white"] = dsc_eq["dsc_exp_white"] - rec["sf_exp_white"]
            rec_eq["dsc_sf_disagree_abs"] = abs(rec_eq["dsc_sf_disagree_white"])
            rec_eq["dsc_d_minus_sf_d"] = dsc_eq["dsc_d_white"] - rec["sf_d_white"]
        rec_eq["white_elo"] = avg_e
        rec_eq["black_elo"] = avg_e
        rec_eq["elo_diff_white"] = 0.0
        rec_eq["elo_mover"] = avg_e
        rec_eq["elo_opp"] = avg_e
        rec_eq["elo_diff_mover"] = 0.0
        rec_eq["sf_adv_x_elo_diff"] = 0.0
        eq_w, eq_d, eq_b = self._predict_calibrated(rec_eq, use_clocks=False)
        eq_clk_w, eq_clk_d, _ = self._predict_calibrated(rec_eq, use_clocks=True)

        sf_exp_v = float(rec["sf_exp_white"])
        eq_exp_v = eq_w + 0.5 * eq_d
        eq_clk_exp_v = eq_clk_w + 0.5 * eq_clk_d
        bo_exp_v = nc_w + 0.5 * nc_d
        wt_exp_v = h_w + 0.5 * h_d
        # Order-invariant 2-ordering Shapley attribution for {Rating Gap, Clock Pressure} on top of equal-Elo board baseline
        board_d = eq_exp_v - sf_exp_v
        elo_d = 0.5 * ((bo_exp_v - eq_exp_v) + (wt_exp_v - eq_clk_exp_v))
        clk_d = 0.5 * ((eq_clk_exp_v - eq_exp_v) + (wt_exp_v - bo_exp_v))
        tot_d = wt_exp_v - sf_exp_v

        sf_best_uci = rec.get("sf_best_move_uci", "")
        best_san = ""
        if sf_best_uci:
            try:
                best_san = board.san(chess.Move.from_uci(sf_best_uci))
            except Exception:
                best_san = sf_best_uci

        top_san = []
        for uci, pr in top5:
            try:
                sn = board.san(chess.Move.from_uci(uci))
            except Exception:
                sn = uci
            top_san.append({"uci": uci, "san": sn, "prob": round(pr, 4)})

        cands: list[dict[str, Any]] = []
        lines_obj: dict[str, Any] = {}
        if include_lines and not board.is_game_over():
            info_pv = self.engine.analyse(board, chess.engine.Limit(nodes=80000))
            sf_pv_moves = info_pv.get("pv", [])
            sf_pv_steps = _pv_to_steps(board, sf_pv_moves, max_plies=4)
            sf_wm, sf_dm, _ = _wdl_probs(info_pv["wdl"].pov(board.turn))
            sf_exp_m = sf_wm + 0.5 * sf_dm
            if sf_pv_moves:
                sf_best_uci = sf_pv_moves[0].uci()
                try:
                    best_san = board.san(sf_pv_moves[0])
                except Exception:
                    pass

            cand_in = list(top_san[:4])
            if sf_best_uci and sf_best_uci not in {m["uci"] for m in cand_in}:
                exact_p = float(pred.moves.get(sf_best_uci, 0.0))
                cand_in.append({"uci": sf_best_uci, "san": best_san, "prob": round(exact_p, 4)})

            for m in cand_in:
                uci = m["uci"]
                try:
                    mv = chess.Move.from_uci(uci)
                    if mv not in board.legal_moves:
                        continue
                    ic = self.engine.analyse(board, chess.engine.Limit(nodes=30000), root_moves=[mv])
                    cw_w, cd_w, _ = _wdl_probs(ic["wdl"].white())
                    cw_m, cd_m, _ = _wdl_probs(ic["wdl"].pov(board.turn))
                    exp_m = cw_m + 0.5 * cd_m
                    exp_w = cw_w + 0.5 * cd_w
                    cp_w = _score_cp(ic["score"].white())
                    drop = 0.0 if (uci == sf_best_uci) else max(0.0, sf_exp_m - exp_m)
                    grade = "best" if drop <= 0.02 else ("inaccuracy" if drop <= 0.07 else "blunder")
                    b_after = board.copy(stack=False)
                    b_after.push(mv)
                    ref_pv = _pv_to_steps(b_after, ic.get("pv", [])[1:], max_plies=3)
                    raw_p = float(m["prob"])
                    cands.append(
                        {
                            "uci": uci,
                            "san": m["san"],
                            "prob": round(raw_p, 4),
                            "raw_dsc_prob": round(raw_p, 4),
                            "is_sf_best": (uci == sf_best_uci),
                            "is_played": (uci == played_uci and played_uci != ""),
                            "cp_white": round(cp_w, 1),
                            "exp_white": round(exp_w, 4),
                            "drop_mover": round(drop, 4),
                            "grade": grade,
                            "after_fen": b_after.fen(),
                            "refutation": ref_pv,
                        }
                    )
                except Exception:
                    continue

            if self.move_policy is not None and cands:
                d6_best = str(rec.get("sf_d6_best_uci", ""))
                d12_best = str(rec.get("sf_d12_best_uci", ""))
                top5_rank = {u: rk for rk, (u, _) in enumerate(top5)}
                mp_in = [
                    {
                        "p_dsc": float(c["raw_dsc_prob"]),
                        "rank": top5_rank.get(c["uci"], 5),
                        "drop_mover": float(c["drop_mover"]),
                        "is_sf_best": 1 if c["is_sf_best"] else 0,
                        "is_d6_best": 1 if (c["uci"] == d6_best and d6_best != "") else 0,
                        "is_d12_best": 1 if (c["uci"] == d12_best and d12_best != "") else 0,
                    }
                    for c in cands
                ]
                cal_probs, _ = self.move_policy.predict_probs(mp_in, rec)
                for c, cp in zip(cands, cal_probs):
                    c["prob"] = round(float(cp), 4)
                cands.sort(key=lambda c: -c["prob"])

            tempting = [c for c in cands if c["prob"] >= 0.10 and c["drop_mover"] >= 0.04]
            if tempting:
                t_mv = max(tempting, key=lambda c: c["prob"])
                human_label = f"Tempting GM move ({int(round(t_mv['prob']*100))}% prob, -{t_mv['drop_mover']*100:.0f} pp)"
                human_steps = [{"uci": t_mv["uci"], "san": t_mv["san"], "fen": t_mv["after_fen"]}] + t_mv["refutation"][:3]
                human_cp = t_mv["cp_white"]
            else:
                human_label = "Likely GM continuation (DSC-150M)"
                b_roll = board.copy(stack=False)
                human_steps = []
                for step_i in range(4):
                    if b_roll.is_game_over():
                        break
                    if step_i == 0 and top5:
                        top_u = top5[0][0]
                    else:
                        pr_r = self.dsc.predict(b_roll, white_elo=float(white_elo), black_elo=float(black_elo), time_control=tc_str, rating_system="fide")
                        if not pr_r.moves:
                            break
                        top_u = max(pr_r.moves.items(), key=lambda kv: kv[1])[0]
                    mv_r = chess.Move.from_uci(top_u)
                    if mv_r not in b_roll.legal_moves:
                        break
                    san_r = b_roll.san(mv_r)
                    b_roll.push(mv_r)
                    human_steps.append({"uci": top_u, "san": san_r, "fen": b_roll.fen()})
                if human_steps and not b_roll.is_game_over():
                    ie = self.engine.analyse(b_roll, chess.engine.Limit(nodes=25000))
                    human_cp = round(_score_cp(ie["score"].white()), 1)
                else:
                    human_cp = round(rec["sf_cp_white"], 1)

            lines_obj = {
                "sf_pv": {"label": "Stockfish 19 best line", "cp_white": round(rec["sf_cp_white"], 1), "steps": sf_pv_steps},
                "human_line": {"label": human_label, "cp_white": human_cp, "steps": human_steps},
            }

        tag, summary = _classify_driver(
            board_d=board_d,
            elo_d=elo_d,
            clk_d=clk_d,
            total_d=tot_d,
            cands=cands,
            hidden_only=float(rec.get("hidden_only_move_score", 0.0)),
        )

        return {
            "fen": board.fen(),
            "turn": "white" if is_white else "black",
            "fullmove": fullmove,
            "human": {"white": round(h_w, 4), "draw": round(h_d, 4), "black": round(h_b, 4), "expected_score": round(wt_exp_v, 4)},
            "human_no_clock": {"white": round(nc_w, 4), "draw": round(nc_d, 4), "black": round(nc_b, 4), "expected_score": round(bo_exp_v, 4)},
            "stockfish": {
                "white": round(rec["sf_w_white"], 4), "draw": round(rec["sf_d_white"], 4), "black": round(rec["sf_l_white"], 4),
                "expected_score": round(sf_exp_v, 4), "cp_white": round(rec["sf_cp_white"], 1),
                "best_move_san": best_san, "best_move_uci": sf_best_uci,
            },
            "dsc": {"white": round(dsc_feats["dsc_w_white"], 4), "draw": round(dsc_feats["dsc_d_white"], 4), "black": round(dsc_feats["dsc_l_white"], 4), "expected_score": round(dsc_feats["dsc_exp_white"], 4)},
            "diagnostics": {
                "expected_regret_mover": round(rec["expected_regret_mover"], 4),
                "p_human_finds_best": round(rec["p_human_finds_best"], 4),
                "p_human_good_05": round(rec["p_human_good_05"], 4),
                "p_human_blunder_08": round(rec["p_human_blunder_08"], 4),
                "sf_gap_1_2": round(rec["sf_gap_1_2"], 4),
                "hidden_only_move_score": round(rec["hidden_only_move_score"], 4),
                "sf_depth_gap_abs": round(rec["sf_depth_gap_abs"], 4),
                "opp_refute_gap": round(rec["opp_refute_gap"], 4),
                "top_human_moves": top_san,
                "clk_white_s": round(clk_w, 1),
                "clk_black_s": round(clk_b, 1),
                "moves_to_40": int(moves_to_40),
            },
            "explanation": {
                "driver_tag": tag,
                "driver_summary": summary,
                "waterfall": {
                    "sf_exp": round(sf_exp_v, 4),
                    "eq_elo_board_exp": round(eq_exp_v, 4),
                    "eq_elo_with_time_exp": round(eq_clk_exp_v, 4),
                    "actual_elo_board_exp": round(bo_exp_v, 4),
                    "elo_delta_board_only": round(bo_exp_v - eq_exp_v, 4),
                    "with_time_exp": round(wt_exp_v, 4),
                    "board_delta": round(board_d, 4),
                    "elo_delta": round(elo_d, 4),
                    "clock_delta": round(clk_d, 4),
                    "total_delta": round(tot_d, 4),
                },
                "candidates": cands,
                "lines": lines_obj,
            },
        }

# Backwards-compatible alias
HumanEvalPredictor = HumanFishPredictor
