"""Generate ply-by-ply HumanFish game traces (with Lc0 + DSC-150M + SF19 250k + LGBM/CatBoost/ResMLP blend)."""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import joblib
import lightgbm as lgb
import numpy as np
import torch
import zstandard
from catboost import CatBoostClassifier
from scipy.special import softmax

from clock_utils import TimeControlInfo, infer_time_control, is_human_game, parse_clk_seconds
from cpu_worker import evaluate_one_position_v2
from train_v2 import TabularResMLP, apply_blend, TemperatureCalibrator


def find_super_gm_games(pgn_zst_path: Path, min_elo: int = 2700, limit: int = 4) -> list[dict[str, Any]]:
    import re
    hdr_re = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')
    found: list[dict[str, Any]] = []

    with open(pgn_zst_path, "rb") as fh:
        dctx = zstandard.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            headers: dict[str, str] = {}
            lines: list[str] = []
            in_moves = False
            has_clk = False

            def _try_parse() -> None:
                if not (lines and has_clk and is_human_game(headers, min_elo=min_elo, max_elo=2900)):
                    return
                game = chess.pgn.read_game(io.StringIO("".join(lines)))
                if game is None:
                    return
                hdr = dict(game.headers)
                moves_uci, moves_san, w_clks, b_clks = [], [], [], []
                board = game.board()
                node = game
                ply = 0
                while node.variations:
                    node = node.variation(0)
                    mv = node.move
                    if mv not in board.legal_moves:
                        return
                    moves_san.append(board.san(mv))
                    board.push(mv)
                    moves_uci.append(mv.uci())
                    clk = parse_clk_seconds(node.comment)
                    (w_clks if ply % 2 == 0 else b_clks).append(clk)
                    ply += 1
                if len(moves_uci) < 40:
                    return
                if sum(c is not None for c in w_clks) < 0.8 * len(w_clks) or sum(c is not None for c in b_clks) < 0.8 * len(b_clks):
                    return
                tc = infer_time_control(hdr.get("TimeControl", ""), w_clks, b_clks)
                if tc.category != "classical":
                    return
                found.append(
                    {
                        "event": hdr.get("Event", ""),
                        "date": hdr.get("Date", ""),
                        "white": hdr.get("White", ""),
                        "black": hdr.get("Black", ""),
                        "white_elo": int(hdr["WhiteElo"]),
                        "black_elo": int(hdr["BlackElo"]),
                        "result": hdr["Result"],
                        "tc": tc,
                        "moves_uci": moves_uci,
                        "moves_san": moves_san,
                        "white_clks": w_clks,
                        "black_clks": b_clks,
                    }
                )

            for line in text:
                if line.startswith("["):
                    if in_moves:
                        _try_parse()
                        headers, lines, in_moves, has_clk = {}, [], False, False
                    m = hdr_re.match(line)
                    if m:
                        headers[m.group(1)] = m.group(2)
                    lines.append(line)
                else:
                    if line.strip():
                        in_moves = True
                        if "[%clk " in line:
                            has_clk = True
                    if lines:
                        lines.append(line)
            if in_moves:
                _try_parse()

    found.sort(key=lambda g: (g["result"] != "1/2-1/2", g["white_elo"] + g["black_elo"]), reverse=True)
    return found[:limit]


def _wdl_probs(wdl_obj: chess.engine.Wdl) -> tuple[float, float, float]:
    w, d, l = wdl_obj.wins / 1000.0, wdl_obj.draws / 1000.0, wdl_obj.losses / 1000.0
    s = w + d + l
    return (w / s, d / s, l / s) if s > 0 else (0.333, 0.334, 0.333)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--bin-dir", type=Path, default=Path("/tmp/bin"))
    parser.add_argument("--pgn-zst", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-games", type=int, default=4)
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

    dsc = DSC.load(checkpoint_path=args.bin_dir / "dsc-150m-v1.safetensors", device="cuda")
    lc0 = chess.engine.SimpleEngine.popen_uci(
        [str(args.bin_dir / "lc0-cuda"), f"--weights={args.bin_dir / 'lc0_net.pb.gz'}", "--backend=cuda-fp16", "--threads=2", "--minibatch-size=64"]
    )
    lc0.configure({"UCI_ShowWDL": True})
    sf = chess.engine.SimpleEngine.popen_uci(str(args.bin_dir / "stockfish19"))
    sf.configure({"Threads": 4, "Hash": 128, "UCI_ShowWDL": True})

    def _predict_ensemble(row: dict[str, Any], cols: list[str], lgbs: list[lgb.Booster], cb: CatBoostClassifier, mlp: TabularResMLP, sc: Any, w: np.ndarray, cal: TemperatureCalibrator) -> tuple[float, float, float]:
        x = np.array([[float(row[c]) for c in cols]], dtype=np.float32)
        p_lgb = sum(b.predict(x) for b in lgbs) / len(lgbs)
        p_cb = cb.predict_proba(x)
        xm = np.clip(sc.transform(x), -10.0, 10.0).astype(np.float32)
        with torch.inference_mode():
            p_mlp = torch.softmax(mlp(torch.from_numpy(xm).to(device)), dim=1).cpu().numpy()
        p = apply_blend([p_lgb, p_cb, p_mlp], w, cal)[0]
        return float(p[2]), float(p[1]), float(p[0])  # W, D, B

    games = find_super_gm_games(args.pgn_zst, min_elo=2700, limit=args.n_games)
    print(f"Tracing {len(games)} held-out October 2026 2700+ games with HumanFish...", flush=True)
    traces = []

    try:
        for g in games:
            board = chess.Board()
            tc = g["tc"]
            w_clks, b_clks = g["white_clks"], g["black_clks"]

            def _clk(arr: list[float | None], idx: int) -> float:
                for j in range(idx, max(-1, idx - 3), -1):
                    if 0 <= j < len(arr) and arr[j] is not None:
                        return float(arr[j])
                return tc.initial_s

            frames = []
            for ply in range(len(g["moves_uci"])):
                if ply >= 8:
                    is_white = (ply % 2 == 0)
                    mi = ply // 2
                    fullmove = mi + 1
                    cw = _clk(w_clks, mi - 1) if is_white else _clk(w_clks, mi)
                    cb_t = _clk(b_clks, mi - 1)
                    prev_w = _clk(w_clks, mi - 2) if is_white else _clk(w_clks, mi - 1)
                    prev_b = _clk(b_clks, mi - 2)
                    tw = max(0.0, prev_w - cw + tc.increment_s) if (cw - prev_w) <= 300 else 0.0
                    tb = max(0.0, prev_b - cb_t + tc.increment_s) if (cb_t - prev_b) <= 300 else 0.0

                    clk_m = cw if is_white else cb_t
                    clk_o = cb_t if is_white else cw
                    think_m = tw if is_white else tb
                    think_o = tb if is_white else tw
                    moves_to_40 = max(0, 40 - fullmove + 1) if (tc.has_move40_bonus and fullmove <= 40) else 0
                    denom = float(moves_to_40) if moves_to_40 > 0 else 20.0
                    tt_thresh = 180.0

                    # DSC-150M
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = dsc.predict(board, white_elo=float(g["white_elo"]), black_elo=float(g["black_elo"]), time_control="classical", rating_system="fide")
                    w_m, d_m, l_m = float(pred.wdl.win), float(pred.wdl.draw), float(pred.wdl.loss)
                    dw, dd, dl = (w_m, d_m, l_m) if is_white else (l_m, d_m, w_m)
                    mv_items = sorted(pred.moves.items(), key=lambda kv: -kv[1])
                    probs = [float(p) for _, p in mv_items if p > 0.0]
                    ent = -sum(p * math.log(p + 1e-12) for p in probs)
                    top5 = [(u, float(p)) for u, p in mv_items[:5]]

                    # Lc0
                    info_l = lc0.analyse(board, chess.engine.Limit(nodes=200))
                    lw, ld, ll = _wdl_probs(info_l["wdl"].white())
                    lwm, ldm, _ = _wdl_probs(info_l["wdl"].pov(board.turn))
                    lcp = info_l["score"].white().score(mate_score=1500)
                    lcp_w = float(max(-1500, min(1500, lcp if lcp is not None else 0)))
                    lbest = info_l["pv"][0].uci() if info_l.get("pv") else ""

                    rec: dict[str, Any] = {
                        "moves_before_uci": " ".join(g["moves_uci"][:ply]),
                        "white_elo": float(g["white_elo"]), "black_elo": float(g["black_elo"]),
                        "avg_elo": 0.5 * (g["white_elo"] + g["black_elo"]),
                        "elo_diff_white": float(g["white_elo"] - g["black_elo"]),
                        "elo_mover": float(g["white_elo"] if is_white else g["black_elo"]),
                        "elo_opp": float(g["black_elo"] if is_white else g["white_elo"]),
                        "elo_diff_mover": float((g["white_elo"] - g["black_elo"]) if is_white else (g["black_elo"] - g["white_elo"])),
                        "ply": float(ply), "fullmove": float(fullmove), "is_white_to_move": float(is_white),
                        "tc_initial_s": tc.initial_s, "tc_increment_s": tc.increment_s, "tc_has_move40": float(tc.has_move40_bonus),
                        "tc_is_classical": 1.0, "tc_is_rapid": 0.0, "tc_is_blitz": 0.0,
                        "clk_white_s": cw, "clk_black_s": cb_t, "clk_mover_s": clk_m, "clk_opp_s": clk_o,
                        "log_clk_white": math.log1p(cw), "log_clk_black": math.log1p(cb_t),
                        "log_clk_mover": math.log1p(clk_m), "log_clk_opp": math.log1p(clk_o),
                        "clk_diff_white_s": cw - cb_t, "clk_diff_mover_s": clk_m - clk_o,
                        "clk_ratio_log_white": math.log((cw + 10.0) / (cb_t + 10.0)),
                        "clk_ratio_log_mover": math.log((clk_m + 10.0) / (clk_o + 10.0)),
                        "clk_frac_white": cw / max(tc.initial_s, 60.0), "clk_frac_black": cb_t / max(tc.initial_s, 60.0),
                        "think_prev_white_s": tw, "think_prev_black_s": tb,
                        "log_think_mover": math.log1p(think_m), "log_think_opp": math.log1p(think_o),
                        "moves_to_40": float(moves_to_40),
                        "log_eff_spm_mover": math.log1p(clk_m / denom + tc.increment_s),
                        "log_eff_spm_opp": math.log1p(clk_o / denom + tc.increment_s),
                        "eff_spm_ratio_log_white": math.log(((cw / denom + tc.increment_s) + 1.0) / ((cb_t / denom + tc.increment_s) + 1.0)),
                        "is_time_trouble_white": float(cw < tt_thresh), "is_time_trouble_black": float(cb_t < tt_thresh),
                        "is_time_trouble_mover": float(clk_m < tt_thresh), "is_time_trouble_opp": float(clk_o < tt_thresh),
                        "dsc_w_white": dw, "dsc_d_white": dd, "dsc_l_white": dl,
                        "dsc_exp_white": dw + 0.5 * dd, "dsc_exp_mover": w_m + 0.5 * d_m,
                        "dsc_entropy": ent, "dsc_eff_moves": math.exp(ent),
                        "dsc_top1_p": top5[0][1] if len(top5) >= 1 else 0.0,
                        "dsc_top2_p": top5[1][1] if len(top5) >= 2 else 0.0,
                        "dsc_top3_p": top5[2][1] if len(top5) >= 3 else 0.0,
                        "dsc_top1_minus_top2": (top5[0][1] - top5[1][1]) if len(top5) >= 2 else (top5[0][1] if top5 else 0.0),
                        "dsc_top5_mass": sum(p for _, p in top5),
                        "dsc_top1_uci": top5[0][0] if top5 else "",
                        "dsc_top_moves_json": json.dumps(top5),
                        "lc0_w_white": lw, "lc0_d_white": ld, "lc0_l_white": ll,
                        "lc0_exp_white": lw + 0.5 * ld, "lc0_exp_mover": lwm + 0.5 * ldm,
                        "lc0_cp_white": lcp_w, "lc0_depth": float(info_l.get("depth", 0)),
                        "lc0_best_move_uci": lbest,
                    }

                    sf_out = evaluate_one_position_v2(sf, rec, deep_nodes=250000, cand_nodes=60000)
                    rec.update(sf_out)

                    hw, hd, hb = _predict_ensemble(rec, cols_full, lgb_full, cb_full, mlp_full, sc_full, w_full, cal_full)
                    nw, nd, nb = _predict_ensemble(rec, cols_bo, lgb_bo, cb_bo, mlp_bo, sc_bo, w_bo, cal_bo)

                    best_san = ""
                    if rec.get("sf_best_move_uci"):
                        try:
                            best_san = board.san(chess.Move.from_uci(rec["sf_best_move_uci"]))
                        except Exception:
                            best_san = rec["sf_best_move_uci"]
                    top_san = []
                    for uci, pr in top5:
                        try:
                            sn = board.san(chess.Move.from_uci(uci))
                        except Exception:
                            sn = uci
                        top_san.append({"uci": uci, "san": sn, "prob": round(pr, 4)})

                    frames.append(
                        {
                            "fen": board.fen(),
                            "turn": "white" if is_white else "black",
                            "fullmove": fullmove,
                            "ply": ply,
                            "played_san": g["moves_san"][ply],
                            "played_uci": g["moves_uci"][ply],
                            "human": {"white": round(hw, 4), "draw": round(hd, 4), "black": round(hb, 4), "expected_score": round(hw + 0.5 * hd, 4)},
                            "human_no_clock": {"white": round(nw, 4), "draw": round(nd, 4), "black": round(nb, 4), "expected_score": round(nw + 0.5 * nd, 4)},
                            "stockfish": {
                                "white": round(rec["sf_w_white"], 4), "draw": round(rec["sf_d_white"], 4), "black": round(rec["sf_l_white"], 4),
                                "expected_score": round(rec["sf_exp_white"], 4), "cp_white": round(rec["sf_cp_white"], 1),
                                "best_move_san": best_san, "best_move_uci": rec.get("sf_best_move_uci", ""),
                            },
                            "lc0": {"white": round(lw, 4), "draw": round(ld, 4), "black": round(ll, 4), "expected_score": round(lw + 0.5 * ld, 4), "cp_white": round(lcp_w, 1)},
                            "dsc": {"white": round(dw, 4), "draw": round(dd, 4), "black": round(dl, 4), "expected_score": round(dw + 0.5 * dd, 4)},
                            "diagnostics": {
                                "expected_regret_mover": round(rec["expected_regret_mover"], 4),
                                "p_human_finds_best": round(rec["p_human_finds_best"], 4),
                                "p_human_good_05": round(rec["p_human_good_05"], 4),
                                "p_human_blunder_08": round(rec["p_human_blunder_08"], 4),
                                "sf_gap_1_2": round(rec["sf_gap_1_2"], 4),
                                "hidden_only_move_score": round(rec["hidden_only_move_score"], 4),
                                "sf_depth_gap_abs": round(rec["sf_depth_gap_abs"], 4),
                                "lc0_sf_disagree_white": round(rec["lc0_sf_disagree_white"], 4),
                                "opp_refute_gap": round(rec["opp_refute_gap"], 4),
                                "top_human_moves": top_san,
                                "clk_white_s": round(cw, 1),
                                "clk_black_s": round(cb_t, 1),
                                "moves_to_40": int(moves_to_40),
                            },
                        }
                    )
                board.push_uci(g["moves_uci"][ply])

            traces.append(
                {
                    "meta": {
                        "event": g["event"], "date": g["date"], "white": g["white"], "black": g["black"],
                        "white_elo": g["white_elo"], "black_elo": g["black_elo"], "result": g["result"],
                        "tc_category": tc.category, "tc_initial_s": tc.initial_s, "tc_increment_s": tc.increment_s,
                        "total_plies": len(g["moves_uci"]),
                    },
                    "frames": frames,
                }
            )
            print(f"  Traced {g['white']} vs {g['black']} ({len(frames)} plies)", flush=True)
    finally:
        lc0.quit()
        sf.quit()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(traces, fh, indent=2)
    print(f"Saved HumanFish traces to {args.out}", flush=True)


if __name__ == "__main__":
    main()
