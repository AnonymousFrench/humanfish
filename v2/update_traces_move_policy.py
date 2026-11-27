"""Apply trained MovePolicyModel (System 1 + System 2) to all curated Super-GM game traces locally in ~15s."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine

from features_core import compute_board_features
from move_policy import MovePolicyModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-in", type=Path, required=True)
    parser.add_argument("--traces-out", type=Path, required=True)
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--sf-path", type=str, required=True)
    args = parser.parse_args()

    mp = MovePolicyModel.load(args.policy_path)
    traces = json.loads(args.traces_in.read_text())
    sf = chess.engine.SimpleEngine.popen_uci(args.sf_path)
    sf.configure({"Threads": 4, "Hash": 64})
    t0 = time.time()

    try:
        for gi, tr in enumerate(traces):
            meta = tr["meta"]
            we, be = float(meta["white_elo"]), float(meta["black_elo"])
            tc_cat = str(meta.get("tc_category", "classical"))
            tc_inc = float(meta.get("tc_increment_s", 30.0 if tc_cat == "classical" else (10.0 if tc_cat == "rapid" else 2.0)))
            tt_thresh = 180.0 if tc_cat == "classical" else (60.0 if tc_cat == "rapid" else 20.0)

            for f in tr["frames"]:
                exp = f.get("explanation")
                if not exp or not exp.get("candidates"):
                    continue
                board = chess.Board(f["fen"])
                if board.is_game_over():
                    continue
                is_w = (board.turn == chess.WHITE)
                bf = compute_board_features(board)
                diag = f["diagnostics"]
                sf_best = f["stockfish"].get("best_move_uci", "")

                info_d6 = sf.analyse(board, chess.engine.Limit(depth=6))
                d6_best = info_d6["pv"][0].uci() if info_d6.get("pv") else ""
                info_d12 = sf.analyse(board, chess.engine.Limit(depth=12))
                d12_best = info_d12["pv"][0].uci() if info_d12.get("pv") else ""

                cw = float(diag.get("clk_white_s", 1800.0))
                cb = float(diag.get("clk_black_s", 1800.0))
                clk_m = cw if is_w else cb
                clk_o = cb if is_w else cw
                m240 = int(diag.get("moves_to_40", 0))
                denom = float(m240) if m240 > 0 else 20.0
                eff_spm_m = clk_m / denom + tc_inc

                top5 = diag.get("top_human_moves", [])
                p1 = float(top5[0]["prob"]) if len(top5) >= 1 else 0.4
                p2 = float(top5[1]["prob"]) if len(top5) >= 2 else 0.0
                s5 = sum(float(m["prob"]) for m in top5)
                rem = max(0.0, 1.0 - s5)
                ent = -sum(float(m["prob"]) * math.log(max(float(m["prob"]), 1e-12)) for m in top5)
                if rem > 1e-4:
                    # Approximate tail entropy across remaining legal moves
                    n_rem = max(1, int(bf["legal_move_count"]) - len(top5))
                    ent += -rem * math.log(max(rem / n_rem, 1e-12))

                ctx = {
                    "dsc_entropy": ent,
                    "dsc_top1_p": p1,
                    "dsc_top1_minus_top2": p1 - p2,
                    "sf_gap_1_2": float(diag.get("sf_gap_1_2", 0.0)),
                    "sf_d6_agrees_best": float(d6_best == sf_best and sf_best != ""),
                    "sf_d12_agrees_best": float(d12_best == sf_best and sf_best != ""),
                    "sf_depth_gap_abs": float(diag.get("sf_depth_gap_abs", 0.0)),
                    "sf_cp_abs": abs(float(f["stockfish"].get("cp_white", 0.0))),
                    "in_check": float(bf["in_check"]),
                    "legal_move_count": float(bf["legal_move_count"]),
                    "game_phase": float(bf["game_phase"]),
                    "elo_mover": we if is_w else be,
                    "elo_diff_mover": (we - be) if is_w else (be - we),
                    "log_clk_mover": math.log1p(max(0.0, clk_m)),
                    "log_eff_spm_mover": math.log1p(max(0.0, eff_spm_m)),
                    "clk_ratio_log_mover": math.log((max(0.0, clk_m) + 10.0) / (max(0.0, clk_o) + 10.0)),
                    "is_time_trouble_mover": float(clk_m < tt_thresh),
                    "tc_is_classical": float(tc_cat == "classical"),
                    "tc_is_rapid": float(tc_cat == "rapid"),
                    "tc_is_blitz": float(tc_cat == "blitz"),
                }

                top5_rank = {m["uci"]: rk for rk, m in enumerate(top5)}
                cands = exp["candidates"]
                mp_in = []
                for idx_c, c in enumerate(cands):
                    raw_p = float(c.get("raw_dsc_prob", c["prob"]))
                    c["raw_dsc_prob"] = round(raw_p, 4)
                    u = c["uci"]
                    mp_in.append({
                        "p_dsc": raw_p,
                        "rank": top5_rank.get(u, 5 if idx_c >= 4 else idx_c),
                        "drop_mover": 0.0 if c.get("is_sf_best") else float(c.get("drop_mover", 0.0)),
                        "is_sf_best": 1 if c.get("is_sf_best") else 0,
                        "is_d6_best": 1 if (u == d6_best and d6_best != "") else 0,
                        "is_d12_best": 1 if (u == d12_best and d12_best != "") else 0,
                    })

                cal_probs, _ = mp.predict_probs(mp_in, ctx)
                for c, cp in zip(cands, cal_probs):
                    c["prob"] = round(float(cp), 4)

                # Sort candidates by calibrated probability descending (so strongest predicted moves lead)
                cands.sort(key=lambda c: -c["prob"])

                # Refresh tempting GM move label if a blunder still meets threshold
                tempting = [c for c in cands if c["prob"] >= 0.10 and c["drop_mover"] >= 0.04]
                if tempting and "lines" in exp:
                    t_mv = max(tempting, key=lambda c: c["prob"])
                    exp["lines"]["human_line"] = {
                        "label": f"Tempting GM move ({int(round(t_mv['prob']*100))}% prob, -{t_mv['drop_mover']*100:.0f} pp)",
                        "cp_white": t_mv["cp_white"],
                        "steps": [{"uci": t_mv["uci"], "san": t_mv["san"], "fen": t_mv["after_fen"]}] + t_mv.get("refutation", [])[:3],
                    }

            print(f"[{gi+1}/{len(traces)}] Updated move arrows for {meta['white']} vs {meta['black']} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        sf.quit()

    args.traces_out.write_text(json.dumps(traces))
    print(f"Saved calibrated traces to {args.traces_out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
