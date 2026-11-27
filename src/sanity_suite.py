"""Chess intuition sanity tests for the trained HumanFish."""

from __future__ import annotations

import chess

from clock_utils import TimeControlInfo
from predictor import HumanEvalPredictor


def fmt_wdl(d: dict[str, float]) -> str:
    return f"W {d['white']*100:4.1f}% | D {d['draw']*100:4.1f}% | B {d['black']*100:4.1f}% (Exp {d['expected_score']*100:4.1f}%)"


def main() -> None:
    pred = HumanEvalPredictor()
    classical = TimeControlInfo(initial_s=5400.0, increment_s=30.0, has_move40_bonus=True, category="classical")

    try:
        print("=== TEST 1: CLOCK PRESSURE ON SAME SHARP POSITION (2750 vs 2750, White to move) ===")
        # Sharp Najdorf-like middlegame
        b_sharp = chess.Board("r2q1rk1/1p1nbppp/p2pbn2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR1B1R w - - 2 11")
        for label, cw, cb in [
            ("Equal clocks (60m vs 60m)", 3600, 3600),
            ("White low (2m vs 60m)", 120, 3600),
            ("White scramble (25s vs 60m)", 25, 3600),
            ("Black scramble (60m vs 25s)", 3600, 25),
        ]:
            res = pred.evaluate_position(b_sharp, white_elo=2750, black_elo=2750, clk_white_s=cw, clk_black_s=cb, tc=classical, ply=20)
            print(f"  {label:<30} -> Human: {fmt_wdl(res['human'])}  | SF: {res['stockfish']['cp_white']:+.0f}cp")

        print("\n=== TEST 2: DRAW SEPARATION AT ~0.00 (Dead Draw vs Tactical Chaos, 2750 vs 2750) ===")
        b_dead = chess.Board("8/5pk1/4p1p1/3bP1P1/3P4/3B2K1/8/8 w - - 0 42")
        b_chaos = chess.Board("r1b2rk1/pp2bppp/1qn1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 2 10")
        for label, b, ply in [
            ("Pure opposite-color B endgame", b_dead, 82),
            ("Complex middlegame (16 pieces)", b_chaos, 18),
        ]:
            res = pred.evaluate_position(b, white_elo=2750, black_elo=2750, clk_white_s=2400, clk_black_s=2400, tc=classical, ply=ply)
            print(f"  {label:<30} -> Human: {fmt_wdl(res['human'])}  | SF: {fmt_wdl(res['stockfish'])}")

        print("\n=== TEST 3: OBVIOUS RECAPTURE vs HIDDEN ONLY-MOVE (2650 vs 2650) ===")
        # Obvious recapture: Black just captured on d4 with queen, White recaptures Qxf4/Nxd4
        b_recap = chess.Board("r1b2rk1/ppp2ppp/2n5/4p3/3q4/5N2/PPP2PPP/R2QKB1R w KQ - 0 11")
        # Non-obvious tactical position: quiet/tactical only move (e.g., sharp sacrifice or only defense)
        b_tact = chess.Board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7")
        # Famous hidden only-move / sharp tactical position: White to move with only-move defense/attack
        b_only = chess.Board("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 0 10")
        for label, b in [
            ("Obvious queen capture (Nxd4)", b_recap),
            ("Subtle middlegame (Nd5/Bg5)", b_only),
        ]:
            res = pred.evaluate_position(b, white_elo=2650, black_elo=2650, clk_white_s=1800, clk_black_s=1800, tc=classical, ply=20)
            d = res["diagnostics"]
            print(
                f"  {label:<30} -> Human: {fmt_wdl(res['human'])} | SF: {res['stockfish']['cp_white']:+.0f}cp "
                f"| best={res['stockfish']['best_move_san']} pBest={d['p_human_finds_best']:.2f} reg={d['expected_regret_mover']:.3f} gap12={d['sf_gap_1_2']:.3f}"
            )

        print("\n=== TEST 4: RATING ASYMMETRY ON EQUAL POSITION (2800 vs 2450 vs 2750 vs 2750) ===")
        for label, we, be in [
            ("2750 vs 2750 (equal)", 2750, 2750),
            ("2800 vs 2450 (White much higher)", 2800, 2450),
            ("2450 vs 2800 (Black much higher)", 2450, 2800),
        ]:
            res = pred.evaluate_position(b_sharp, white_elo=we, black_elo=be, clk_white_s=3600, clk_black_s=3600, tc=classical, ply=20)
            print(f"  {label:<34} -> Human: {fmt_wdl(res['human'])}")

    finally:
        pred.close()


if __name__ == "__main__":
    main()
