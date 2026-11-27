"""Evaluate real held-out 2700+ broadcast games move-by-move and export traces for inspection."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import zstandard

from clock_utils import infer_time_control, is_human_game, parse_clk_seconds
from dataset_builder import iter_human_pgn_blocks
from predictor import HumanEvalPredictor


def find_super_gm_games(pgn_zst_path: Path, min_elo: int = 2700, limit: int = 5) -> list[dict[str, Any]]:
    """Find decisive classical 2700+ games with clocks from a broadcast archive."""
    found: list[dict[str, Any]] = []
    with open(pgn_zst_path, "rb") as fh:
        dctx = zstandard.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for block in iter_human_pgn_blocks(text, min_elo=min_elo, max_elo=2900):
                game = chess.pgn.read_game(io.StringIO(block))
                if game is None:
                    continue
                hdr = dict(game.headers)
                if not is_human_game(hdr, min_elo=min_elo, max_elo=2900):
                    continue
                moves_uci: list[str] = []
                moves_san: list[str] = []
                white_clks: list[float | None] = []
                black_clks: list[float | None] = []
                board = game.board()
                node = game
                ply = 0
                ok = True
                while node.variations:
                    node = node.variation(0)
                    mv = node.move
                    if mv not in board.legal_moves:
                        ok = False
                        break
                    moves_san.append(board.san(mv))
                    board.push(mv)
                    moves_uci.append(mv.uci())
                    clk = parse_clk_seconds(node.comment)
                    if ply % 2 == 0:
                        white_clks.append(clk)
                    else:
                        black_clks.append(clk)
                    ply += 1
                if not ok or len(moves_uci) < 40:
                    continue
                w_valid = sum(c is not None for c in white_clks)
                b_valid = sum(c is not None for c in black_clks)
                if w_valid < 0.8 * len(white_clks) or b_valid < 0.8 * len(black_clks):
                    continue
                tc = infer_time_control(hdr.get("TimeControl", ""), white_clks, black_clks)
                if tc.category != "classical":
                    continue
                # Prefer decisive games first for interesting turning points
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
                        "white_clks": white_clks,
                        "black_clks": black_clks,
                    }
                )
    # Sort: decisive games with longest interesting battles first
    found.sort(key=lambda g: (g["result"] != "1/2-1/2", g["white_elo"] + g["black_elo"]), reverse=True)
    return found[:limit]


def trace_game(pred: HumanEvalPredictor, g: dict[str, Any], step: int = 1) -> dict[str, Any]:
    """Evaluate a full game move-by-move with exact pre-move clocks."""
    board = chess.Board()
    tc = g["tc"]
    w_clks = g["white_clks"]
    b_clks = g["black_clks"]

    def _clk(arr: list[float | None], idx: int) -> float:
        for j in range(idx, max(-1, idx - 3), -1):
            if 0 <= j < len(arr) and arr[j] is not None:
                return float(arr[j])
        return tc.initial_s

    frames: list[dict[str, Any]] = []
    for ply in range(len(g["moves_uci"])):
        if ply >= 8 and ply % step == 0:
            is_white = (ply % 2 == 0)
            mi = ply // 2
            cw = _clk(w_clks, mi - 1) if is_white else _clk(w_clks, mi)
            cb = _clk(b_clks, mi - 1)
            prev_w = _clk(w_clks, mi - 2) if is_white else _clk(w_clks, mi - 1)
            prev_b = _clk(b_clks, mi - 2)
            tw = max(0.0, prev_w - cw + tc.increment_s) if (cw - prev_w) <= 300 else 0.0
            tb = max(0.0, prev_b - cb + tc.increment_s) if (cb - prev_b) <= 300 else 0.0

            ev = pred.evaluate_position(
                board=board,
                white_elo=g["white_elo"],
                black_elo=g["black_elo"],
                clk_white_s=cw,
                clk_black_s=cb,
                tc=tc,
                think_prev_white_s=tw,
                think_prev_black_s=tb,
                ply=ply,
            )
            ev["ply"] = ply
            ev["played_san"] = g["moves_san"][ply]
            ev["played_uci"] = g["moves_uci"][ply]
            frames.append(ev)

        board.push_uci(g["moves_uci"][ply])

    return {
        "meta": {
            "event": g["event"],
            "date": g["date"],
            "white": g["white"],
            "black": g["black"],
            "white_elo": g["white_elo"],
            "black_elo": g["black_elo"],
            "result": g["result"],
            "tc_category": tc.category,
            "tc_initial_s": tc.initial_s,
            "tc_increment_s": tc.increment_s,
            "total_plies": len(g["moves_uci"]),
        },
        "frames": frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pgn-zst", type=Path, default=Path("/home/pmux/human-eval-bar/data/broadcast_2026-10.pgn.zst"))
    parser.add_argument("--out", type=Path, default=Path("/home/pmux/human-eval-bar/artifacts/sample_supergm_traces.json"))
    parser.add_argument("--n-games", type=int, default=3)
    parser.add_argument("--step", type=int, default=2)
    args = parser.parse_args()

    games = find_super_gm_games(args.pgn_zst, min_elo=2700, limit=args.n_games)
    print(f"Found {len(games)} held-out classical 2700+ games in {args.pgn_zst.name}:")
    for g in games:
        print(f"  {g['white']} ({g['white_elo']}) vs {g['black']} ({g['black_elo']}) -> {g['result']} [{g['event']}] ({len(g['moves_uci'])} plies)")

    pred = HumanEvalPredictor()
    traces = []
    try:
        for g in games:
            tr = trace_game(pred, g, step=args.step)
            traces.append(tr)
            m = tr["meta"]
            print(f"\n=== {m['white']} ({m['white_elo']}) vs {m['black']} ({m['black_elo']}) [{m['result']}] ===")
            print(f"{'Move':<8} {'Played':<7} {'Clk W/B':<13} {'SF cp':>7} {'SF W/D/B':>15} {'Human W/D/B':>17} {'Regret':>7} {'SF Best':<7}")
            for f in tr["frames"]:
                mv_lbl = f"{f['fullmove']}{'.' if f['turn']=='white' else '...'}"
                cw = int(f["diagnostics"]["clk_white_s"] // 60)
                cb = int(f["diagnostics"]["clk_black_s"] // 60)
                sf = f["stockfish"]
                hu = f["human"]
                print(
                    f"{mv_lbl:<8} {f['played_san']:<7} {cw:3d}m / {cb:3d}m   {sf['cp_white']:+7.0f} "
                    f"{sf['white']*100:4.0f}/{sf['draw']*100:4.0f}/{sf['black']*100:4.0f}   "
                    f"{hu['white']*100:4.1f}/{hu['draw']*100:4.1f}/{hu['black']*100:4.1f}  "
                    f"{f['diagnostics']['expected_regret_mover']:7.3f} {sf['best_move_san']:<7}"
                )
    finally:
        pred.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(traces, fh, indent=2)
    print(f"\nSaved {len(traces)} game traces to {args.out}")


if __name__ == "__main__":
    main()
