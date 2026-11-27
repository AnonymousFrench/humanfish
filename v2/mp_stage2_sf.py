"""Stage 2 for Move Policy v2: parallel Stockfish 19 d6/d12 best moves + 35k-node candidate evals."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import pandas as pd


def _wdl_exp_mover(wdl_obj: chess.engine.Wdl) -> float:
    w, d, l = wdl_obj.wins / 1000.0, wdl_obj.draws / 1000.0, wdl_obj.losses / 1000.0
    s = w + d + l
    if s <= 0:
        return 0.5
    return (w + 0.5 * d) / s


def _worker_run(args_tuple: tuple[int, list[tuple[int, str, str, float, str]], str, int]) -> list[tuple[int, str, str, str]]:
    wid, items, sf_path, cand_nodes = args_tuple
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
    out: list[tuple[int, str, str, str]] = []
    t0 = time.time()

    try:
        for k, (row_idx, moves_uci, sf_best, sf_exp_m, cands_js) in enumerate(items):
            board = chess.Board()
            if moves_uci:
                for u in moves_uci.split():
                    board.push(chess.Move.from_uci(u))

            cands = json.loads(cands_js)
            if board.is_game_over():
                out.append((row_idx, "", "", json.dumps([])))
                continue

            info_d6 = engine.analyse(board, chess.engine.Limit(depth=6))
            d6_best = info_d6["pv"][0].uci() if info_d6.get("pv") else ""

            info_d12 = engine.analyse(board, chess.engine.Limit(depth=12))
            d12_best = info_d12["pv"][0].uci() if info_d12.get("pv") else ""

            enriched: list[list[Any]] = []
            for uci, p_dsc, rank in cands:
                is_best = 1.0 if (uci == sf_best and sf_best != "") else 0.0
                if is_best > 0.5:
                    drop = 0.0
                else:
                    try:
                        mv = chess.Move.from_uci(uci)
                        if mv not in board.legal_moves:
                            continue
                        ic = engine.analyse(board, chess.engine.Limit(nodes=cand_nodes), root_moves=[mv])
                        exp_m = _wdl_exp_mover(ic["wdl"].pov(board.turn))
                        drop = max(0.0, float(sf_exp_m) - exp_m)
                    except Exception:
                        drop = 0.0
                enriched.append([
                    uci,
                    round(float(p_dsc), 6),
                    int(rank),
                    round(float(drop), 5),
                    int(is_best),
                    1 if (uci == d6_best and d6_best != "") else 0,
                    1 if (uci == d12_best and d12_best != "") else 0,
                ])

            out.append((row_idx, d6_best, d12_best, json.dumps(enriched)))
            if wid == 0 and (k + 1) % 100 == 0:
                rate = (k + 1) / max(0.1, time.time() - t0)
                print(f"  [worker 0] {k+1}/{len(items)} ({rate:.1f} pos/s per core)", flush=True)
    finally:
        engine.quit()

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-parquet", type=Path, required=True)
    parser.add_argument("--out-parquet", type=Path, required=True)
    parser.add_argument("--sf-path", type=str, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 16) - 2))
    parser.add_argument("--cand-nodes", type=int, default=35000)
    args = parser.parse_args()

    t0 = time.time()
    df = pd.read_parquet(args.in_parquet).reset_index(drop=True)
    n = len(df)
    print(f"Loaded {args.in_parquet.name}: {n:,} rows; launching {args.workers} Stockfish workers (cand_nodes={args.cand_nodes})...", flush=True)

    rows = list(zip(
        range(n),
        df["moves_before_uci"].astype(str).tolist(),
        df["sf_best_move_uci"].astype(str).tolist(),
        df["sf_exp_mover"].astype(float).tolist(),
        df["cands_dsc_json"].astype(str).tolist(),
    ))

    chunks = [rows[i :: args.workers] for i in range(args.workers)]
    tasks = [(wid, ch, args.sf_path, args.cand_nodes) for wid, ch in enumerate(chunks) if ch]

    d6_col = [""] * n
    d12_col = [""] * n
    ev_col = ["[]"] * n

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for part in ex.map(_worker_run, tasks):
            for idx, d6b, d12b, js in part:
                d6_col[idx] = d6b
                d12_col[idx] = d12b
                ev_col[idx] = js

    df["sf_d6_best_uci"] = d6_col
    df["sf_d12_best_uci"] = d12_col
    df["cands_eval_json"] = ev_col

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_parquet, index=False)
    print(f"DONE {args.out_parquet.name}: {n:,} rows in {time.time()-t0:.1f}s ({n/(time.time()-t0):.1f} pos/s)", flush=True)


if __name__ == "__main__":
    main()
