"""Two-stage feature extraction: Stage A (batched DSC-23M) + Stage B (parallel Stockfish 19)."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import chess.engine
import pandas as pd
import torch

from features_core import (
    add_interaction_features,
    compute_board_features,
    extract_dsc_summary,
    extract_stockfish_and_regret_features,
    replay_board,
)

DEFAULT_SF = "/home/pmux/human-eval-bar/bin/stockfish/stockfish-linux-x86-64-universal"


def run_stage_a_dsc(
    df: pd.DataFrame,
    model_id: str = "dsc-23m",
    batch_size: int = 64,
    out_path: Path | None = None,
) -> pd.DataFrame:
    from chessds_dsc import DSC, PositionInput

    torch.set_num_threads(max(1, os.cpu_count() or 4))
    t0 = time.time()
    model = DSC.load(model_id)
    print(f"[Stage A] Loaded {model_id} in {time.time() - t0:.1f}s", flush=True)

    n = len(df)
    dsc_rows: list[dict[str, Any]] = []
    t_start = time.time()

    for start in range(0, n, batch_size):
        chunk = df.iloc[start : start + batch_size]
        items: list[PositionInput] = []
        is_white_flags: list[bool] = []
        for row in chunk.itertuples(index=False):
            board = replay_board(row.moves_before_uci)
            is_white_flags.append(bool(row.is_white_to_move))
            tc_str = row.tc_category if row.tc_category in ("classical", "rapid", "blitz") else "classical"
            items.append(
                PositionInput(
                    board=board,
                    white_elo=float(row.white_elo),
                    black_elo=float(row.black_elo),
                    time_control=tc_str,
                    rating_system="fide",
                )
            )

        preds = model.predict_batch(items)
        for pred, is_w in zip(preds, is_white_flags):
            feats, top_moves = extract_dsc_summary(pred, is_white_to_move=is_w, top_k=5)
            feats["dsc_top_moves_json"] = json.dumps(top_moves)
            dsc_rows.append(feats)

        done = min(start + batch_size, n)
        if done % 1024 == 0 or done == n:
            elapsed = time.time() - t_start
            rate = done / max(elapsed, 1e-6)
            eta = (n - done) / max(rate, 1e-6)
            print(f"[Stage A] {done}/{n} ({rate:.1f} pos/s, ETA {eta:.0f}s)", flush=True)

    dsc_df = pd.DataFrame(dsc_rows)
    merged = pd.concat([df.reset_index(drop=True), dsc_df.reset_index(drop=True)], axis=1)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(out_path, index=False)
        print(f"[Stage A] Saved checkpoint to {out_path}", flush=True)
    return merged


def _sf_worker_main(
    worker_id: int,
    records: list[tuple[int, dict[str, Any]]],
    sf_path: str,
    shallow_depth: int,
    deep_nodes: int,
    cand_nodes: int,
    multipv: int,
    shard_out: str,
    progress_queue: mp.Queue,
) -> None:
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
    rows: list[dict[str, Any]] = []
    try:
        for i, (orig_idx, rec) in enumerate(records, start=1):
            board = replay_board(rec["moves_before_uci"])
            board_feats = compute_board_features(board)
            dsc_top_moves = json.loads(rec["dsc_top_moves_json"])
            dsc_feats = {
                "dsc_exp_white": rec["dsc_exp_white"],
                "dsc_d_white": rec["dsc_d_white"],
            }
            sf_feats = extract_stockfish_and_regret_features(
                engine=engine,
                board=board,
                dsc_feats=dsc_feats,
                dsc_top_moves=dsc_top_moves,
                shallow_depth=shallow_depth,
                deep_nodes=deep_nodes,
                cand_nodes=cand_nodes,
                multipv=multipv,
            )
            combined = {**rec, **board_feats, **sf_feats}
            inter = add_interaction_features(combined)
            rows.append({"_orig_idx": orig_idx, **board_feats, **sf_feats, **inter})
            if i % 25 == 0:
                progress_queue.put(25)
        rem = len(records) % 25
        if rem:
            progress_queue.put(rem)
    finally:
        try:
            engine.quit()
        except Exception:
            pass
    pd.DataFrame(rows).to_parquet(shard_out, index=False)


def run_stage_b_stockfish(
    df: pd.DataFrame,
    sf_path: str = DEFAULT_SF,
    workers: int = 4,
    shallow_depth: int = 5,
    deep_nodes: int = 50000,
    cand_nodes: int = 15000,
    multipv: int = 5,
    out_path: Path | None = None,
) -> pd.DataFrame:
    cols_needed = [
        "moves_before_uci",
        "dsc_top_moves_json",
        "dsc_exp_white",
        "dsc_d_white",
        "is_white_to_move",
        "is_time_trouble_mover",
        "log_clk_mover",
        "clk_ratio_log_white",
        "elo_mover",
        "elo_diff_white",
        "tc_is_blitz",
    ]
    records = df[cols_needed].to_dict(orient="records")
    n = len(records)
    n_workers = min(workers, max(1, n))

    # Round-robin shard assignment balances easy/hard positions evenly across workers
    shards: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(n_workers)]
    for idx, rec in enumerate(records):
        shards[idx % n_workers].append((idx, rec))

    ctx = mp.get_context("spawn")
    progress_q = ctx.Queue()
    shard_paths = [f"/tmp/sf_shard_{os.getpid()}_{w}.parquet" for w in range(n_workers)]
    procs: list[mp.Process] = []

    print(
        f"[Stage B] Starting Stockfish ({n_workers} workers, d{shallow_depth} + {deep_nodes}n MultiPV={multipv} + {cand_nodes}n cands) on {n} positions...",
        flush=True,
    )
    t_start = time.time()
    for w in range(n_workers):
        p = ctx.Process(
            target=_sf_worker_main,
            args=(
                w,
                shards[w],
                sf_path,
                shallow_depth,
                deep_nodes,
                cand_nodes,
                multipv,
                shard_paths[w],
                progress_q,
            ),
        )
        p.start()
        procs.append(p)

    done = 0
    last_log = 0
    while done < n:
        try:
            inc = progress_q.get(timeout=2.0)
            done += inc
        except Exception:
            if all(not p.is_alive() for p in procs):
                break
        if done - last_log >= 500 or done == n:
            elapsed = time.time() - t_start
            rate = done / max(elapsed, 1e-6)
            eta = (n - done) / max(rate, 1e-6)
            print(f"[Stage B] {done}/{n} ({rate:.1f} pos/s, ETA {eta:.0f}s)", flush=True)
            last_log = done

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Stockfish worker failed with exit code {p.exitcode}")

    shard_dfs = [pd.read_parquet(sp) for sp in shard_paths]
    for sp in shard_paths:
        try:
            os.remove(sp)
        except OSError:
            pass

    sf_df = pd.concat(shard_dfs, ignore_index=True).sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    full = pd.concat([df.reset_index(drop=True), sf_df], axis=1)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        full.to_parquet(out_path, index=False)
        print(f"[Stage B] Saved final feature table ({len(full)} rows x {full.shape[1]} cols) to {out_path}", flush=True)
    return full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/home/pmux/human-eval-bar/data/sampled_positions.parquet"))
    parser.add_argument("--dsc-out", type=Path, default=Path("/home/pmux/human-eval-bar/data/dsc_stage.parquet"))
    parser.add_argument("--out", type=Path, default=Path("/home/pmux/human-eval-bar/data/full_features.parquet"))
    parser.add_argument("--model-id", type=str, default="dsc-23m")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shallow-depth", type=int, default=5)
    parser.add_argument("--deep-nodes", type=int, default=50000)
    parser.add_argument("--cand-nodes", type=int, default=15000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-stage-a", action="store_true")
    args = parser.parse_args()

    if args.skip_stage_a and args.dsc_out.exists():
        df_a = pd.read_parquet(args.dsc_out)
        if args.limit:
            df_a = df_a.iloc[: args.limit].copy()
        print(f"[Stage A] Loaded existing checkpoint {args.dsc_out} ({len(df_a)} rows)", flush=True)
    else:
        df = pd.read_parquet(args.input)
        if args.limit:
            df = df.iloc[: args.limit].copy()
        df_a = run_stage_a_dsc(df, model_id=args.model_id, batch_size=args.batch_size, out_path=args.dsc_out)

    run_stage_b_stockfish(
        df_a,
        workers=args.workers,
        shallow_depth=args.shallow_depth,
        deep_nodes=args.deep_nodes,
        cand_nodes=args.cand_nodes,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
