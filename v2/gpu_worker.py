"""GPU Spot worker: runs DSC-150M (bfloat16 CUDA) + Leela Chess Zero (lc0 CUDA) on GCS shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import pandas as pd
import torch


def replay_board(moves_before_uci: str) -> chess.Board:
    board = chess.Board()
    if moves_before_uci:
        for uci in moves_before_uci.split():
            board.push_uci(uci)
    return board


def gcs_exists(uri: str) -> bool:
    r = subprocess.run(["gcloud", "storage", "ls", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def run_dsc_on_df(
    df: pd.DataFrame,
    dsc_model: Any,
    batch_size: int = 128,
) -> pd.DataFrame:
    from chessds_dsc import PositionInput

    n = len(df)
    rows: list[dict[str, Any]] = []
    t0 = time.time()

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, n, batch_size):
            chunk = df.iloc[start : start + batch_size]
            items: list[PositionInput] = []
            is_white_flags: list[bool] = []
            for r in chunk.itertuples(index=False):
                b = replay_board(r.moves_before_uci)
                is_white_flags.append(bool(r.is_white_to_move))
                tc_str = r.tc_category if r.tc_category in ("classical", "rapid", "blitz") else "classical"
                items.append(
                    PositionInput(
                        board=b,
                        white_elo=float(r.white_elo),
                        black_elo=float(r.black_elo),
                        time_control=tc_str,
                        rating_system="fide",
                    )
                )

            preds = dsc_model.predict_batch(items)
            for pred, is_w in zip(preds, is_white_flags):
                w_m = float(pred.wdl.win)
                d_m = float(pred.wdl.draw)
                l_m = float(pred.wdl.loss)
                if is_w:
                    w_w, d_w, l_w = w_m, d_m, l_m
                else:
                    w_w, d_w, l_w = l_m, d_m, w_m

                mv_items = sorted(pred.moves.items(), key=lambda kv: -kv[1])
                probs = [float(p) for _, p in mv_items if p > 0.0]
                entropy = -sum(p * math.log(p + 1e-12) for p in probs)
                top5 = [(uci, float(p)) for uci, p in mv_items[:5]]
                p1 = top5[0][1] if len(top5) >= 1 else 0.0
                p2 = top5[1][1] if len(top5) >= 2 else 0.0
                p3 = top5[2][1] if len(top5) >= 3 else 0.0
                p5 = sum(p for _, p in top5)

                rows.append(
                    {
                        "dsc_w_white": w_w,
                        "dsc_d_white": d_w,
                        "dsc_l_white": l_w,
                        "dsc_exp_white": w_w + 0.5 * d_w,
                        "dsc_exp_mover": w_m + 0.5 * d_m,
                        "dsc_entropy": entropy,
                        "dsc_eff_moves": math.exp(entropy),
                        "dsc_top1_p": p1,
                        "dsc_top2_p": p2,
                        "dsc_top3_p": p3,
                        "dsc_top1_minus_top2": p1 - p2,
                        "dsc_top5_mass": p5,
                        "dsc_top1_uci": top5[0][0] if top5 else "",
                        "dsc_top_moves_json": json.dumps(top5),
                    }
                )

    elapsed = time.time() - t0
    print(f"  [DSC-150M] {n} pos in {elapsed:.1f}s ({n / max(elapsed, 1e-6):.1f} pos/s)", flush=True)
    return pd.DataFrame(rows)


def _wdl_probs(wdl_obj: chess.engine.Wdl) -> tuple[float, float, float]:
    w = wdl_obj.wins / 1000.0
    d = wdl_obj.draws / 1000.0
    l = wdl_obj.losses / 1000.0
    s = w + d + l
    if s <= 0:
        return 0.333, 0.334, 0.333
    return w / s, d / s, l / s


def run_lc0_on_df(
    df: pd.DataFrame,
    lc0_bin: str,
    weights_path: str,
    nodes: int = 200,
    n_engines: int = 4,
) -> pd.DataFrame:
    """Run multiple concurrent lc0 CUDA engines sharing the L4 GPU for high throughput."""
    n = len(df)
    moves_list = df["moves_before_uci"].tolist()
    results: list[dict[str, Any] | None] = [None] * n

    q: queue.Queue[int | None] = queue.Queue()
    for i in range(n):
        q.put(i)
    for _ in range(n_engines):
        q.put(None)

    errors: list[Exception] = []
    t0 = time.time()

    def _worker(wid: int) -> None:
        engine = chess.engine.SimpleEngine.popen_uci(
            [
                lc0_bin,
                f"--weights={weights_path}",
                "--backend=cuda-fp16",
                "--threads=2",
                "--minibatch-size=64",
                "--nncache=200000",
            ]
        )
        engine.configure({"UCI_ShowWDL": True})
        try:
            while True:
                idx = q.get()
                if idx is None:
                    break
                board = replay_board(moves_list[idx])
                info = engine.analyse(board, chess.engine.Limit(nodes=nodes))
                w_w, d_w, l_w = _wdl_probs(info["wdl"].white())
                w_m, d_m, _ = _wdl_probs(info["wdl"].pov(board.turn))
                cp = info["score"].white().score(mate_score=1500)
                cp_w = float(max(-1500, min(1500, cp if cp is not None else 0)))
                best_uci = info["pv"][0].uci() if info.get("pv") else ""
                results[idx] = {
                    "lc0_w_white": w_w,
                    "lc0_d_white": d_w,
                    "lc0_l_white": l_w,
                    "lc0_exp_white": w_w + 0.5 * d_w,
                    "lc0_exp_mover": w_m + 0.5 * d_m,
                    "lc0_cp_white": cp_w,
                    "lc0_depth": float(info.get("depth", 0)),
                    "lc0_best_move_uci": best_uci,
                }
        except Exception as exc:
            errors.append(exc)
        finally:
            try:
                engine.quit()
            except Exception:
                pass

    threads = [threading.Thread(target=_worker, args=(w,), daemon=True) for w in range(n_engines)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise RuntimeError(f"lc0 worker error: {errors[0]}")

    elapsed = time.time() - t0
    print(f"  [Lc0 {nodes}n x{n_engines}] {n} pos in {elapsed:.1f}s ({n / max(elapsed, 1e-6):.1f} pos/s)", flush=True)
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gcs-prefix", default="gs://claudetests-482301-human-eval-bar/v2")
    parser.add_argument("--bin-dir", type=Path, default=Path("/tmp/bin"))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/gpu_work"))
    parser.add_argument("--shards", type=str, required=True, help="Comma-separated shard indices, e.g. 0,1,2,3")
    parser.add_argument("--dsc-batch", type=int, default=128)
    parser.add_argument("--lc0-nodes", type=int, default=200)
    parser.add_argument("--lc0-engines", type=int, default=4)
    args = parser.parse_args()

    from chessds_dsc import DSC

    args.work_dir.mkdir(parents=True, exist_ok=True)
    shard_ids = [int(x.strip()) for x in args.shards.split(",") if x.strip()]

    t0 = time.time()
    dsc_model = DSC.load(
        checkpoint_path=args.bin_dir / "dsc-150m-v1.safetensors",
        device="cuda",
    )
    print(f"Loaded DSC-150M on CUDA in {time.time() - t0:.1f}s", flush=True)

    lc0_bin = str(args.bin_dir / "lc0-cuda")
    lc0_net = str(args.bin_dir / "lc0_net.pb.gz")

    for sid in shard_ids:
        out_uri = f"{args.gcs_prefix}/gpu_done/shard_{sid:03d}.parquet"
        if gcs_exists(out_uri):
            print(f"[Shard {sid:03d}] Already exists at {out_uri}, skipping.", flush=True)
            continue

        in_uri = f"{args.gcs_prefix}/shards/shard_{sid:03d}.parquet"
        local_in = args.work_dir / f"in_{sid:03d}.parquet"
        local_out = args.work_dir / f"out_{sid:03d}.parquet"
        print(f"\n[Shard {sid:03d}] Downloading {in_uri}...", flush=True)
        subprocess.run(["gcloud", "storage", "cp", in_uri, str(local_in)], check=True)
        df = pd.read_parquet(local_in)

        dsc_df = run_dsc_on_df(df, dsc_model, batch_size=args.dsc_batch)
        lc0_df = run_lc0_on_df(df, lc0_bin, lc0_net, nodes=args.lc0_nodes, n_engines=args.lc0_engines)

        merged = pd.concat([df.reset_index(drop=True), dsc_df, lc0_df], axis=1)
        merged.to_parquet(local_out, index=False)
        subprocess.run(["gcloud", "storage", "cp", str(local_out), out_uri], check=True)
        print(f"[Shard {sid:03d}] Uploaded {len(merged)} rows to {out_uri}", flush=True)

        # Clean temp files to preserve disk space
        try:
            local_in.unlink(missing_ok=True)
            local_out.unlink(missing_ok=True)
        except OSError:
            pass

    print("ALL ASSIGNED GPU SHARDS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
