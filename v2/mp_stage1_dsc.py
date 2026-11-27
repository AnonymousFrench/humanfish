"""Stage 1 for Move Policy v2: assemble 123.1k positions (80k train + all val/dev-test/Nov2026)
and fill exact DSC-150M probability for sf_best_move_uci whenever it falls outside top-5 (zero truncation)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd
import torch

KEEP_COLS = [
    "game_id", "month", "split", "event", "white", "black",
    "white_elo", "black_elo", "elo_mover", "elo_diff_mover",
    "tc_category", "tc_is_classical", "tc_is_rapid", "tc_is_blitz",
    "ply", "fullmove", "is_white_to_move",
    "moves_before_uci", "actual_move_uci", "sf_best_move_uci",
    "sf_exp_mover", "sf_gap_1_2", "sf_cp_abs", "sf_depth_gap_abs",
    "sf_d6_agrees_best", "sf_d12_agrees_best",
    "in_check", "legal_move_count", "game_phase",
    "clk_mover_s", "log_clk_mover", "log_eff_spm_mover", "clk_ratio_log_mover",
    "is_time_trouble_mover",
    "dsc_entropy", "dsc_top1_p", "dsc_top1_minus_top2", "dsc_top_moves_json",
    "p_human_finds_best", "p_human_blunder_08",
]


def replay_board(moves_uci: str) -> chess.Board:
    b = chess.Board()
    if moves_uci:
        for u in moves_uci.split():
            b.push(chess.Move.from_uci(u))
    return b


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--nov-parquet", type=Path, required=True)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-n", type=int, default=80000)
    parser.add_argument("--n-out-shards", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from chessds_dsc import DSC, PositionInput

    t0 = time.time()
    files = sorted(args.shards_dir.glob("shard_*.parquet"))
    dfs = [pd.read_parquet(f, columns=KEEP_COLS) for f in files]
    df_main = pd.concat(dfs, ignore_index=True)
    df_nov = pd.read_parquet(args.nov_parquet)
    df_nov["tour_id"] = df_nov["tour_id"].astype(str)
    df_main["tour_id"] = ""

    cols_all = KEEP_COLS + ["tour_id"]
    df_tr = df_main[df_main["split"] == "train"][cols_all]
    df_val = df_main[df_main["split"] == "val"][cols_all]
    df_te = df_main[df_main["split"] == "test"][cols_all]
    df_nov = df_nov[cols_all]

    # Sample train cleanly by whole game_id so game structure is preserved
    rng = np.random.default_rng(args.seed)
    tr_gids = np.array(df_tr["game_id"].unique().tolist(), dtype=object)
    rng.shuffle(tr_gids)
    frac = min(1.0, args.train_n / max(1, len(df_tr)))
    keep_g = set(tr_gids[: int(round(len(tr_gids) * frac))])
    df_tr_s = df_tr[df_tr["game_id"].isin(keep_g)].reset_index(drop=True)

    df = pd.concat([df_tr_s, df_val, df_te, df_nov], ignore_index=True)
    print(
        f"Assembled {len(df):,} rows (train={len(df_tr_s):,}, val={len(df_val):,}, dev={len(df_te):,}, nov={len(df_nov):,}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Identify rows where sf_best_move_uci is NOT inside dsc_top_moves_json top-5
    missing_idx: list[int] = []
    exact_sf_p = np.zeros(len(df), dtype=np.float64)
    cands_list: list[list[list[Any]]] = []

    for i, (js, sf_best) in enumerate(zip(df["dsc_top_moves_json"], df["sf_best_move_uci"])):
        mvs = json.loads(js)[:5]
        cands = [[u, float(p), rk] for rk, (u, p) in enumerate(mvs)]
        found = next((float(p) for u, p in mvs if u == sf_best), None)
        if found is not None:
            exact_sf_p[i] = found
        elif sf_best:
            missing_idx.append(i)
        cands_list.append(cands)

    print(
        f"Rows needing exact DSC-150M lookup for sf_best outside top-5: {len(missing_idx):,} ({100.0*len(missing_idx)/len(df):.2f}%)",
        flush=True,
    )

    if missing_idx:
        t1 = time.time()
        dsc = DSC.load(checkpoint_path=args.bin_dir / "dsc-150m-v1.safetensors", device="cuda")
        bs = 128
        for start in range(0, len(missing_idx), bs):
            batch_i = missing_idx[start : start + bs]
            items = [
                PositionInput(
                    board=replay_board(df["moves_before_uci"].iat[idx]),
                    white_elo=float(df["white_elo"].iat[idx]),
                    black_elo=float(df["black_elo"].iat[idx]),
                    time_control=str(df["tc_category"].iat[idx]) if str(df["tc_category"].iat[idx]) in ("classical", "rapid", "blitz") else "classical",
                    rating_system="fide",
                )
                for idx in batch_i
            ]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                preds = dsc.predict_batch(items)
            for idx, pred in zip(batch_i, preds):
                sf_best = str(df["sf_best_move_uci"].iat[idx])
                pr = float(pred.moves.get(sf_best, 0.0))
                exact_sf_p[idx] = pr
                # Compute true rank of sf_best inside pred.moves
                higher = sum(1 for v in pred.moves.values() if float(v) > pr)
                cands_list[idx].append([sf_best, pr, int(min(15, higher))])
            if (start // bs) % 15 == 0:
                print(f"  DSC lookup {min(len(missing_idx), start + bs)}/{len(missing_idx)} ({time.time()-t1:.1f}s)", flush=True)
        print(f"Finished exact DSC-150M lookups in {time.time()-t1:.1f}s!", flush=True)

    df["exact_p_dsc_sf_best"] = exact_sf_p
    df["cands_dsc_json"] = [json.dumps(c) for c in cands_list]

    # Deterministic shuffle across output shards so every SF worker gets equal work
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    for s in range(args.n_out_shards):
        a = (s * n) // args.n_out_shards
        b = ((s + 1) * n) // args.n_out_shards
        out_p = args.out_dir / f"mp_shard_{s}.parquet"
        df.iloc[a:b].to_parquet(out_p, index=False)
        print(f"Wrote {out_p.name}: {b - a:,} rows", flush=True)


if __name__ == "__main__":
    main()
