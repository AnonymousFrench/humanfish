"""Patch strictly causal clock features onto all 550,001 v2 shards and the November 2026 prospective parquet.

Replays original Lichess Broadcast PGNs and recomputes all 32 clock columns using
`clock_utils.compute_clock_features(..., tc=None, tc_header=hdr.get("TimeControl", ""))`
(zero look-ahead to move 40 or future moves), plus all 7 clock-dependent interaction columns.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np
import pandas as pd
import requests
import zstandard

from build_v2_dataset import iter_human_pgn_blocks
from clock_utils import (
    compute_clock_features,
    infer_time_control_causal,
    is_human_game,
    parse_clk_seconds,
)

HDR = {"User-Agent": "humanfish-causal-clock-patch/1.0"}


def download_needed_months(raw_dir: Path, needed_months: set[str]) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    urls = [
        u.strip()
        for u in requests.get("https://database.lichess.org/broadcast/list.txt", timeout=30).text.splitlines()
        if u.strip()
    ]
    to_dl: list[tuple[str, str]] = []
    for u in urls:
        fname = u.rsplit("/", 1)[-1]
        month = fname.replace("lichess_db_broadcast_", "").replace(".pgn.zst", "")
        if month in needed_months:
            to_dl.append((month, u))
    print(f"[Months] Downloading {len(to_dl)}/{len(needed_months)} monthly broadcast archives...", flush=True)

    def _dl(item: tuple[str, str]) -> tuple[str, Path]:
        month, url = item
        out = raw_dir / f"broadcast_{month}.pgn.zst"
        if not out.exists() or out.stat().st_size == 0:
            for attempt in range(8):
                r = requests.get(url, stream=True, timeout=120, headers=HDR)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(min(60, 2 ** (attempt + 1)))
                    continue
                r.raise_for_status()
                with open(out, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                time.sleep(0.2)
                break
            else:
                raise RuntimeError(f"Failed downloading {url}")
        return month, out

    out_map: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for m, p in ex.map(_dl, to_dl):
            out_map[m] = p
    return out_map


def parse_month_targets(args_tuple: tuple[str, Path, dict[str, list[int]]]) -> tuple[str, dict[tuple[str, int], dict[str, Any]]]:
    month, path, target_plies_by_gid = args_tuple
    results: dict[tuple[str, int], dict[str, Any]] = {}
    needed_gids = set(target_plies_by_gid.keys())
    if not needed_gids:
        return month, results

    with open(path, "rb") as fh:
        dctx = zstandard.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for block in iter_human_pgn_blocks(text, min_elo=2400, max_elo=2900):
                game = chess.pgn.read_game(io.StringIO(block))
                if game is None:
                    continue
                hdr = dict(game.headers)
                if not is_human_game(hdr, min_elo=2400, max_elo=2900):
                    continue
                board = game.board()
                if board.fen() != chess.STARTING_FEN:
                    continue

                moves_uci: list[str] = []
                white_clks: list[float | None] = []
                black_clks: list[float | None] = []
                node = game
                ply = 0
                ok = True
                while node.variations:
                    node = node.variation(0)
                    mv = node.move
                    if mv not in board.legal_moves:
                        ok = False
                        break
                    board.push(mv)
                    moves_uci.append(mv.uci())
                    clk = parse_clk_seconds(node.comment)
                    if ply % 2 == 0:
                        white_clks.append(clk)
                    else:
                        black_clks.append(clk)
                    ply += 1

                if not ok or len(moves_uci) < 16:
                    continue

                fp_raw = f"{hdr.get('Date','')}|{hdr.get('White','')}|{hdr.get('Black','')}|{' '.join(moves_uci[:20])}"
                gid = hashlib.blake2b(fp_raw.encode("utf-8"), digest_size=8).hexdigest()
                if gid not in needed_gids:
                    continue
                if any((gid, p) in results for p in target_plies_by_gid[gid]):
                    continue

                tc_hdr = hdr.get("TimeControl", "")
                for p_idx in target_plies_by_gid[gid]:
                    is_w = (p_idx % 2 == 0)
                    tc_c = infer_time_control_causal(tc_hdr, white_clks, black_clks, ply=p_idx, is_white_to_move=is_w)
                    clk_f = compute_clock_features(
                        ply=p_idx,
                        is_white_to_move=is_w,
                        white_clks=white_clks,
                        black_clks=black_clks,
                        tc=tc_c,
                    )
                    clk_f["tc_category"] = tc_c.category
                    results[(gid, p_idx)] = clk_f

    return month, results


def fetch_and_parse_nov_tours(
    tour_ids: list[str],
    target_plies_by_gid: dict[str, list[int]],
) -> dict[tuple[str, int], dict[str, Any]]:
    results: dict[tuple[str, int], dict[str, Any]] = {}
    needed_gids = set(target_plies_by_gid.keys())

    for tid in tour_ids:
        pgn_text = ""
        for attempt in range(5):
            r = requests.get(f"https://lichess.org/api/broadcast/{tid}.pgn", headers=HDR, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** (attempt + 1))
                continue
            if r.status_code == 200:
                pgn_text = r.text
            break
        time.sleep(0.25)
        if not pgn_text:
            print(f"  [WARN] Empty PGN for Nov tour {tid}", flush=True)
            continue

        stream = io.StringIO(pgn_text)
        matched = 0
        while True:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            hdr = dict(game.headers)
            if not is_human_game(hdr, min_elo=2400, max_elo=2900):
                continue
            board = game.board()
            if board.fen() != chess.STARTING_FEN:
                continue
            moves_uci, w_clks, b_clks = [], [], []
            node = game
            ply = 0
            ok = True
            while node.variations:
                node = node.variation(0)
                mv = node.move
                if mv not in board.legal_moves:
                    ok = False
                    break
                board.push(mv)
                moves_uci.append(mv.uci())
                (w_clks if ply % 2 == 0 else b_clks).append(parse_clk_seconds(node.comment))
                ply += 1
            if not ok or len(moves_uci) < 16:
                continue

            fp = f"{hdr.get('Date','')}|{hdr.get('White','')}|{hdr.get('Black','')}|{' '.join(moves_uci[:20])}"
            gid = hashlib.blake2b(fp.encode("utf-8"), digest_size=8).hexdigest()
            if gid not in needed_gids:
                continue
            tc_hdr = hdr.get("TimeControl", "")
            for p_idx in target_plies_by_gid[gid]:
                if (gid, p_idx) in results:
                    continue
                is_w = (p_idx % 2 == 0)
                tc_c = infer_time_control_causal(tc_hdr, w_clks, b_clks, ply=p_idx, is_white_to_move=is_w)
                clk_f = compute_clock_features(
                    ply=p_idx,
                    is_white_to_move=is_w,
                    white_clks=w_clks,
                    black_clks=b_clks,
                    tc=tc_c,
                )
                clk_f["tc_category"] = tc_c.category
                results[(gid, p_idx)] = clk_f
                matched += 1
        print(f"  [Nov tour {tid}] matched {matched} rows", flush=True)

    return results


def patch_dataframe(df: pd.DataFrame, lookup: dict[tuple[str, int], dict[str, Any]], label: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = df.copy()
    gids = df["game_id"].to_numpy()
    plies = df["ply"].to_numpy()
    n = len(df)

    # Identify all clock columns from one lookup entry
    sample_entry = next(iter(lookup.values()))
    clk_cols = [k for k in sample_entry.keys() if k != "tc_category"]

    old_m40 = df["tc_has_move40"].to_numpy().copy()
    old_m240 = df["moves_to_40"].to_numpy().copy()
    old_inc = df["tc_increment_s"].to_numpy().copy()
    old_cat = df["tc_category"].to_numpy().copy()

    col_arrays: dict[str, np.ndarray] = {c: df[c].to_numpy(dtype=np.float64).copy() for c in clk_cols}
    cat_arr = df["tc_category"].astype(object).to_numpy().copy()

    matched = 0
    missing = 0
    for i in range(n):
        key = (gids[i], int(plies[i]))
        entry = lookup.get(key)
        if entry is None:
            missing += 1
            # Fallback if a rare upstream PGN vanished: conservatively zero out lookahead move40 before move 40
            if df["fullmove"].iat[i] <= 40:
                col_arrays["tc_has_move40"][i] = 0.0
                col_arrays["moves_to_40"][i] = 0.0
                denom = 20.0
                inc = col_arrays["tc_increment_s"][i]
                cm = col_arrays["clk_mover_s"][i]
                co = col_arrays["clk_opp_s"][i]
                cw = col_arrays["clk_white_s"][i]
                cb = col_arrays["clk_black_s"][i]
                col_arrays["log_eff_spm_mover"][i] = np.log1p(cm / denom + inc)
                col_arrays["log_eff_spm_opp"][i] = np.log1p(co / denom + inc)
                col_arrays["eff_spm_ratio_log_white"][i] = np.log(((cw / denom + inc) + 1.0) / ((cb / denom + inc) + 1.0))
            continue
        matched += 1
        for c in clk_cols:
            col_arrays[c][i] = float(entry[c])
        cat_arr[i] = entry["tc_category"]

    for c in clk_cols:
        df[c] = col_arrays[c]
    df["tc_category"] = cat_arr

    # Recompute all 7 clock-dependent interaction columns identically to cpu_worker.py
    tt_mover = df["is_time_trouble_mover"].to_numpy(dtype=np.float64)
    log_clk_mover = df["log_clk_mover"].to_numpy(dtype=np.float64)
    clk_ratio = df["clk_ratio_log_white"].to_numpy(dtype=np.float64)
    tc_blitz = df["tc_is_blitz"].to_numpy(dtype=np.float64)

    df["regret_x_tt_white"] = df["signed_regret_white"].to_numpy(dtype=np.float64) * tt_mover
    df["punish_regret_x_tt_white"] = df["signed_punishable_regret_white"].to_numpy(dtype=np.float64) * tt_mover
    df["regret_x_inv_logclk_white"] = df["signed_regret_white"].to_numpy(dtype=np.float64) / (1.0 + log_clk_mover)
    df["sf_adv_x_clk_ratio"] = (df["sf_exp_white"].to_numpy(dtype=np.float64) - 0.5) * clk_ratio
    df["lc0_adv_x_clk_ratio"] = (df["lc0_exp_white"].to_numpy(dtype=np.float64) - 0.5) * clk_ratio
    df["only_move_x_tt_white"] = df["signed_only_move_white"].to_numpy(dtype=np.float64) * tt_mover
    df["regret_x_blitz"] = df["expected_regret_mover"].to_numpy(dtype=np.float64) * tc_blitz

    stats = {
        "label": label,
        "n_rows": int(n),
        "matched": int(matched),
        "missing": int(missing),
        "match_pct": round(100.0 * matched / max(1, n), 3),
        "changed_tc_has_move40": int(np.sum(old_m40 != df["tc_has_move40"].to_numpy())),
        "changed_moves_to_40": int(np.sum(old_m240 != df["moves_to_40"].to_numpy())),
        "changed_tc_increment_s": int(np.sum(old_inc != df["tc_increment_s"].to_numpy())),
        "changed_tc_category": int(np.sum(old_cat != df["tc_category"].to_numpy())),
        "new_tc_has_move40_1_count": int(np.sum(df["tc_has_move40"].to_numpy() > 0.5)),
    }
    print(f"[Patched {label}] {json.dumps(stats)}", flush=True)
    return df, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-in", type=Path, required=True)
    parser.add_argument("--nov-in", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/causal_work"))
    parser.add_argument("--shards-out", type=Path, required=True)
    parser.add_argument("--nov-out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 16) - 2))
    args = parser.parse_args()

    t0 = time.time()
    shard_files = sorted(args.shards_in.glob("shard_*.parquet"))
    print(f"Scanning {len(shard_files)} shards for (month, game_id, ply) targets...", flush=True)
    targets_by_month: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for sf in shard_files:
        sub = pd.read_parquet(sf, columns=["month", "game_id", "ply"])
        for m, g, p in zip(sub["month"], sub["game_id"], sub["ply"]):
            targets_by_month[m][g].append(int(p))
    print(f"Found {len(targets_by_month)} months across {sum(len(v) for v in targets_by_month.values()):,} games in {time.time()-t0:.1f}s", flush=True)

    # 1. Download monthly archives and recompute strictly causal clocks in parallel
    month_paths = download_needed_months(args.work_dir / "raw", set(targets_by_month.keys()))
    tasks = [(m, month_paths[m], dict(targets_by_month[m])) for m in sorted(month_paths.keys())]

    t1 = time.time()
    main_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for month, res in ex.map(parse_month_targets, tasks):
            main_lookup.update(res)
            print(f"  [{month}] recomputed {len(res):6d} rows", flush=True)
    print(f"Recomputed {len(main_lookup):,} main rows in {time.time()-t1:.1f}s", flush=True)

    # 2. Patch all 64 shards
    args.shards_out.mkdir(parents=True, exist_ok=True)
    agg = {"n_rows": 0, "matched": 0, "missing": 0, "changed_tc_has_move40": 0, "changed_moves_to_40": 0, "changed_tc_increment_s": 0, "changed_tc_category": 0, "new_tc_has_move40_1_count": 0}
    for sf in shard_files:
        df_s = pd.read_parquet(sf)
        df_p, st = patch_dataframe(df_s, main_lookup, sf.name)
        df_p.to_parquet(args.shards_out / sf.name, index=False)
        for k in agg:
            agg[k] += st[k]
    print(f"\n[ALL 64 SHARDS SUMMARY] {json.dumps(agg)}", flush=True)

    # 3. Fetch & patch November 2026 prospective parquet
    df_nov = pd.read_parquet(args.nov_in)
    nov_targets: dict[str, list[int]] = defaultdict(list)
    for g, p in zip(df_nov["game_id"], df_nov["ply"]):
        nov_targets[g].append(int(p))
    nov_tours = sorted(df_nov["tour_id"].unique().tolist())
    print(f"\n[Nov 2026] Fetching {len(nov_tours)} tournament PGNs for {len(df_nov)} rows...", flush=True)
    nov_lookup = fetch_and_parse_nov_tours(nov_tours, dict(nov_targets))
    df_nov_p, nov_stats = patch_dataframe(df_nov, nov_lookup, "prospective_nov2026")
    args.nov_out.parent.mkdir(parents=True, exist_ok=True)
    df_nov_p.to_parquet(args.nov_out, index=False)

    summary = {"shards": agg, "nov2026": nov_stats, "elapsed_s": round(time.time() - t0, 1)}
    (args.shards_out / "causal_patch_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE patching causal clocks in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
