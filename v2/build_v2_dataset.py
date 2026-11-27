"""Parallel multi-year Lichess Broadcast ingestion & 64-shard GCS builder for HumanFish."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn
import pandas as pd
import requests
import zstandard

from clock_utils import (
    compute_clock_features,
    infer_time_control_causal,
    is_human_game,
    parse_clk_seconds,
)

RESULT_TO_LABEL = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}
HDR_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')


def split_for_month(month: str) -> str:
    if month <= "2026-06":
        return "train"
    if month in ("2026-07", "2026-08"):
        return "val"
    return "test"


def iter_human_pgn_blocks(text_stream: io.TextIOBase, min_elo: int = 2400, max_elo: int = 2900) -> Iterator[str]:
    headers: dict[str, str] = {}
    lines: list[str] = []
    in_moves = False
    has_clk = False

    def _emit() -> str | None:
        if lines and has_clk and is_human_game(headers, min_elo=min_elo, max_elo=max_elo):
            return "".join(lines)
        return None

    for line in text_stream:
        if line.startswith("["):
            if in_moves:
                blk = _emit()
                if blk is not None:
                    yield blk
                headers = {}
                lines = []
                in_moves = False
                has_clk = False
            m = HDR_RE.match(line)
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
        blk = _emit()
        if blk is not None:
            yield blk


def sample_plies(num_plies: int, n_samples: int, rng: random.Random) -> list[int]:
    lo = 12
    hi = num_plies - 1
    if hi <= lo:
        return []
    candidates = list(range(lo, hi + 1))
    if len(candidates) <= n_samples:
        return candidates
    chosen: list[int] = []
    span = len(candidates)
    for k in range(n_samples):
        a = int(k * span / n_samples)
        b = max(a + 1, int((k + 1) * span / n_samples))
        chosen.append(candidates[rng.randrange(a, b)])
    return sorted(set(chosen))


def parse_one_month(args_tuple: tuple[str, Path, int, int]) -> tuple[str, list[dict]]:
    month, path, plies_per_game, seed = args_tuple
    rng = random.Random(seed)
    rows: list[dict] = []
    seen_local: set[str] = set()
    split = split_for_month(month)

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

                w_valid = sum(c is not None for c in white_clks)
                b_valid = sum(c is not None for c in black_clks)
                if w_valid < 0.6 * len(white_clks) or b_valid < 0.6 * len(black_clks):
                    continue

                fp_raw = f"{hdr.get('Date','')}|{hdr.get('White','')}|{hdr.get('Black','')}|{' '.join(moves_uci[:20])}"
                game_id = hashlib.blake2b(fp_raw.encode("utf-8"), digest_size=8).hexdigest()
                if game_id in seen_local:
                    continue
                seen_local.add(game_id)

                tc_hdr = hdr.get("TimeControl", "")
                w_elo = int(hdr["WhiteElo"])
                b_elo = int(hdr["BlackElo"])
                plies = sample_plies(len(moves_uci), plies_per_game, rng)
                for p_idx in plies:
                    is_white = (p_idx % 2 == 0)
                    tc = infer_time_control_causal(
                        tc_hdr, white_clks, black_clks, ply=p_idx, is_white_to_move=is_white
                    )
                    clk_feats = compute_clock_features(
                        ply=p_idx,
                        is_white_to_move=is_white,
                        white_clks=white_clks,
                        black_clks=black_clks,
                        tc=tc,
                    )
                    row = {
                        "game_id": game_id,
                        "month": month,
                        "split": split,
                        "date": hdr.get("Date", ""),
                        "event": hdr.get("Event", ""),
                        "white": hdr.get("White", ""),
                        "black": hdr.get("Black", ""),
                        "white_elo": w_elo,
                        "black_elo": b_elo,
                        "avg_elo": 0.5 * (w_elo + b_elo),
                        "elo_diff_white": w_elo - b_elo,
                        "elo_mover": w_elo if is_white else b_elo,
                        "elo_opp": b_elo if is_white else w_elo,
                        "elo_diff_mover": (w_elo - b_elo) if is_white else (b_elo - w_elo),
                        "result": hdr["Result"],
                        "label": RESULT_TO_LABEL[hdr["Result"]],
                        "tc_category": tc.category,
                        "ply": p_idx,
                        "fullmove": p_idx // 2 + 1,
                        "is_white_to_move": int(is_white),
                        "total_plies": len(moves_uci),
                        "moves_before_uci": " ".join(moves_uci[:p_idx]),
                        "actual_move_uci": moves_uci[p_idx],
                    }
                    row.update(clk_feats)
                    rows.append(row)

    return month, rows


def download_all_months(raw_dir: Path) -> list[tuple[str, Path]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    urls = [u.strip() for u in requests.get("https://database.lichess.org/broadcast/list.txt", timeout=30).text.splitlines() if u.strip()]
    print(f"Found {len(urls)} broadcast monthly files.", flush=True)

    def _dl(url: str) -> tuple[str, Path]:
        fname = url.rsplit("/", 1)[-1]
        month = fname.replace("lichess_db_broadcast_", "").replace(".pgn.zst", "")
        out = raw_dir / f"broadcast_{month}.pgn.zst"
        if not out.exists() or out.stat().st_size == 0:
            for attempt in range(8):
                r = requests.get(url, stream=True, timeout=120, headers={"User-Agent": "humanfish-research/1.0"})
                if r.status_code == 429 or r.status_code >= 500:
                    wait_s = min(60, 2 ** (attempt + 1))
                    print(f"  [retry {attempt+1}] {r.status_code} on {month}, sleeping {wait_s}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                r.raise_for_status()
                with open(out, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                time.sleep(0.25)
                break
            else:
                raise RuntimeError(f"Failed to download {url} after retries")
        return month, out

    results: list[tuple[str, Path]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(_dl, urls):
            results.append(res)
    results.sort(key=lambda x: x[0])
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/v2_data"))
    parser.add_argument("--gcs-prefix", type=str, default="gs://claudetests-482301-human-eval-bar/v2")
    parser.add_argument("--plies-per-game", type=int, default=6)
    parser.add_argument("--max-positions", type=int, default=550000)
    parser.add_argument("--n-shards", type=int, default=64)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 16) - 2))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    files = download_all_months(args.work_dir / "raw")
    print(f"Downloaded {len(files)} files in {time.time() - t0:.1f}s", flush=True)

    tasks = [(month, path, args.plies_per_game, args.seed + i * 17) for i, (month, path) in enumerate(files)]
    all_rows: list[dict] = []
    t1 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for month, rows in ex.map(parse_one_month, tasks):
            if rows:
                n_g = len({r["game_id"] for r in rows})
                print(f"  [{month}] {n_g:5d} games -> {len(rows):6d} positions", flush=True)
                all_rows.extend(rows)

    print(f"Parsed all months in {time.time() - t1:.1f}s -> {len(all_rows)} raw rows", flush=True)
    df = pd.DataFrame(all_rows)

    # Global deduplication across month boundaries by game_id (keep earliest month occurrence)
    game_first_month = df.groupby("game_id")["month"].min()
    df = df[df["month"] == df["game_id"].map(game_first_month)].reset_index(drop=True)
    print(f"After global game_id dedup: {len(df)} positions ({df['game_id'].nunique()} games)", flush=True)

    # Cap total positions proportionally by game_id if larger than max_positions (always keeping full val & test up to generous cap!)
    rng = random.Random(args.seed)
    if args.max_positions and len(df) > args.max_positions:
        df_val_test = df[df["split"].isin(["val", "test"])]
        df_tr = df[df["split"] == "train"]
        budget_tr = max(50000, args.max_positions - len(df_val_test))
        if len(df_tr) > budget_tr:
            gids = df_tr["game_id"].unique().tolist()
            rng.shuffle(gids)
            frac = budget_tr / len(df_tr)
            keep_g = set(gids[: max(1, int(round(len(gids) * frac)))])
            df_tr = df_tr[df_tr["game_id"].isin(keep_g)]
        df = pd.concat([df_tr, df_val_test], ignore_index=True)

    # Shuffle rows deterministically so every shard has identical mix of splits/elos/positions
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    stats = {
        "total_positions": int(len(df)),
        "total_games": int(df["game_id"].nunique()),
        "positions_by_split": df["split"].value_counts().to_dict(),
        "games_by_split": df.groupby("split")["game_id"].nunique().to_dict(),
        "positions_by_tc": df["tc_category"].value_counts().to_dict(),
        "positions_2600plus_by_split": df[df[["white_elo", "black_elo"]].min(axis=1) >= 2600]["split"].value_counts().to_dict(),
        "positions_2700plus_by_split": df[df[["white_elo", "black_elo"]].min(axis=1) >= 2700]["split"].value_counts().to_dict(),
        "n_shards": args.n_shards,
    }
    print("\n=== DATASET V2 SUMMARY ===")
    print(json.dumps(stats, indent=2), flush=True)

    shard_dir = args.work_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    for s in range(args.n_shards):
        a = (s * n) // args.n_shards
        b = ((s + 1) * n) // args.n_shards
        df.iloc[a:b].to_parquet(shard_dir / f"shard_{s:03d}.parquet", index=False)

    manifest_path = args.work_dir / "manifest.json"
    manifest_path.write_text(json.dumps(stats, indent=2))

    # Upload to GCS
    print(f"Uploading {args.n_shards} shards to {args.gcs_prefix}/shards/ ...", flush=True)
    subprocess.run(["gcloud", "storage", "cp", "-r", str(shard_dir), f"{args.gcs_prefix}/"], check=True)
    subprocess.run(["gcloud", "storage", "cp", str(manifest_path), f"{args.gcs_prefix}/manifest.json"], check=True)
    print("DONE! Dataset v2 shards uploaded to GCS.", flush=True)


if __name__ == "__main__":
    main()
