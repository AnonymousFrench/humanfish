"""Parse Lichess Broadcast monthly PGN.zst files into a clean sampled position dataset."""

from __future__ import annotations

import argparse
import hashlib
import io
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn
import pandas as pd
import zstandard

from clock_utils import (
    compute_clock_features,
    infer_time_control,
    is_human_game,
    parse_clk_seconds,
)

RESULT_TO_LABEL = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}  # 2=White win, 1=Draw, 0=Black win
HDR_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')


def split_for_month(month: str) -> str:
    if month <= "2026-07":
        return "train"
    if month == "2026-08":
        return "val"
    return "test"


def iter_human_pgn_blocks(text_stream: io.TextIOBase, min_elo: int = 2400, max_elo: int = 2900) -> Iterator[str]:
    """Fast-scan raw PGN text and yield only game blocks that pass human Elo & clock prechecks."""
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


def extract_game_record(game: chess.pgn.Game, month: str) -> dict | None:
    hdr = dict(game.headers)
    if not is_human_game(hdr, min_elo=2400, max_elo=2900):
        return None

    moves_uci: list[str] = []
    white_clks: list[float | None] = []
    black_clks: list[float | None] = []

    node = game
    board = game.board()
    if board.fen() != chess.STARTING_FEN:
        return None

    ply = 0
    while node.variations:
        node = node.variation(0)
        mv = node.move
        if mv not in board.legal_moves:
            return None
        board.push(mv)
        moves_uci.append(mv.uci())
        clk = parse_clk_seconds(node.comment)
        if ply % 2 == 0:
            white_clks.append(clk)
        else:
            black_clks.append(clk)
        ply += 1

    if len(moves_uci) < 16:
        return None

    # Require at least 60% valid clock coverage on both sides
    w_valid = sum(c is not None for c in white_clks)
    b_valid = sum(c is not None for c in black_clks)
    if w_valid < 0.6 * len(white_clks) or b_valid < 0.6 * len(black_clks):
        return None

    tc = infer_time_control(hdr.get("TimeControl", ""), white_clks, black_clks)

    # Deduplication fingerprint: players + date + first 20 plies
    fp_raw = f"{hdr.get('Date','')}|{hdr.get('White','')}|{hdr.get('Black','')}|{' '.join(moves_uci[:20])}"
    game_id = hashlib.blake2b(fp_raw.encode("utf-8"), digest_size=8).hexdigest()

    return {
        "game_id": game_id,
        "month": month,
        "split": split_for_month(month),
        "date": hdr.get("Date", ""),
        "event": hdr.get("Event", ""),
        "white": hdr.get("White", ""),
        "black": hdr.get("Black", ""),
        "white_elo": int(hdr["WhiteElo"]),
        "black_elo": int(hdr["BlackElo"]),
        "result": hdr["Result"],
        "label": RESULT_TO_LABEL[hdr["Result"]],
        "tc_header": hdr.get("TimeControl", ""),
        "tc": tc,
        "moves_uci": moves_uci,
        "white_clks": white_clks,
        "black_clks": black_clks,
    }


def sample_plies(num_plies: int, n_samples: int, rng: random.Random) -> list[int]:
    """Sample plies well-distributed across opening/middlegame/endgame (ply >= 12)."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/home/pmux/human-eval-bar/data"))
    parser.add_argument("--out", type=Path, default=Path("/home/pmux/human-eval-bar/data/sampled_positions.parquet"))
    parser.add_argument("--plies-per-game", type=int, default=2)
    parser.add_argument("--max-positions", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--classical-only", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_games: set[str] = set()
    games: list[dict] = []

    files = sorted(args.data_dir.glob("broadcast_*.pgn.zst"))
    for path in files:
        month = path.stem.replace("broadcast_", "").replace(".pgn", "")
        kept = 0
        with open(path, "rb") as fh:
            dctx = zstandard.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                for block in iter_human_pgn_blocks(text, min_elo=2400, max_elo=2900):
                    game = chess.pgn.read_game(io.StringIO(block))
                    if game is None:
                        continue
                    rec = extract_game_record(game, month)
                    if rec is None:
                        continue
                    if args.classical_only and rec["tc"].category != "classical":
                        continue
                    if rec["game_id"] in seen_games:
                        continue
                    seen_games.add(rec["game_id"])
                    games.append(rec)
                    kept += 1
        print(f"[{month}] kept {kept} clean human 2400+ games with clocks", flush=True)

    print(f"\nTotal unique clean human 2400+ games: {len(games)}")
    print("By split:", Counter(g["split"] for g in games))
    print("By TC category:", Counter(g["tc"].category for g in games))
    print("By result:", Counter(g["result"] for g in games))
    print(
        "By min_elo band:",
        {
            "2400+": sum(min(g["white_elo"], g["black_elo"]) >= 2400 for g in games),
            "2500+": sum(min(g["white_elo"], g["black_elo"]) >= 2500 for g in games),
            "2600+": sum(min(g["white_elo"], g["black_elo"]) >= 2600 for g in games),
            "2700+": sum(min(g["white_elo"], g["black_elo"]) >= 2700 for g in games),
        },
    )

    rows: list[dict] = []
    for g in games:
        plies = sample_plies(len(g["moves_uci"]), args.plies_per_game, rng)
        for ply in plies:
            is_white = (ply % 2 == 0)
            clk_feats = compute_clock_features(
                ply=ply,
                is_white_to_move=is_white,
                white_clks=g["white_clks"],
                black_clks=g["black_clks"],
                tc=g["tc"],
            )
            row = {
                "game_id": g["game_id"],
                "month": g["month"],
                "split": g["split"],
                "date": g["date"],
                "event": g["event"],
                "white": g["white"],
                "black": g["black"],
                "white_elo": g["white_elo"],
                "black_elo": g["black_elo"],
                "avg_elo": 0.5 * (g["white_elo"] + g["black_elo"]),
                "elo_diff_white": g["white_elo"] - g["black_elo"],
                "elo_mover": g["white_elo"] if is_white else g["black_elo"],
                "elo_opp": g["black_elo"] if is_white else g["white_elo"],
                "elo_diff_mover": (g["white_elo"] - g["black_elo"]) if is_white else (g["black_elo"] - g["white_elo"]),
                "result": g["result"],
                "label": g["label"],
                "tc_category": g["tc"].category,
                "ply": ply,
                "fullmove": ply // 2 + 1,
                "is_white_to_move": int(is_white),
                "total_plies": len(g["moves_uci"]),
                "moves_before_uci": " ".join(g["moves_uci"][:ply]),
                "actual_move_uci": g["moves_uci"][ply],
            }
            row.update(clk_feats)
            rows.append(row)

    df = pd.DataFrame(rows)
    if args.max_positions and len(df) > args.max_positions:
        # Subsample by game_id per split proportionally (uniform within split, no Elo bias!)
        kept_parts = []
        frac = args.max_positions / len(df)
        for sp, grp in df.groupby("split"):
            gids = grp["game_id"].unique().tolist()
            rng.shuffle(gids)
            target_n_games = max(1, int(round(len(gids) * frac)))
            chosen_gids = set(gids[:target_n_games])
            kept_parts.append(grp[grp["game_id"].isin(chosen_gids)])
        df = pd.concat(kept_parts, ignore_index=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"\nSaved {len(df)} sampled positions ({df['game_id'].nunique()} games) to {args.out}")
    print("Positions by split:\n", df["split"].value_counts().to_dict())
    print("Positions by TC:\n", df["tc_category"].value_counts().to_dict())
    print(
        "Positions with both>=2600 by split:",
        df[df[["white_elo", "black_elo"]].min(axis=1) >= 2600]["split"].value_counts().to_dict(),
    )
    print(
        "Positions with both>=2700 by split:",
        df[df[["white_elo", "black_elo"]].min(axis=1) >= 2700]["split"].value_counts().to_dict(),
    )


if __name__ == "__main__":
    main()
