"""Utilities for filtering human OTB games and strictly causal chess clock feature extraction."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

ENGINE_KEYWORDS = (
    "tcec",
    "ccc",
    "computer chess",
    "stockfish",
    "leela",
    "lc0",
    "komodo",
    "dragon by komodo",
    "torch",
    "berserk",
    "obsidian",
    "plentychess",
    "alexandria",
    "caissa",
    "ceres",
    "ethereal",
    "koivisto",
    "rubichess",
    "viridithas",
    "clover",
    "integral",
    "motor",
    "engine",
)

CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
CLK_SHORT_RE = re.compile(r"\[%clk\s+(\d+):(\d+(?:\.\d+)?)\]")


def parse_clk_seconds(comment: str) -> Optional[float]:
    """Parse [%clk H:MM:SS] or [%clk MM:SS] from a PGN move comment."""
    if not comment:
        return None
    m = CLK_RE.search(comment)
    if m:
        h, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
        return h * 3600.0 + mins * 60.0 + secs
    m = CLK_SHORT_RE.search(comment)
    if m:
        mins, secs = int(m.group(1)), float(m.group(2))
        return mins * 60.0 + secs
    return None


def is_human_game(headers: dict[str, str], min_elo: int = 2400, max_elo: int = 2900) -> bool:
    """Return True if headers represent a standard human game in the target rating range."""
    variant = headers.get("Variant", "Standard")
    if variant and variant.lower() != "standard":
        return False

    result = headers.get("Result", "")
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return False

    w_str = headers.get("WhiteElo", "")
    b_str = headers.get("BlackElo", "")
    if not (w_str.isdigit() and b_str.isdigit()):
        return False
    w_elo, b_elo = int(w_str), int(b_str)
    if not (min_elo <= w_elo <= max_elo and min_elo <= b_elo <= max_elo):
        return False

    haystack = " ".join(
        headers.get(k, "")
        for k in ("Event", "BroadcastName", "White", "Black", "Site")
    ).lower()
    if any(kw in haystack for kw in ENGINE_KEYWORDS):
        return False

    if "960" in haystack or "freestyle" in haystack or "fischer random" in haystack:
        return False

    return True


@dataclass
class TimeControlInfo:
    initial_s: float
    increment_s: float
    has_move40_bonus: bool
    category: str  # "classical", "rapid", "blitz"


def _parse_tc_header(tc: str) -> tuple[Optional[float], Optional[float], bool]:
    """Best-effort parser for broadcast TimeControl header strings (strictly pre-game metadata)."""
    if not tc or tc.strip() in ("?", "-", ""):
        return None, None, False
    s = tc.lower().strip()
    has_40 = bool(re.search(r"(\b40\s*m|\b40\s*moves|\b/40\b|\b40/\d+)", s))

    m = re.match(r"^(\d+)\s*\+\s*(\d+)$", s)
    if m:
        base = float(m.group(1))
        inc = float(m.group(2))
        base_s = base if base >= 180 else base * 60.0
        return base_s, inc, has_40

    m_min = re.search(r"(\d+)\s*(?:min|mins|minute|minutes|'|m\b)", s)
    m_sec = re.search(r"(\d+)\s*(?:sec|secs|second|seconds|s\b|/move)", s)
    base_s = float(m_min.group(1)) * 60.0 if m_min else None
    inc_s = float(m_sec.group(1)) if m_sec else None
    return base_s, inc_s, has_40


def infer_time_control_causal(
    tc_header: str,
    white_clks: list[Optional[float]],
    black_clks: list[Optional[float]],
    ply: int,
    is_white_to_move: bool,
) -> TimeControlInfo:
    """Strictly causal time-control inference using ONLY header + clock history strictly BEFORE `ply`.

    Guarantees zero look-ahead: two games identical through ply P produce identical TimeControlInfo at ply P,
    regardless of how long the game later lasts or whether a move-40 clock jump occurs later.
    """
    hdr_init, hdr_inc, hdr_40 = _parse_tc_header(tc_header)

    move_idx = ply // 2
    # Slice strictly to completed moves BEFORE the current ply:
    # Before White's move k (ply=2k): White has completed 0..k-1, Black has completed 0..k-1.
    # Before Black's move k (ply=2k+1): White has completed 0..k, Black has completed 0..k-1.
    w_past = white_clks[:move_idx] if is_white_to_move else white_clks[: move_idx + 1]
    b_past = black_clks[:move_idx]

    early = [c for c in (w_past[:3] + b_past[:3]) if c is not None and c > 0]
    obs_init = max(early) if early else None

    if obs_init is not None:
        if hdr_init is not None and 0.75 * hdr_init <= obs_init <= 1.25 * hdr_init:
            initial_s = hdr_init
        else:
            initial_s = obs_init
    elif hdr_init is not None:
        initial_s = hdr_init
    else:
        initial_s = 5400.0

    # Infer increment ONLY from positive small jumps already observed strictly before `ply`
    small_jumps: list[float] = []
    has_past_obs_40 = False
    for clks in (w_past, b_past):
        for i in range(1, len(clks)):
            prev_c, curr_c = clks[i - 1], clks[i]
            if prev_c is None or curr_c is None:
                continue
            delta = curr_c - prev_c
            if 1.0 <= delta <= 65.0:
                small_jumps.append(delta)
            elif delta >= 600.0 and 38 <= (i + 1) <= 43:
                # Only reachable once ply > 76 (after move 39 has already been played!)
                has_past_obs_40 = True

    if hdr_inc is not None and 0.0 <= hdr_inc <= 60.0:
        increment_s = hdr_inc
    elif small_jumps:
        small_jumps.sort()
        p90 = small_jumps[int(0.9 * (len(small_jumps) - 1))]
        for std_inc in (0.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0):
            if abs(p90 - std_inc) <= 2.5:
                increment_s = std_inc
                break
        else:
            increment_s = round(p90)
    else:
        increment_s = 30.0 if initial_s >= 3000.0 else (10.0 if initial_s >= 600.0 else 2.0)

    # Strictly causal: before move 40, move-40 bonus is known ONLY if announced in TimeControl header!
    has_move40 = hdr_40 or has_past_obs_40

    if initial_s >= 3000.0:
        category = "classical"
    elif initial_s >= 600.0:
        category = "rapid"
    else:
        category = "blitz"

    return TimeControlInfo(
        initial_s=float(initial_s),
        increment_s=float(increment_s),
        has_move40_bonus=has_move40,
        category=category,
    )


def infer_time_control(
    tc_header: str,
    white_clks: list[Optional[float]],
    black_clks: list[Optional[float]],
) -> TimeControlInfo:
    """Backward-compatible helper using ONLY header + first 6 moves (never peeks at move 40!)."""
    return infer_time_control_causal(
        tc_header=tc_header,
        white_clks=white_clks[:6],
        black_clks=black_clks[:6],
        ply=12,
        is_white_to_move=True,
    )


def compute_clock_features(
    ply: int,
    is_white_to_move: bool,
    white_clks: list[Optional[float]],
    black_clks: list[Optional[float]],
    tc: Optional[TimeControlInfo] = None,
    tc_header: str = "",
) -> dict[str, float]:
    """Compute strictly causal clock features BEFORE the current move at `ply` (0-indexed halfmove)."""
    if tc is None:
        tc = infer_time_control_causal(tc_header, white_clks, black_clks, ply=ply, is_white_to_move=is_white_to_move)

    move_idx = ply // 2
    fullmove = move_idx + 1

    def _get_clk(arr: list[Optional[float]], idx: int) -> Optional[float]:
        for j in range(idx, max(-1, idx - 3), -1):
            if 0 <= j < len(arr) and arr[j] is not None:
                return arr[j]
        if idx < 0:
            return tc.initial_s
        return None

    if is_white_to_move:
        clk_white = _get_clk(white_clks, move_idx - 1)
        clk_black = _get_clk(black_clks, move_idx - 1)
        prev_clk_white = _get_clk(white_clks, move_idx - 2)
        prev_clk_black = _get_clk(black_clks, move_idx - 2)
    else:
        clk_white = _get_clk(white_clks, move_idx)
        clk_black = _get_clk(black_clks, move_idx - 1)
        prev_clk_white = _get_clk(white_clks, move_idx - 1)
        prev_clk_black = _get_clk(black_clks, move_idx - 2)

    clk_w = max(0.0, float(clk_white) if clk_white is not None else tc.initial_s)
    clk_b = max(0.0, float(clk_black) if clk_black is not None else tc.initial_s)

    def _think(prev_c: Optional[float], curr_c: Optional[float]) -> float:
        if prev_c is None or curr_c is None:
            return 0.0
        if curr_c - prev_c > 300.0:
            return 0.0
        return max(0.0, prev_c - curr_c + tc.increment_s)

    think_w = _think(prev_clk_white, clk_white)
    think_b = _think(prev_clk_black, clk_black)

    clk_mover = clk_w if is_white_to_move else clk_b
    clk_opp = clk_b if is_white_to_move else clk_w
    think_mover = think_w if is_white_to_move else think_b
    think_opp = think_b if is_white_to_move else think_w

    moves_to_40 = max(0, 40 - fullmove + 1) if (tc.has_move40_bonus and fullmove <= 40) else 0
    denom = float(moves_to_40) if moves_to_40 > 0 else 20.0
    eff_spm_mover = clk_mover / denom + tc.increment_s
    eff_spm_opp = clk_opp / denom + tc.increment_s

    tt_thresh = 180.0 if tc.category == "classical" else (60.0 if tc.category == "rapid" else 20.0)

    return {
        "tc_initial_s": tc.initial_s,
        "tc_increment_s": tc.increment_s,
        "tc_has_move40": float(tc.has_move40_bonus),
        "tc_is_classical": float(tc.category == "classical"),
        "tc_is_rapid": float(tc.category == "rapid"),
        "tc_is_blitz": float(tc.category == "blitz"),
        "clk_white_s": clk_w,
        "clk_black_s": clk_b,
        "clk_mover_s": clk_mover,
        "clk_opp_s": clk_opp,
        "log_clk_white": math.log1p(clk_w),
        "log_clk_black": math.log1p(clk_b),
        "log_clk_mover": math.log1p(clk_mover),
        "log_clk_opp": math.log1p(clk_opp),
        "clk_diff_white_s": clk_w - clk_b,
        "clk_diff_mover_s": clk_mover - clk_opp,
        "clk_ratio_log_white": math.log((clk_w + 10.0) / (clk_b + 10.0)),
        "clk_ratio_log_mover": math.log((clk_mover + 10.0) / (clk_opp + 10.0)),
        "clk_frac_white": clk_w / max(tc.initial_s, 60.0),
        "clk_frac_black": clk_b / max(tc.initial_s, 60.0),
        "think_prev_white_s": think_w,
        "think_prev_black_s": think_b,
        "log_think_mover": math.log1p(think_mover),
        "log_think_opp": math.log1p(think_opp),
        "moves_to_40": float(moves_to_40),
        "log_eff_spm_mover": math.log1p(eff_spm_mover),
        "log_eff_spm_opp": math.log1p(eff_spm_opp),
        "eff_spm_ratio_log_white": math.log(
            ((clk_w / denom + tc.increment_s) + 1.0) / ((clk_b / denom + tc.increment_s) + 1.0)
        ),
        "is_time_trouble_white": float(clk_w < tt_thresh),
        "is_time_trouble_black": float(clk_b < tt_thresh),
        "is_time_trouble_mover": float(clk_mover < tt_thresh),
        "is_time_trouble_opp": float(clk_opp < tt_thresh),
    }
