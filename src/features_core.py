"""Shared board, Stockfish, DSC human-policy regret, and interaction feature computation.

Used identically by both offline batch extraction and live game analysis to prevent train-serve skew.
"""

from __future__ import annotations

import math
from typing import Any

import chess
import chess.engine

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

PHASE_WEIGHTS = {
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
}


def replay_board(moves_before_uci: str) -> chess.Board:
    """Replay a space-separated UCI move list onto a fresh board (preserving move_stack for DSC)."""
    board = chess.Board()
    if moves_before_uci:
        for uci in moves_before_uci.split():
            board.push_uci(uci)
    return board


def compute_board_features(board: chess.Board) -> dict[str, float]:
    """Extract structural, material, phase, and endgame features from a chess.Board."""
    w_q = len(board.pieces(chess.QUEEN, chess.WHITE))
    b_q = len(board.pieces(chess.QUEEN, chess.BLACK))
    w_r = len(board.pieces(chess.ROOK, chess.WHITE))
    b_r = len(board.pieces(chess.ROOK, chess.BLACK))
    w_b = len(board.pieces(chess.BISHOP, chess.WHITE))
    b_b = len(board.pieces(chess.BISHOP, chess.BLACK))
    w_n = len(board.pieces(chess.KNIGHT, chess.WHITE))
    b_n = len(board.pieces(chess.KNIGHT, chess.BLACK))
    w_p = len(board.pieces(chess.PAWN, chess.WHITE))
    b_p = len(board.pieces(chess.PAWN, chess.BLACK))

    w_mat = w_p + 3 * (w_n + w_b) + 5 * w_r + 9 * w_q
    b_mat = b_p + 3 * (b_n + b_b) + 5 * b_r + 9 * b_q
    non_pawn_mat = 3 * (w_n + b_n + w_b + b_b) + 5 * (w_r + b_r) + 9 * (w_q + b_q)

    phase = min(24, (w_n + b_n + w_b + b_b) + 2 * (w_r + b_r) + 4 * (w_q + b_q))

    # Opposite-colored bishops check (pure or with rooks/pawns)
    opp_color_bishops = 0.0
    pure_opp_bishops = 0.0
    if w_b == 1 and b_b == 1:
        wb_sq = next(iter(board.pieces(chess.BISHOP, chess.WHITE)))
        bb_sq = next(iter(board.pieces(chess.BISHOP, chess.BLACK)))
        wb_col = (chess.square_file(wb_sq) + chess.square_rank(wb_sq)) % 2
        bb_col = (chess.square_file(bb_sq) + chess.square_rank(bb_sq)) % 2
        if wb_col != bb_col:
            opp_color_bishops = 1.0
            if w_q == 0 and b_q == 0 and w_r == 0 and b_r == 0 and w_n == 0 and b_n == 0:
                pure_opp_bishops = 1.0

    # Symmetry / drawishness cues
    mat_imbalance_abs = abs(w_mat - b_mat)
    piece_count_total = w_q + b_q + w_r + b_r + w_b + b_b + w_n + b_n + w_p + b_p
    pawn_total = w_p + b_p
    rook_endgame = float(w_q == 0 and b_q == 0 and w_b == 0 and b_b == 0 and w_n == 0 and b_n == 0 and (w_r + b_r) > 0)

    is_white = board.turn == chess.WHITE
    legal_cnt = board.legal_moves.count()

    return {
        "mat_white": float(w_mat),
        "mat_black": float(b_mat),
        "mat_diff_white": float(w_mat - b_mat),
        "mat_diff_mover": float((w_mat - b_mat) if is_white else (b_mat - w_mat)),
        "mat_imbalance_abs": float(mat_imbalance_abs),
        "non_pawn_mat": float(non_pawn_mat),
        "game_phase": float(phase),
        "pawn_total": float(pawn_total),
        "pawn_diff_white": float(w_p - b_p),
        "piece_count_total": float(piece_count_total),
        "queenless": float(w_q == 0 and b_q == 0),
        "opp_color_bishops": opp_color_bishops,
        "pure_opp_bishops": pure_opp_bishops,
        "rook_endgame": rook_endgame,
        "in_check": float(board.is_check()),
        "legal_move_count": float(legal_cnt),
        "halfmove_clock": float(board.halfmove_clock),
        "has_castling_white": float(board.has_castling_rights(chess.WHITE)),
        "has_castling_black": float(board.has_castling_rights(chess.BLACK)),
        "is_repetition_2": float(board.is_repetition(2)),
    }


def _wdl_to_probs(wdl_obj: chess.engine.Wdl) -> tuple[float, float, float]:
    w = wdl_obj.wins / 1000.0
    d = wdl_obj.draws / 1000.0
    l = wdl_obj.losses / 1000.0
    s = w + d + l
    if s <= 0:
        return 0.333, 0.334, 0.333
    return w / s, d / s, l / s


def _score_to_cp_clipped(score_obj: chess.engine.Score, clip: float = 1500.0) -> float:
    cp = score_obj.score(mate_score=int(clip))
    if cp is None:
        return 0.0
    return float(max(-clip, min(clip, cp)))


def extract_dsc_summary(pred: Any, is_white_to_move: bool, top_k: int = 5) -> tuple[dict[str, float], list[tuple[str, float]]]:
    """Convert a DSC Prediction object into scalar features and top-k candidate moves."""
    # DSC WDL is mover-perspective
    w_m = float(pred.wdl.win)
    d_m = float(pred.wdl.draw)
    l_m = float(pred.wdl.loss)
    if is_white_to_move:
        w_w, d_w, l_w = w_m, d_m, l_m
    else:
        w_w, d_w, l_w = l_m, d_m, w_m

    items = sorted(pred.moves.items(), key=lambda kv: -kv[1])
    probs = [float(p) for _, p in items if p > 0.0]
    entropy = -sum(p * math.log(p + 1e-12) for p in probs)
    top_moves = [(uci, float(p)) for uci, p in items[:top_k]]

    p1 = top_moves[0][1] if len(top_moves) >= 1 else 0.0
    p2 = top_moves[1][1] if len(top_moves) >= 2 else 0.0
    p3 = top_moves[2][1] if len(top_moves) >= 3 else 0.0
    p5_sum = sum(p for _, p in top_moves)

    feats = {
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
        "dsc_top5_mass": p5_sum,
    }
    return feats, top_moves


def extract_stockfish_and_regret_features(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    dsc_feats: dict[str, float],
    dsc_top_moves: list[tuple[str, float]],
    shallow_depth: int = 5,
    deep_nodes: int = 50000,
    cand_nodes: int = 15000,
    multipv: int = 5,
    min_cand_prob: float = 0.03,
) -> dict[str, float]:
    """Run shallow + deep MultiPV Stockfish and evaluate top DSC human candidate moves."""
    is_white = board.turn == chess.WHITE
    sign_mover_to_white = 1.0 if is_white else -1.0

    # 1. Shallow search (depth 5)
    info_sh = engine.analyse(board, chess.engine.Limit(depth=shallow_depth))
    sh_w, sh_d, sh_l = _wdl_to_probs(info_sh["wdl"].white())
    sh_wm, sh_dm, _ = _wdl_to_probs(info_sh["wdl"].pov(board.turn))
    sh_cp_w = _score_to_cp_clipped(info_sh["score"].white())
    sh_exp_w = sh_w + 0.5 * sh_d
    sh_exp_m = sh_wm + 0.5 * sh_dm
    sh_best_uci = info_sh["pv"][0].uci() if info_sh.get("pv") else ""

    # 2. Deep MultiPV search
    n_legal = board.legal_moves.count()
    k_pv = min(multipv, max(1, n_legal))
    infos = engine.analyse(board, chess.engine.Limit(nodes=deep_nodes), multipv=k_pv)
    if not isinstance(infos, list):
        infos = [infos]

    # Map uci -> (w_white, d_white, l_white, exp_mover, cp_white)
    move_evals: dict[str, tuple[float, float, float, float, float]] = {}
    pv_exps_m: list[float] = []
    pv_best_uci = ""
    deep_depth = 0

    for idx, info in enumerate(infos):
        w_w, d_w, l_w = _wdl_to_probs(info["wdl"].white())
        w_m, d_m, _ = _wdl_to_probs(info["wdl"].pov(board.turn))
        exp_m = w_m + 0.5 * d_m
        cp_w = _score_to_cp_clipped(info["score"].white())
        pv_exps_m.append(exp_m)
        pv = info.get("pv")
        if pv:
            uci = pv[0].uci()
            move_evals[uci] = (w_w, d_w, l_w, exp_m, cp_w)
            if idx == 0:
                pv_best_uci = uci
                deep_depth = int(info.get("depth", 0))

    # Best move stats
    sf_w, sf_d, sf_l = _wdl_to_probs(infos[0]["wdl"].white())
    sf_cp_w = _score_to_cp_clipped(infos[0]["score"].white())
    sf_exp_w = sf_w + 0.5 * sf_d
    sf_exp_m = pv_exps_m[0]

    # MultiPV fragility / sharpness
    def _pv_gap(idx: int) -> float:
        if len(pv_exps_m) > idx:
            return max(0.0, pv_exps_m[0] - pv_exps_m[idx])
        # Forced single legal move -> gap is 0 (no alternative to blunder into)
        return 0.0

    gap_1_2 = _pv_gap(1)
    gap_1_3 = _pv_gap(2)
    gap_1_5 = _pv_gap(min(4, len(pv_exps_m) - 1)) if len(pv_exps_m) > 1 else 0.0
    num_good_02 = float(sum(1 for e in pv_exps_m if (sf_exp_m - e) <= 0.02))
    num_good_05 = float(sum(1 for e in pv_exps_m if (sf_exp_m - e) <= 0.05))
    is_only_move = float(len(pv_exps_m) > 1 and gap_1_2 >= 0.08)

    # Depth discrepancy (tactical trap signal)
    depth_gap_exp_m = sf_exp_m - sh_exp_m
    depth_gap_exp_w = sf_exp_w - sh_exp_w
    d5_agrees_best = float(sh_best_uci == pv_best_uci and pv_best_uci != "")

    # 3. Evaluate top DSC human candidate moves not already covered by MultiPV
    for uci, prob in dsc_top_moves:
        if prob < min_cand_prob:
            continue
        if uci in move_evals:
            continue
        try:
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                continue
            info_c = engine.analyse(board, chess.engine.Limit(nodes=cand_nodes), root_moves=[mv])
            w_w, d_w, l_w = _wdl_to_probs(info_c["wdl"].white())
            w_m, d_m, _ = _wdl_to_probs(info_c["wdl"].pov(board.turn))
            cp_w = _score_to_cp_clipped(info_c["score"].white())
            move_evals[uci] = (w_w, d_w, l_w, w_m + 0.5 * d_m, cp_w)
        except Exception:
            continue

    # 4. Compute human-policy-weighted expected outcomes & regret
    covered_mass = 0.0
    ev_w_num = 0.0
    ev_d_num = 0.0
    ev_l_num = 0.0
    ev_m_num = 0.0
    p_finds_best = 0.0
    p_good_02 = 0.0
    p_good_05 = 0.0
    p_blunder_05 = 0.0
    p_blunder_08 = 0.0
    p_blunder_15 = 0.0
    worst_likely_drop = 0.0
    eval_pairs: list[tuple[float, float]] = []  # (prob, exp_m)

    for uci, prob in dsc_top_moves:
        if uci not in move_evals:
            continue
        w_w, d_w, l_w, exp_m, _ = move_evals[uci]
        drop = max(0.0, sf_exp_m - exp_m)
        covered_mass += prob
        ev_w_num += prob * w_w
        ev_d_num += prob * d_w
        ev_l_num += prob * l_w
        ev_m_num += prob * exp_m
        eval_pairs.append((prob, exp_m))

        if uci == pv_best_uci:
            p_finds_best += prob
        if drop <= 0.02:
            p_good_02 += prob
        if drop <= 0.05:
            p_good_05 += prob
        if drop >= 0.05:
            p_blunder_05 += prob
        if drop >= 0.08:
            p_blunder_08 += prob
        if drop >= 0.15:
            p_blunder_15 += prob
        if prob >= 0.10 and drop > worst_likely_drop:
            worst_likely_drop = drop

    if covered_mass > 1e-6:
        human_ev_w = ev_w_num / covered_mass
        human_ev_d = ev_d_num / covered_mass
        human_ev_l = ev_l_num / covered_mass
        human_ev_exp_m = ev_m_num / covered_mass
        human_ev_exp_w = human_ev_w + 0.5 * human_ev_d
        var_m = sum((p / covered_mass) * ((e - human_ev_exp_m) ** 2) for p, e in eval_pairs)
        human_ev_std = math.sqrt(max(0.0, var_m))
        p_good_02_norm = p_good_02 / covered_mass
        p_good_05_norm = p_good_05 / covered_mass
        p_blunder_05_norm = p_blunder_05 / covered_mass
        p_blunder_08_norm = p_blunder_08 / covered_mass
        p_blunder_15_norm = p_blunder_15 / covered_mass
    else:
        human_ev_w, human_ev_d, human_ev_l = sf_w, sf_d, sf_l
        human_ev_exp_m = sf_exp_m
        human_ev_exp_w = sf_exp_w
        human_ev_std = 0.0
        p_good_02_norm = 1.0
        p_good_05_norm = 1.0
        p_blunder_05_norm = 0.0
        p_blunder_08_norm = 0.0
        p_blunder_15_norm = 0.0

    expected_regret_m = max(0.0, sf_exp_m - human_ev_exp_m)

    # White-perspective signed difficulty features:
    # If White is to move and faces regret/blunder risk, that hurts White (negative sign).
    # If Black is to move and faces regret/blunder risk, that helps White (positive sign).
    regret_sign_white = -sign_mover_to_white
    signed_regret_white = regret_sign_white * expected_regret_m
    signed_blunder08_white = regret_sign_white * p_blunder_08_norm
    signed_only_move_white = regret_sign_white * gap_1_2

    dsc_exp_w = dsc_feats["dsc_exp_white"]
    dsc_sf_disagree_w = dsc_exp_w - sf_exp_w
    dsc_sf_disagree_abs = abs(dsc_sf_disagree_w)

    return {
        # Shallow SF
        "sf_d5_w_white": sh_w,
        "sf_d5_d_white": sh_d,
        "sf_d5_l_white": sh_l,
        "sf_d5_cp_white": sh_cp_w,
        "sf_d5_exp_white": sh_exp_w,
        # Deep SF
        "sf_w_white": sf_w,
        "sf_d_white": sf_d,
        "sf_l_white": sf_l,
        "sf_cp_white": sf_cp_w,
        "sf_cp_abs": abs(sf_cp_w),
        "sf_exp_white": sf_exp_w,
        "sf_exp_mover": sf_exp_m,
        "sf_deep_depth": float(deep_depth),
        # Depth discrepancy
        "sf_depth_gap_exp_mover": depth_gap_exp_m,
        "sf_depth_gap_exp_white": depth_gap_exp_w,
        "sf_depth_gap_abs": abs(depth_gap_exp_m),
        "sf_d5_agrees_best": d5_agrees_best,
        # MultiPV sharpness
        "sf_gap_1_2": gap_1_2,
        "sf_gap_1_3": gap_1_3,
        "sf_gap_1_5": gap_1_5,
        "sf_num_good_02": num_good_02,
        "sf_num_good_05": num_good_05,
        "sf_is_only_move": is_only_move,
        "signed_only_move_white": signed_only_move_white,
        # Human-policy-weighted SF regret features
        "human_covered_mass": covered_mass,
        "human_ev_w_white": human_ev_w,
        "human_ev_d_white": human_ev_d,
        "human_ev_l_white": human_ev_l,
        "human_ev_exp_white": human_ev_exp_w,
        "human_ev_exp_mover": human_ev_exp_m,
        "human_ev_std": human_ev_std,
        "expected_regret_mover": expected_regret_m,
        "signed_regret_white": signed_regret_white,
        "human_ev_minus_sf_exp_white": human_ev_exp_w - sf_exp_w,
        "p_human_finds_best": p_finds_best,
        "p_human_good_02": p_good_02_norm,
        "p_human_good_05": p_good_05_norm,
        "p_human_blunder_05": p_blunder_05_norm,
        "p_human_blunder_08": p_blunder_08_norm,
        "p_human_blunder_15": p_blunder_15_norm,
        "signed_blunder08_white": signed_blunder08_white,
        "human_worst_likely_drop": worst_likely_drop,
        # DSC vs SF disagreement (positional/fortress/intuition gap)
        "dsc_sf_disagree_white": dsc_sf_disagree_w,
        "dsc_sf_disagree_abs": dsc_sf_disagree_abs,
        "dsc_d_minus_sf_d": dsc_feats["dsc_d_white"] - sf_d,
        # Extra human-policy move diagnostics (not used as features, helpful for UI)
        "sf_best_move_uci": pv_best_uci,
    }


def add_interaction_features(row: dict[str, float]) -> dict[str, float]:
    """Compute high-signal interaction features linking regret, eval, Elo, and clocks."""
    signed_regret = row["signed_regret_white"]
    tt_mover = row["is_time_trouble_mover"]
    log_clk_mover = row["log_clk_mover"]
    sf_adv = row["sf_exp_white"] - 0.5
    clk_ratio = row["clk_ratio_log_white"]
    regret_m = row["expected_regret_mover"]
    gap_1_2 = row["sf_gap_1_2"]

    return {
        "regret_x_tt_white": signed_regret * tt_mover,
        "regret_x_inv_logclk_white": signed_regret / (1.0 + log_clk_mover),
        "regret_x_inv_elo_white": signed_regret * max(0.0, (2850.0 - row["elo_mover"]) / 400.0),
        "sf_adv_x_clk_ratio": sf_adv * clk_ratio,
        "sf_adv_x_elo_diff": sf_adv * (row["elo_diff_white"] / 200.0),
        "only_move_x_tt_white": row["signed_only_move_white"] * tt_mover,
        "sf_draw_x_queenless": row["sf_d_white"] * row["queenless"],
        "sf_draw_x_opp_bishops": row["sf_d_white"] * row["opp_color_bishops"],
        "hidden_only_move_score": gap_1_2 * (1.0 - row["p_human_good_05"]),
        "signed_hidden_only_move_white": (-1.0 if row["is_white_to_move"] else 1.0)
        * gap_1_2
        * (1.0 - row["p_human_good_05"]),
        "regret_x_blitz": regret_m * row["tc_is_blitz"],
    }
