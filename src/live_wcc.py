"""Live Lichess Broadcast tracker for the 2026 FIDE World Chess Championship (Gukesh vs. Sindarov)."""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

import chess
import chess.pgn
import requests

from clock_utils import TimeControlInfo, parse_clk_seconds

TOUR_ID = "qfkdt8mn"
CACHE_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "live_wcc_cache.json"
HEADERS = {"User-Agent": "humanfish-wcc-live/1.0"}


def _wcc_tc(fullmove: int) -> TimeControlInfo:
    """Exact FIDE World Championship 2026 time control: 120'/40m + 30'/end, 30s/move from move 41."""
    return TimeControlInfo(
        initial_s=7200.0,
        increment_s=30.0 if fullmove >= 41 else 0.0,
        has_move40_bonus=True,
        category="classical",
    )


class LiveWCCTracker:
    def __init__(
        self,
        get_predictor_fn: Callable[[], Any],
        eval_lock: threading.Lock,
        tour_id: str = TOUR_ID,
        poll_interval_s: float = 6.0,
    ) -> None:
        self._get_predictor = get_predictor_fn
        self._eval_lock = eval_lock
        self.tour_id = tour_id
        self.poll_interval_s = poll_interval_s

        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._round_id: str = ""
        self._round_name: str = ""
        self._round_url: str = ""
        self._ongoing: bool = False
        self._last_round_check: float = 0.0

        # Cached evaluated historical frames: key = f"{round_id}:{ply}:{fen}"
        self._frame_cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

        # Latest live frame + clock tracking
        self._live_frame_key: str = ""
        self._live_frame_clk_evaluated: float = -1.0
        self._live_frame: dict[str, Any] | None = None
        self._snapshot: dict[str, Any] | None = None

    def _load_cache(self) -> None:
        if CACHE_PATH.exists():
            try:
                data = json.loads(CACHE_PATH.read_text())
                if isinstance(data, dict):
                    self._frame_cache = data
            except Exception:
                self._frame_cache = {}

    def _save_cache(self) -> None:
        try:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_text(json.dumps(self._frame_cache))
        except Exception:
            pass

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="live-wcc-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get_snapshot(self) -> dict[str, Any] | None:
        with self._state_lock:
            return self._snapshot

    def _discover_active_round(self) -> None:
        r = requests.get(f"https://lichess.org/api/broadcast/{self.tour_id}", headers=HEADERS, timeout=10)
        r.raise_for_status()
        d = r.json()
        rounds = d.get("rounds", [])
        chosen = None
        # Prefer ongoing round; else latest finished round; else first round
        for rd in rounds:
            if rd.get("ongoing"):
                chosen = rd
                break
        if chosen is None:
            finished = [rd for rd in rounds if rd.get("finished")]
            chosen = finished[-1] if finished else (rounds[0] if rounds else None)
        if chosen is not None:
            self._round_id = chosen["id"]
            self._round_name = chosen.get("name", "Game")
            self._round_url = chosen.get("url", f"https://lichess.org/broadcast/-/-/{self._round_id}")
            self._ongoing = bool(chosen.get("ongoing"))
        self._last_round_check = time.time()

    def _fetch_round_state(self) -> tuple[chess.pgn.Game | None, dict[str, Any]]:
        r_pgn = requests.get(
            f"https://lichess.org/api/broadcast/round/{self._round_id}.pgn",
            headers=HEADERS,
            timeout=10,
        )
        r_pgn.raise_for_status()
        game = chess.pgn.read_game(io.StringIO(r_pgn.text))

        r_json = requests.get(
            f"https://lichess.org/api/broadcast/-/-/{self._round_id}",
            headers=HEADERS,
            timeout=10,
        )
        r_json.raise_for_status()
        rd_json = r_json.json()
        return game, rd_json

    def _eval_board_sync(
        self,
        board: chess.Board,
        white_elo: int,
        black_elo: int,
        clk_w: float,
        clk_b: float,
        think_w: float,
        think_b: float,
        ply: int,
        played_uci: str,
        played_san: str,
        prev_uci: str,
    ) -> dict[str, Any]:
        fullmove = ply // 2 + 1
        tc = _wcc_tc(fullmove)
        with self._eval_lock:
            pred = self._get_predictor()
            ev = pred.evaluate_position(
                board=board,
                white_elo=white_elo,
                black_elo=black_elo,
                clk_white_s=clk_w,
                clk_black_s=clk_b,
                tc=tc,
                think_prev_white_s=think_w,
                think_prev_black_s=think_b,
                ply=ply,
                deep_nodes=120000,
                include_lines=True,
                played_uci=played_uci,
            )
        ev["ply"] = ply
        ev["played_san"] = played_san
        ev["played_uci"] = played_uci
        ev["prev_move_uci"] = prev_uci
        return ev

    def _poll_once(self) -> None:
        now = time.time()
        if not self._round_id or (now - self._last_round_check) > 60.0:
            self._discover_active_round()
        if not self._round_id:
            return

        game, rd_json = self._fetch_round_state()
        if game is None:
            return

        hdr = dict(game.headers)
        rd_info = rd_json.get("round", {})
        self._ongoing = bool(rd_info.get("ongoing"))
        self._round_name = rd_info.get("name", self._round_name)
        games_json = rd_json.get("games", [])
        g_live = games_json[0] if games_json else {}

        # Extract player names/ratings
        white_name = hdr.get("White", "White")
        black_name = hdr.get("Black", "Black")
        w_elo = int(hdr["WhiteElo"]) if hdr.get("WhiteElo", "").isdigit() else 2750
        b_elo = int(hdr["BlackElo"]) if hdr.get("BlackElo", "").isdigit() else 2750
        result = hdr.get("Result", "*")
        if g_live.get("status") in ("1-0", "0-1", "1/2-1/2", "*"):
            result = g_live["status"]

        # Replay all moves & clocks from PGN
        board = game.board()
        moves_uci: list[str] = []
        moves_san: list[str] = []
        w_clks: list[float | None] = []
        b_clks: list[float | None] = []
        boards_at_ply: list[chess.Board] = [board.copy(stack=True)]

        node = game
        ply = 0
        while node.variations:
            node = node.variation(0)
            mv = node.move
            if mv not in board.legal_moves:
                break
            moves_san.append(board.san(mv))
            board.push(mv)
            moves_uci.append(mv.uci())
            clk = parse_clk_seconds(node.comment)
            (w_clks if ply % 2 == 0 else b_clks).append(clk)
            boards_at_ply.append(board.copy(stack=True))
            ply += 1

        n_plies = len(moves_uci)

        def _clk_at(arr: list[float | None], idx: int) -> float:
            for j in range(idx, max(-1, idx - 3), -1):
                if 0 <= j < len(arr) and arr[j] is not None:
                    return float(arr[j])
            return 7200.0

        def _pre_move_clks(p: int) -> tuple[float, float, float, float]:
            is_w = (p % 2 == 0)
            mi = p // 2
            cw = _clk_at(w_clks, mi - 1) if is_w else _clk_at(w_clks, mi)
            cb = _clk_at(b_clks, mi - 1)
            pw = _clk_at(w_clks, mi - 2) if is_w else _clk_at(w_clks, mi - 1)
            pb = _clk_at(b_clks, mi - 2)
            inc = 30.0 if (mi + 1) >= 41 else 0.0
            tw = max(0.0, pw - cw + inc) if (cw - pw) <= 300 else 0.0
            tb = max(0.0, pb - cb + inc) if (cb - pb) <= 300 else 0.0
            return cw, cb, tw, tb

        # Compute live clocks for the CURRENT position (ply == n_plies)
        live_board = boards_at_ply[n_plies]
        live_is_white = live_board.turn == chess.WHITE
        cw_live, cb_live, tw_live, tb_live = _pre_move_clks(n_plies)
        think_time_s = float(g_live.get("thinkTime") or 0.0)
        players_j = g_live.get("players", [])
        if len(players_j) >= 2:
            if players_j[0].get("clock") is not None:
                cw_live = float(players_j[0]["clock"]) / 100.0
            if players_j[1].get("clock") is not None:
                cb_live = float(players_j[1]["clock"]) / 100.0
        if self._ongoing and result == "*" and think_time_s > 0:
            if live_is_white:
                cw_live = max(0.0, cw_live - think_time_s)
            else:
                cb_live = max(0.0, cb_live - think_time_s)

        active_clk_live = cw_live if live_is_white else cb_live
        re_eval_thresh = 15.0 if active_clk_live < 300.0 else 60.0
        live_key = f"{self._round_id}:{n_plies}:{live_board.fen()}"
        need_live_eval = (
            self._live_frame is None
            or self._live_frame_key != live_key
            or (self._ongoing and result == "*" and abs(active_clk_live - self._live_frame_clk_evaluated) >= re_eval_thresh)
        )

        if need_live_eval:
            prev_u = moves_uci[n_plies - 1] if n_plies > 0 else ""
            ev_live = self._eval_board_sync(
                board=live_board,
                white_elo=w_elo,
                black_elo=b_elo,
                clk_w=cw_live,
                clk_b=cb_live,
                think_w=tw_live,
                think_b=tb_live,
                ply=n_plies,
                played_uci="",
                played_san="(live)" if (self._ongoing and result == "*") else result,
                prev_uci=prev_u,
            )
            ev_live["is_live_tip"] = True
            self._live_frame = ev_live
            self._live_frame_key = live_key
            self._live_frame_clk_evaluated = active_clk_live
            # Publish immediately so UI gets the live board right away!
            self._publish_snapshot(
                hdr=hdr, white_name=white_name, black_name=black_name, w_elo=w_elo, b_elo=b_elo,
                result=result, n_plies=n_plies, boards_at_ply=boards_at_ply,
                cw_live=cw_live, cb_live=cb_live, think_time_s=think_time_s,
            )

        # Backfill up to 4 uncached historical plies per poll cycle (from ply 2..n_plies-1, newest first)
        start_ply = min(4, n_plies)
        backfilled = 0
        for p in range(n_plies - 1, start_ply - 1, -1):
            b_p = boards_at_ply[p]
            ckey = f"{self._round_id}:{p}:{b_p.fen()}"
            if ckey in self._frame_cache:
                continue
            cw_p, cb_p, tw_p, tb_p = _pre_move_clks(p)
            prev_u = moves_uci[p - 1] if p > 0 else ""
            ev_p = self._eval_board_sync(
                board=b_p,
                white_elo=w_elo,
                black_elo=b_elo,
                clk_w=cw_p,
                clk_b=cb_p,
                think_w=tw_p,
                think_b=tb_p,
                ply=p,
                played_uci=moves_uci[p],
                played_san=moves_san[p],
                prev_uci=prev_u,
            )
            self._frame_cache[ckey] = ev_p
            backfilled += 1
            if backfilled >= 4:
                break

        if backfilled > 0:
            self._save_cache()

        self._publish_snapshot(
            hdr=hdr, white_name=white_name, black_name=black_name, w_elo=w_elo, b_elo=b_elo,
            result=result, n_plies=n_plies, boards_at_ply=boards_at_ply,
            cw_live=cw_live, cb_live=cb_live, think_time_s=think_time_s,
        )

    def _publish_snapshot(
        self,
        hdr: dict[str, str],
        white_name: str,
        black_name: str,
        w_elo: int,
        b_elo: int,
        result: str,
        n_plies: int,
        boards_at_ply: list[chess.Board],
        cw_live: float,
        cb_live: float,
        think_time_s: float,
    ) -> None:
        frames: list[dict[str, Any]] = []
        start_ply = min(4, n_plies)
        for p in range(start_ply, n_plies):
            ckey = f"{self._round_id}:{p}:{boards_at_ply[p].fen()}"
            if ckey in self._frame_cache:
                frames.append(self._frame_cache[ckey])
        if self._live_frame is not None:
            # Ensure live frame reflects freshest live clocks
            lf = dict(self._live_frame)
            lf_diag = dict(lf["diagnostics"])
            lf_diag["clk_white_s"] = round(cw_live, 1)
            lf_diag["clk_black_s"] = round(cb_live, 1)
            lf["diagnostics"] = lf_diag
            frames.append(lf)

        opp = 0
        for f in frames:
            sf_d = f["stockfish"]["expected_score"] - 0.5
            hu_d = f["human"]["expected_score"] - 0.5
            if (sf_d > 0.03 and hu_d < -0.015) or (sf_d < -0.03 and hu_d > 0.015):
                opp += 1

        snap = {
            "meta": {
                "is_live": True,
                "ongoing": bool(self._ongoing and result == "*"),
                "tour_name": "FIDE World Chess Championship 2026",
                "round_id": self._round_id,
                "round_name": self._round_name,
                "broadcast_url": self._round_url,
                "event": f"WCC 2026 {self._round_name}",
                "opening": hdr.get("Opening", ""),
                "date": hdr.get("Date", "2026.11.26"),
                "white": white_name,
                "black": black_name,
                "white_elo": w_elo,
                "black_elo": b_elo,
                "result": result,
                "tc_category": "classical",
                "tc_initial_s": 7200.0,
                "tc_increment_s": 30.0 if (n_plies // 2 + 1) >= 41 else 0.0,
                "total_plies": n_plies,
                "opp_sign_plies": opp,
                "fetched_at_epoch": time.time(),
                "think_time_s": think_time_s,
            },
            "frames": frames,
        }
        with self._state_lock:
            self._snapshot = snap

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._poll_once()
            except Exception as exc:
                print(f"[LiveWCC] poll error: {exc}", flush=True)
            self._stop.wait(self.poll_interval_s)
