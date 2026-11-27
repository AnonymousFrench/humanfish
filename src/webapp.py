"""FastAPI server for the HumanFish live broadcast viewer and methodology site."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import chess
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from clock_utils import TimeControlInfo
from live_wcc import LiveWCCTracker
from predictor import HumanFishPredictor

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS = BASE_DIR / "artifacts"
TRACES_PATH = ARTIFACTS / "humanfish_traces.json"
FALLBACK_TRACES_PATH = ARTIFACTS / "enriched_supergm_traces_v2.json"
REPORT_PATH = ARTIFACTS / "eval_report_v2.json"
INDEX_PATH = BASE_DIR / "src" / "static" / "index.html"
METHODOLOGY_PATH = BASE_DIR / "src" / "static" / "methodology.html"
PIECES_DIR = BASE_DIR / "src" / "static" / "pieces"

DOWNLOAD_FILES: dict[str, Path] = {
    "humanfish-source.tar.gz": BASE_DIR / "artifacts" / "downloads" / "humanfish-source.tar.gz",
    "humanfish_cpu_bundle.joblib": BASE_DIR / "artifacts" / "humanfish_cpu_bundle.joblib",
    "humanfish_move_policy.joblib": BASE_DIR / "artifacts" / "humanfish_move_policy.joblib",
    "humanfish_full_ensemble.tar.gz": BASE_DIR / "artifacts" / "downloads" / "humanfish_full_ensemble.tar.gz",
    "eval_report_v2.json": BASE_DIR / "artifacts" / "eval_report_v2.json",
    "audit_report_dev.json": BASE_DIR / "artifacts" / "audit_report_dev.json",
    "move_policy_audit.json": BASE_DIR / "artifacts" / "move_policy_audit.json",
    "prospective_nov2026_report.json": BASE_DIR / "artifacts" / "prospective_nov2026_report.json",
    "audit_extra.json": BASE_DIR / "artifacts" / "audit_extra.json",
    "humanfish_traces.json": BASE_DIR / "artifacts" / "humanfish_traces.json",
}

app = FastAPI(title="HumanFish")
_extra_origins = [o.strip() for o in os.environ.get("HUMANFISH_CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://tichess.vercel.app", *_extra_origins],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)
if PIECES_DIR.exists():
    app.mount("/pieces", StaticFiles(directory=str(PIECES_DIR)), name="pieces")

_PREDICTOR: HumanFishPredictor | None = None
_LOCK = threading.Lock()
_LIVE_TRACKER: LiveWCCTracker | None = None


def get_predictor() -> HumanFishPredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = HumanFishPredictor(sf_threads=2)
    return _PREDICTOR


class EvalRequest(BaseModel):
    fen: str
    white_elo: int = 2750
    black_elo: int = 2750
    clk_white_s: float = 3600.0
    clk_black_s: float = 3600.0
    tc_category: str = "classical"
    tc_initial_s: float = 5400.0
    tc_increment_s: float = 30.0
    has_move40: bool = True
    ply: int | None = None


@app.on_event("startup")
def startup_event() -> None:
    global _LIVE_TRACKER
    _LIVE_TRACKER = LiveWCCTracker(get_predictor_fn=get_predictor, eval_lock=_LOCK, poll_interval_s=6.0)
    _LIVE_TRACKER.start()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_PATH)


@app.get("/methodology")
def methodology() -> FileResponse:
    return FileResponse(METHODOLOGY_PATH)


@app.get("/api/downloads")
def list_downloads() -> dict[str, int]:
    return {name: path.stat().st_size for name, path in DOWNLOAD_FILES.items() if path.exists()}


@app.get("/downloads/{filename}")
def download_artifact(filename: str) -> FileResponse:
    path = DOWNLOAD_FILES.get(filename)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path, filename=filename, media_type="application/octet-stream")


@app.get("/api/live")
def get_live() -> Any:
    if _LIVE_TRACKER is None:
        return None
    return _LIVE_TRACKER.get_snapshot()


@app.get("/api/traces")
def get_traces() -> Any:
    path = TRACES_PATH if TRACES_PATH.exists() else FALLBACK_TRACES_PATH
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@app.get("/api/report")
def get_report() -> Any:
    if not REPORT_PATH.exists():
        return {}
    with open(REPORT_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@app.get("/api/audit-dev")
def get_audit_dev() -> Any:
    p_dev = BASE_DIR / "artifacts" / "audit_report_dev.json"
    return json.loads(p_dev.read_text()) if p_dev.exists() else {}


@app.get("/api/move-audit")
def api_move_audit() -> JSONResponse:
    mp_path = ARTIFACTS / "move_policy_audit.json"
    if not mp_path.exists():
        return JSONResponse({})
    return JSONResponse(json.loads(mp_path.read_text()))


@app.get("/api/audit-nov")
def get_audit_nov() -> Any:
    p_nov = BASE_DIR / "artifacts" / "prospective_nov2026_report.json"
    return json.loads(p_nov.read_text()) if p_nov.exists() else {}


@app.post("/api/evaluate")
def evaluate(req: EvalRequest) -> dict[str, Any]:
    try:
        board = chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    tc = TimeControlInfo(
        initial_s=req.tc_initial_s,
        increment_s=req.tc_increment_s,
        has_move40_bonus=req.has_move40,
        category=req.tc_category if req.tc_category in ("classical", "rapid", "blitz") else "classical",
    )
    with _LOCK:
        pred = get_predictor()
        return pred.evaluate_position(
            board=board,
            white_elo=req.white_elo,
            black_elo=req.black_elo,
            clk_white_s=req.clk_white_s,
            clk_black_s=req.clk_black_s,
            tc=tc,
            ply=req.ply,
            include_lines=True,
        )


@app.on_event("shutdown")
def shutdown_event() -> None:
    if _LIVE_TRACKER is not None:
        _LIVE_TRACKER.stop()
    if _PREDICTOR is not None:
        _PREDICTOR.close()
