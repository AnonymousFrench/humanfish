# HumanFish

**Live site & methodology:** https://humanfish.vercel.app (and https://humanfish.vercel.app/methodology)

**HumanFish** is an open, calibrated human chess outcome (`White Win / Draw / Black Win`) and move-probability predictor for master and grandmaster over-the-board play (2400-2900 Elo), combining:

- **Stockfish 19** (`d6` + `d12` + `250k` MultiPV=5 + candidate evaluations + 2-ply opponent refutation)
- **ChessDS `DSC-150M`** (GM-tuned Chessformer move distribution & WDL prior)
- **Leela Chess Zero (`lc0`)** (`t3-512x15x16h-distill2`, 200 nodes)
- **Strictly causal OTB clock features** (pre-move remaining time, move-40 geometry, think time, and time-trouble flags with zero look-ahead)
- **Blended W/D/L ensemble** (3-seed LightGBM + PyTorch Residual MLP + CatBoost, calibrated via validation temperature scaling)
- **Calculation-adjusted move policy** (`humanfish_move_policy.joblib`, 157 KB pure-NumPy residual MLP softmax) calibrating board move arrows for tactical depth and remaining clock

## Benchmark Summary
- **Prospective November 2026 Holdout (450 games, 2,698 positions, frozen weights scored once):** `0.6615` WDL log-loss (`70.6%` 3-way accuracy, `82.8%` decisive winner pick, `0.0075` expected-score ECE), beating same-learner LightGBM Stockfish 19 (`0.6938`, `-0.0323`, tournament-clustered `p = 0.006`), clean same-learner Stockfish 19 + Clocks (`0.6807`, `-0.0192`, `p < 0.0005`), and raw `DSC-150M` (`0.7299`, `-0.0684`).
- **Dev-Test (`2026-09`/`2026-10`, 3,078 games, 18,445 positions):** `0.6413` WDL log-loss (`0.6474` Board Only, `0.0088` macro per-class ECE).
- **Move Policy Audit (zero top-5 truncation):** Cuts move cross-entropy by `-0.1107` nats on Dev-Test (`1.0017 -> 0.8910`) and `-0.1098` nats on Prospective November 2026 (`1.0035 -> 0.8937`), with Top-1 move accuracy rising to `66.6%` (Dev) / `65.9%` (Nov) and Arrow ECE dropping to `0.0035` / `0.0044`.

## Repository Layout
- `src/clock_utils.py` — Human OTB filtering and strictly causal clock/time-control inference.
- `src/features_core.py` — Board, material, endgame, and structural chess features.
- `src/move_policy.py` — Pure-NumPy `<0.1 ms` System 1 + System 2 move-arrow policy inference.
- `src/predictor.py` — Live `HumanFishPredictor` (CPU-servable bundle + Stockfish 19 + `DSC-150M` + `MovePolicyModel` + 2-ordering Shapley waterfalls).
- `src/live_wcc.py` — Live Lichess Broadcast tracker for the 2026 World Chess Championship.
- `src/webapp.py` & `src/static/` — FastAPI server, live broadcast viewer, and methodology page.
- `v2/build_v2_dataset.py` & `v2/fix_causal_clocks.py` — 82-month (`2020-01`..`2026-10`) Lichess Broadcast ingestion (550,001 positions / 91,720 games) with strictly causal clocks.
- `v2/gpu_worker.py` & `v2/cpu_worker.py` — Distributed CUDA (`DSC-150M` + `lc0-cuda`) and Stockfish 19 feature extraction.
- `v2/train_v2.py` — HumanFish LightGBM + CatBoost + PyTorch ResMLP trainer, blender, and calibrator.
- `v2/audit_ablations.py`, `v2/prospective_nov2026.py`, `v2/audit_stacking_and_arrows.py` — Controlled same-learner ablations, event/player CIs, prospective holdout, and stacking/arrow audits.
- `v2/mp_stage1_dsc.py`, `v2/mp_stage2_sf.py`, `v2/train_move_policy.py` — Zero-truncation move policy dataset extraction, training, and audit.
- `v2/enrich_explanations.py` & `v2/update_traces_move_policy.py` — Game trace enrichment with Shapley waterfalls, move arrows, and preview lines.

## Quickstart: Run HumanFish Locally (CPU, No GPU Required)
1. Install Python 3.12 dependencies:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install --index-url https://download.pytorch.org/whl/cpu torch
   pip install python-chess lightgbm catboost scikit-learn scipy pandas pyarrow joblib fastapi uvicorn requests zstandard safetensors
   pip install --no-deps "git+https://github.com/ChessDS/chessds-dsc.git@v0.1.0"
   ```
2. Download Stockfish 19 (`sf_19`) and place it at `bin/stockfish/stockfish-linux-x86-64-universal` (or pass `sf_path=...` to `HumanFishPredictor`).
3. Download `humanfish_cpu_bundle.joblib` (from this repository's [v1.0.0-archive release](https://github.com/AnonymousFrench/humanfish/releases/tag/v1.0.0-archive)) into `artifacts/` (`humanfish_move_policy.joblib` and the audit JSONs are already included in `artifacts/`, and `DSC-150M` downloads automatically from Hugging Face `ChessDS/DSC-150M` on first run).
4. Start the viewer & API (CORS is enabled for `https://tichess.vercel.app` and `localhost`, or set `HUMANFISH_CORS_ORIGINS`):
   ```bash
   uvicorn webapp:app --app-dir src --host 0.0.0.0 --port 8842
   ```

## Archived Artifacts
All downloadable artifacts from `https://humanfish.vercel.app/methodology` (captured 2026-11-27) are preserved in this repository:
- **In Git (`artifacts/`):** `humanfish_move_policy.joblib`, `audit_report_dev.json`, `move_policy_audit.json`, `prospective_nov2026_report.json`, `audit_extra.json`, `eval_report_v2.json`.
- **In Release [`v1.0.0-archive`](https://github.com/AnonymousFrench/humanfish/releases/tag/v1.0.0-archive):** `humanfish_cpu_bundle.joblib`, `humanfish_full_ensemble.tar.gz`, `humanfish_traces.json`, `humanfish_move_policy.joblib`, `humanfish-source.tar.gz`, and all audit JSON files.

## License
All of our code in this repository should be considered public domain. Upstream engines and pretrained weights (Stockfish 19, Leela Chess Zero, ChessDS `DSC-150M`, and Lichess Broadcast data) retain their respective licenses.
