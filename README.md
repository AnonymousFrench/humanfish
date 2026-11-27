# HumanFish Model & Artifact Archive (2026-11-27)

Complete snapshot of all downloadable artifacts from `https://humanfish.vercel.app/methodology`:

- `humanfish_cpu_bundle.joblib` — Ready-to-run CPU model bundle (With Time & Board Only)
- `humanfish_move_policy.joblib` — Pure-NumPy System 1 + System 2 move-arrow reranker
- `humanfish_full_ensemble.tar.gz` — Full ensemble (LightGBM + PyTorch ResMLP + CatBoost + calibrators)
- `humanfish_traces.json` — 11 enriched 2026 Super-GM game traces
- `humanfish-source.tar.gz` — Original source tarball
- `audit_report_dev.json`, `move_policy_audit.json`, `prospective_nov2026_report.json`, `audit_extra.json`, `eval_report_v2.json` — Full evaluation & audit JSONs

See the [`main`](https://github.com/AnonymousFrench/humanfish/tree/main) branch for the unpacked source code and quickstart instructions.
