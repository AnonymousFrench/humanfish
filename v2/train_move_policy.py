"""Train & compare System 1 + System 2 move policies (Parametric Bounded-Rationality vs Residual MLP Softmax)
and produce complete zero-truncation move-arrow audits on Dev-Test and Prospective November 2026."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize

import re
def normalize_event_cluster(event: str, month: str) -> str:
    s = (event or "").strip()
    if not s:
        return f"{month}:unknown"
    if ":" in s:
        left, _ = s.split(":", 1)
        if re.search(r"\b(round|board|game|match|semifinal|quarterfinal|final)\b", left, re.I):
            s = left.split("|")[0].strip() if "|" in left else f"{month}:generic_round_stream"
        else:
            s = left.strip()
    s = re.sub(r"\b(round|rd|r)\s*\d+\b", "", s, flags=re.I)
    s = re.sub(r"\b(group|pool|board|table)\s*[a-z0-9]+\b", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return f"{month}:{s[:48]}" if s else f"{month}:unknown"
from move_policy import CAND_FEATURES, EPS_P, MovePolicyModel, build_candidate_feature_matrix


class TorchMovePolicy(nn.Module):
    def __init__(self, in_dim: int, use_mlp: bool = True, hidden: int = 64, n_blocks: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.use_mlp = use_mlp
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.b_other = nn.Parameter(torch.tensor(0.0))
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        if use_mlp:
            self.in_proj = nn.Linear(in_dim, hidden)
            self.blocks = nn.ModuleList([
                nn.ModuleDict({
                    "ln1": nn.LayerNorm(hidden),
                    "fc1": nn.Linear(hidden, hidden),
                    "ln2": nn.LayerNorm(hidden),
                    "fc2": nn.Linear(hidden, hidden),
                    "drop": nn.Dropout(dropout),
                })
                for _ in range(n_blocks)
            ])
            self.out_ln = nn.LayerNorm(hidden)
            self.out_proj = nn.Linear(hidden, 1)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, log_p: torch.Tensor, log_other: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, Kmax, F], log_p: [B, Kmax], log_other: [B], mask: [B, Kmax] bool
        offset = self.lin(x).squeeze(-1)
        if self.use_mlp:
            h = self.in_proj(x)
            for blk in self.blocks:
                z = blk["drop"](torch.nn.functional.silu(blk["ln1"](h)))
                z = blk["fc1"](z)
                z = blk["drop"](torch.nn.functional.silu(blk["ln2"](z)))
                z = blk["fc2"](z)
                h = h + z
            offset = offset + self.out_proj(torch.nn.functional.silu(self.out_ln(h))).squeeze(-1)

        cand_logits = self.alpha * log_p + offset
        cand_logits = cand_logits.masked_fill(~mask, -1e9)
        other_logit = (self.alpha * log_other + self.b_other).unsqueeze(-1)
        return torch.cat([cand_logits, other_logit], dim=-1)  # [B, Kmax + 1]

    def export_numpy_artifact(self, mean: np.ndarray, scale: np.ndarray, temp: float) -> dict[str, Any]:
        mlp_w = None
        if self.use_mlp:
            mlp_w = {
                "n_blocks": len(self.blocks),
                "in_w": self.in_proj.weight.detach().cpu().numpy().astype(np.float64),
                "in_b": self.in_proj.bias.detach().cpu().numpy().astype(np.float64),
                "out_ln_w": self.out_ln.weight.detach().cpu().numpy().astype(np.float64),
                "out_ln_b": self.out_ln.bias.detach().cpu().numpy().astype(np.float64),
                "out_w": self.out_proj.weight.detach().cpu().numpy().astype(np.float64),
                "out_b": self.out_proj.bias.detach().cpu().numpy().astype(np.float64),
            }
            for bi, blk in enumerate(self.blocks):
                mlp_w[f"b{bi}_ln1_w"] = blk["ln1"].weight.detach().cpu().numpy().astype(np.float64)
                mlp_w[f"b{bi}_ln1_b"] = blk["ln1"].bias.detach().cpu().numpy().astype(np.float64)
                mlp_w[f"b{bi}_fc1_w"] = blk["fc1"].weight.detach().cpu().numpy().astype(np.float64)
                mlp_w[f"b{bi}_fc1_b"] = blk["fc1"].bias.detach().cpu().numpy().astype(np.float64)
                mlp_w[f"b{bi}_ln2_w"] = blk["ln2"].weight.detach().cpu().numpy().astype(np.float64)
                mlp_w[f"b{bi}_ln2_b"] = blk["ln2"].bias.detach().cpu().numpy().astype(np.float64)
                mlp_w[f"b{bi}_fc2_w"] = blk["fc2"].weight.detach().cpu().numpy().astype(np.float64)
                mlp_w[f"b{bi}_fc2_b"] = blk["fc2"].bias.detach().cpu().numpy().astype(np.float64)

        return {
            "version": "move_policy_v2",
            "model_type": "resmlp_softmax" if self.use_mlp else "parametric_softmax",
            "feature_names": list(CAND_FEATURES),
            "scaler_mean": mean.astype(np.float64),
            "scaler_scale": scale.astype(np.float64),
            "alpha": float(self.alpha.detach().cpu().item()),
            "b_other": float(self.b_other.detach().cpu().item()),
            "w_lin": self.lin.weight.detach().cpu().numpy().reshape(-1).astype(np.float64),
            "b_lin": float(self.lin.bias.detach().cpu().item()),
            "temperature": float(temp),
            "mlp_weights": mlp_w,
        }


def pack_split(df: pd.DataFrame, kmax: int = 6) -> dict[str, Any]:
    n = len(df)
    fdim = len(CAND_FEATURES)
    X = np.zeros((n, kmax, fdim), dtype=np.float32)
    log_p = np.full((n, kmax), math.log(EPS_P), dtype=np.float32)
    raw_p = np.zeros((n, kmax), dtype=np.float32)
    drops = np.zeros((n, kmax), dtype=np.float32)
    is_best = np.zeros((n, kmax), dtype=np.bool_)
    mask = np.zeros((n, kmax), dtype=np.bool_)
    log_other = np.zeros(n, dtype=np.float32)
    targets = np.full(n, kmax, dtype=np.int64)  # kmax == "other" bucket
    ucis_grid: list[list[str]] = []

    cols_ctx = [
        "dsc_entropy", "dsc_top1_p", "dsc_top1_minus_top2",
        "sf_gap_1_2", "sf_d6_agrees_best", "sf_d12_agrees_best", "sf_depth_gap_abs", "sf_cp_abs",
        "in_check", "legal_move_count", "game_phase",
        "elo_mover", "elo_diff_mover",
        "log_clk_mover", "log_eff_spm_mover", "clk_ratio_log_mover", "is_time_trouble_mover",
        "tc_is_classical", "tc_is_rapid", "tc_is_blitz",
    ]
    ctx_vals = {c: df[c].to_numpy() for c in cols_ctx}
    actuals = df["actual_move_uci"].astype(str).tolist()
    jsons = df["cands_eval_json"].astype(str).tolist()

    for i in range(n):
        arr = json.loads(jsons[i])[:kmax]
        cands = [
            {
                "uci": row[0],
                "p_dsc": float(row[1]),
                "rank": int(row[2]),
                "drop_mover": float(row[3]),
                "is_sf_best": int(row[4]),
                "is_d6_best": int(row[5]),
                "is_d12_best": int(row[6]),
            }
            for row in arr
        ]
        ctx = {c: float(ctx_vals[c][i]) for c in cols_ctx}
        xi, lpi, lo = build_candidate_feature_matrix(cands, ctx)
        k = len(cands)
        if k > 0:
            X[i, :k] = xi
            log_p[i, :k] = lpi
            raw_p[i, :k] = [c["p_dsc"] for c in cands]
            drops[i, :k] = [c["drop_mover"] for c in cands]
            is_best[i, :k] = [bool(c["is_sf_best"]) for c in cands]
            mask[i, :k] = True
        log_other[i] = lo
        act = actuals[i]
        u_list = [c["uci"] for c in cands]
        ucis_grid.append(u_list)
        if act in u_list:
            targets[i] = u_list.index(act)

    return {
        "X": X, "log_p": log_p, "raw_p": raw_p, "drops": drops, "is_best": is_best,
        "mask": mask, "log_other": log_other, "targets": targets, "ucis": ucis_grid,
        "df": df,
    }


def raw_dsc_probs(pack: dict[str, Any]) -> np.ndarray:
    n, kmax = pack["raw_p"].shape
    out = np.zeros((n, kmax + 1), dtype=np.float64)
    out[:, :kmax] = np.where(pack["mask"], pack["raw_p"], 0.0)
    s = out[:, :kmax].sum(axis=1)
    out[:, kmax] = np.maximum(EPS_P, 1.0 - np.minimum(1.0 - EPS_P, s))
    out /= out.sum(axis=1, keepdims=True)
    return out


def cluster_boot_diff(nll_a: np.ndarray, nll_b: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    diff = nll_a - nll_b
    grp = pd.DataFrame({"c": clusters, "d": diff}).groupby("c")["d"].agg(["sum", "count"])
    sums, cnts = grp["sum"].to_numpy(), grp["count"].to_numpy()
    nc = len(sums)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s = rng.integers(0, nc, size=nc)
        boots[b] = sums[s].sum() / cnts[s].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_a_better": float(np.mean(boots < 0.0)),
        "n_clusters": int(nc),
    }


def audit_policy_probs(
    pack: dict[str, Any],
    probs: np.ndarray,
    raw_probs: np.ndarray,
    split_name: str,
    clusters: np.ndarray,
) -> dict[str, Any]:
    df = pack["df"]
    y = pack["targets"]
    n, kp1 = probs.shape
    kmax = kp1 - 1
    p_clip = np.clip(probs, 1e-6, 1.0)
    r_clip = np.clip(raw_probs, 1e-6, 1.0)
    idx = np.arange(n)
    nll = -np.log(p_clip[idx, y])
    nll_raw = -np.log(r_clip[idx, y])

    # Top-1 / Top-3 move accuracy (among candidate moves)
    cand_p = probs[:, :kmax]
    order = np.argsort(-cand_p, axis=1)
    top1_acc = float(np.mean(order[:, 0] == y))
    top3_acc = float(np.mean((order[:, 0] == y) | (order[:, 1] == y) | (order[:, 2] == y)))

    # Top-4 arrow calibration ECE (all displayed arrows, exact)
    arrow_p: list[float] = []
    arrow_y: list[int] = []
    for i in range(n):
        # Top-4 by DSC + SF best if outside top-4 (same set displayed on board!)
        k_valid = int(pack["mask"][i].sum())
        shown = list(range(min(4, k_valid)))
        best_pos = np.where(pack["is_best"][i])[0]
        if len(best_pos) > 0 and int(best_pos[0]) not in shown:
            shown.append(int(best_pos[0]))
        for j in shown:
            arrow_p.append(float(probs[i, j]))
            arrow_y.append(1 if y[i] == j else 0)

    ap = np.asarray(arrow_p, dtype=np.float64)
    ay = np.asarray(arrow_y, dtype=np.float64)
    edges = [0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0001]
    bins = []
    arrow_ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ap >= a) & (ap < b)
        cnt = int(m.sum())
        if cnt > 0:
            pm, ym = float(ap[m].mean()), float(ay[m].mean())
            arrow_ece += (cnt / len(ap)) * abs(pm - ym)
            bins.append({
                "bin": f"[{int(round(a*100))}%, {int(round(min(b,1.0)*100))}%)",
                "n": cnt, "pred_prob": round(pm, 4), "actual_play_rate": round(ym, 4), "bias": round(pm - ym, 4),
            })

    # Exact SF-best probability & hit vector (ZERO top-5 truncation!)
    has_best = pack["is_best"].any(axis=1)
    best_idx = np.argmax(pack["is_best"], axis=1)
    p_best_cal = np.where(has_best, probs[idx, best_idx], np.nan)
    p_best_raw = np.where(has_best, raw_probs[idx, best_idx], np.nan)
    y_best = (y == best_idx) & has_best

    # Conditional slices (exact zero-truncation!)
    sf_gap = df["sf_gap_1_2"].to_numpy()
    exact_raw = df["exact_p_dsc_sf_best"].to_numpy()
    only_m = has_best & (sf_gap >= 0.08)
    hidden_m = only_m & (exact_raw < 0.30)
    obvious_m = only_m & (exact_raw >= 0.70)
    mid_only_m = only_m & (exact_raw >= 0.30) & (exact_raw < 0.70)

    def _slice_stats(m: np.ndarray) -> dict[str, Any]:
        cnt = int(m.sum())
        if cnt == 0:
            return {"n": 0}
        pc = float(p_best_cal[m].mean())
        pr = float(p_best_raw[m].mean())
        ya = float(y_best[m].mean())
        brier_c = float(np.mean((p_best_cal[m] - y_best[m]) ** 2))
        brier_r = float(np.mean((p_best_raw[m] - y_best[m]) ** 2))
        return {
            "n": cnt,
            "raw_dsc_pred": round(pr, 4),
            "cal_policy_pred": round(pc, 4),
            "actual_find_rate": round(ya, 4),
            "raw_abs_err": round(abs(pr - ya), 4),
            "cal_abs_err": round(abs(pc - ya), 4),
            "raw_brier": round(brier_r, 4),
            "cal_brier": round(brier_c, 4),
        }

    cond_slices = {
        "All SF-Best Positions": _slice_stats(has_best),
        "All Only-Moves (gap >= 8pp)": _slice_stats(only_m),
        "Obvious Only-Moves (raw p >= 70%)": _slice_stats(obvious_m),
        "Moderate Only-Moves (30% <= raw p < 70%)": _slice_stats(mid_only_m),
        "Hidden Only-Moves (raw p < 30%)": _slice_stats(hidden_m),
        "Hidden Only — Classical": _slice_stats(hidden_m & (df["tc_category"].to_numpy() == "classical")),
        "Hidden Only — Rapid + Blitz": _slice_stats(hidden_m & (df["tc_category"].to_numpy() != "classical")),
        "Hidden Only — Plenty of Time (>10m)": _slice_stats(hidden_m & (df["clk_mover_s"].to_numpy() > 600)),
        "Hidden Only — Time Trouble": _slice_stats(hidden_m & (df["is_time_trouble_mover"].to_numpy() > 0.5)),
        "Hidden Only — Visible at d12": _slice_stats(hidden_m & (df["sf_d12_agrees_best"].to_numpy() > 0.5)),
        "Hidden Only — Deeper than d12": _slice_stats(hidden_m & (df["sf_d12_agrees_best"].to_numpy() < 0.5)),
        "Hidden Only — Outside DSC Top-5": _slice_stats(hidden_m & (df["p_human_finds_best"].to_numpy() == 0.0)),
    }

    # Tempting blunder arrows (moves with drop >= 0.05 and raw_p >= 0.10)
    bl_mask = pack["mask"] & (pack["drops"] >= 0.05) & (pack["raw_p"] >= 0.10)
    bl_p_cal = probs[:, :kmax][bl_mask]
    bl_p_raw = raw_probs[:, :kmax][bl_mask]
    bl_y = (y[:, None] == np.arange(kmax)[None, :])[bl_mask].astype(np.float64)
    tempting_blunder = {
        "n_arrows": int(bl_mask.sum()),
        "raw_dsc_pred": round(float(bl_p_raw.mean()), 4) if bl_mask.any() else 0.0,
        "cal_policy_pred": round(float(bl_p_cal.mean()), 4) if bl_mask.any() else 0.0,
        "actual_play_rate": round(float(bl_y.mean()), 4) if bl_mask.any() else 0.0,
    }

    ci_nll = cluster_boot_diff(nll, nll_raw, clusters)
    return {
        "split": split_name,
        "n_positions": int(n),
        "n_arrow_pairs": int(len(ap)),
        "move_nll": round(float(nll.mean()), 4),
        "raw_dsc_nll": round(float(nll_raw.mean()), 4),
        "nll_delta_vs_raw_dsc": ci_nll,
        "top1_move_acc": round(top1_acc, 4),
        "top3_move_acc": round(top3_acc, 4),
        "arrow_prob_ece": round(float(arrow_ece), 5),
        "arrow_bins": bins,
        "conditional_sf_best": cond_slices,
        "tempting_blunder_arrows": tempting_blunder,
    }


def train_torch_policy(
    tr: dict[str, Any],
    val: dict[str, Any],
    mean: np.ndarray,
    scale: np.ndarray,
    use_mlp: bool,
    epochs: int = 24,
    batch_size: int = 512,
    lr: float = 2e-3,
    wd: float = 2e-3,
    seed: int = 42,
) -> tuple[TorchMovePolicy, float, float]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _norm(arr: np.ndarray) -> torch.Tensor:
        z = np.clip((arr.astype(np.float32) - mean.astype(np.float32)) / scale.astype(np.float32), -8.0, 8.0)
        return torch.from_numpy(z)

    x_tr = _norm(tr["X"])
    lp_tr = torch.from_numpy(tr["log_p"])
    lo_tr = torch.from_numpy(tr["log_other"])
    m_tr = torch.from_numpy(tr["mask"])
    y_tr = torch.from_numpy(tr["targets"])

    x_va = _norm(val["X"]).to(device)
    lp_va = torch.from_numpy(val["log_p"]).to(device)
    lo_va = torch.from_numpy(val["log_other"]).to(device)
    m_va = torch.from_numpy(val["mask"]).to(device)
    y_va = torch.from_numpy(val["targets"]).to(device)

    model = TorchMovePolicy(x_tr.shape[-1], use_mlp=use_mlp, hidden=64, n_blocks=2, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    best_val = 1e9
    best_state = None
    n = len(y_tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(x_tr[idx].to(device), lp_tr[idx].to(device), lo_tr[idx].to(device), m_tr[idx].to(device))
            loss = loss_fn(logits, y_tr[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            v_logits = model(x_va, lp_va, lo_va, m_va)
            v_loss = float(loss_fn(v_logits, y_va).item())
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        v_logits_np = model(x_va, lp_va, lo_va, m_va).cpu().numpy().astype(np.float64)
    y_va_np = val["targets"]

    # Fit post-hoc scalar temperature on Val
    def _tloss(p: np.ndarray) -> float:
        t = math.exp(float(p[0]))
        lg = v_logits_np / t
        lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        pr = ex / ex.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(pr[np.arange(len(y_va_np)), y_va_np], 1e-7, 1.0))))

    res = minimize(_tloss, x0=[0.0], method="BFGS")
    temp = float(math.exp(res.x[0]))
    cal_val = float(res.fun)
    return model, temp, cal_val


def infer_pack_numpy(model_np: MovePolicyModel, pack: dict[str, Any]) -> np.ndarray:
    n, kmax, _ = pack["X"].shape
    out = np.zeros((n, kmax + 1), dtype=np.float64)
    xn = np.clip((pack["X"].astype(np.float64) - model_np.mean) / model_np.scale, -8.0, 8.0)
    offset = xn @ model_np.w_lin + model_np.b_lin
    if model_np.mlp is not None:
        from move_policy import _layernorm, _silu
        m = model_np.mlp
        h = xn @ m["in_w"].T + m["in_b"]
        for bi in range(int(m["n_blocks"])):
            z = _silu(_layernorm(h, m[f"b{bi}_ln1_w"], m[f"b{bi}_ln1_b"]))
            z = z @ m[f"b{bi}_fc1_w"].T + m[f"b{bi}_fc1_b"]
            z = _silu(_layernorm(z, m[f"b{bi}_ln2_w"], m[f"b{bi}_ln2_b"]))
            z = z @ m[f"b{bi}_fc2_w"].T + m[f"b{bi}_fc2_b"]
            h = h + z
        h = _silu(_layernorm(h, m["out_ln_w"], m["out_ln_b"]))
        offset = offset + (h @ m["out_w"].T + m["out_b"]).squeeze(-1)
    cand_logits = (model_np.alpha * pack["log_p"].astype(np.float64) + offset) / model_np.temp
    cand_logits = np.where(pack["mask"], cand_logits, -1e9)
    other_logit = ((model_np.alpha * pack["log_other"].astype(np.float64) + model_np.b_other) / model_np.temp)[:, None]
    logits = np.concatenate([cand_logits, other_logit], axis=1)
    logits -= logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    out = ex / ex.sum(axis=1, keepdims=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--done-dir", type=Path, required=True)
    parser.add_argument("--out-model", type=Path, required=True)
    parser.add_argument("--out-audit", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    files = sorted(args.done_dir.glob("mp_done_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"Loaded {len(df):,} candidate-evaluated positions from {len(files)} shards in {time.time()-t0:.1f}s", flush=True)

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)
    nv_df = df[df["split"] == "prospective_nov2026"].reset_index(drop=True)

    tr = pack_split(tr_df)
    va = pack_split(va_df)
    te = pack_split(te_df)
    nv = pack_split(nv_df)

    # Fit feature standardization strictly on valid training candidate rows
    valid_x = tr["X"][tr["mask"]].astype(np.float64)
    mean = valid_x.mean(axis=0)
    scale = valid_x.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)

    # Baseline 0: Raw DSC-150M (zero truncation)
    p_raw_va = raw_dsc_probs(va)
    p_raw_te = raw_dsc_probs(te)
    p_raw_nv = raw_dsc_probs(nv)
    raw_va_nll = float(-np.mean(np.log(np.clip(p_raw_va[np.arange(len(va_df)), va["targets"]], 1e-6, 1.0))))
    print(f"[Val] Raw DSC-150M (exact zero-truncation) NLL = {raw_va_nll:.4f}", flush=True)

    # Model 1: Parametric Bounded-Rationality Softmax (linear logit offset)
    m_lin, t_lin, nll_lin_va = train_torch_policy(tr, va, mean, scale, use_mlp=False, epochs=24, lr=4e-3, wd=1e-3, seed=42)
    print(f"[Val] Parametric Bounded-Rationality Softmax NLL = {nll_lin_va:.4f} (alpha={m_lin.alpha.item():.3f}, T={t_lin:.3f})", flush=True)

    # Model 2: Calculation-Adjusted Residual MLP Softmax
    m_mlp, t_mlp, nll_mlp_va = train_torch_policy(tr, va, mean, scale, use_mlp=True, epochs=26, lr=2e-3, wd=2e-3, seed=42)
    print(f"[Val] Calculation-Adjusted Residual MLP Softmax NLL = {nll_mlp_va:.4f} (alpha={m_mlp.alpha.item():.3f}, T={t_mlp:.3f})", flush=True)

    # Pick winner strictly on Val!
    if nll_mlp_va < nll_lin_va - 0.001:
        winner_torch, winner_temp, winner_name = m_mlp, t_mlp, "resmlp_softmax"
    else:
        winner_torch, winner_temp, winner_name = m_lin, t_lin, "parametric_softmax"
    print(f"Selected winner on Val: {winner_name}", flush=True)

    art = winner_torch.export_numpy_artifact(mean, scale, winner_temp)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, args.out_model)
    print(f"Saved pure-NumPy move policy to {args.out_model} ({args.out_model.stat().st_size / 1024:.1f} KB)", flush=True)

    # Load back through pure-NumPy MovePolicyModel to guarantee 100% parity with live inference!
    mp = MovePolicyModel.load(args.out_model)
    p_cal_te = infer_pack_numpy(mp, te)
    p_cal_nv = infer_pack_numpy(mp, nv)

    # Also score linear model on Dev & Nov for comparison table
    mp_lin = MovePolicyModel(m_lin.export_numpy_artifact(mean, scale, t_lin))
    p_lin_te = infer_pack_numpy(mp_lin, te)
    p_lin_nv = infer_pack_numpy(mp_lin, nv)

    ev_te = np.array([normalize_event_cluster(e, m) for e, m in zip(te_df["event"], te_df["month"])])
    tr_nv = nv_df["tour_id"].to_numpy()

    aud_dev = audit_policy_probs(te, p_cal_te, p_raw_te, "Dev-Test (2026-09/10)", ev_te)
    aud_nov = audit_policy_probs(nv, p_cal_nv, p_raw_nv, "Prospective Nov 2026", tr_nv)
    aud_dev_raw = audit_policy_probs(te, p_raw_te, p_raw_te, "Dev-Test Raw DSC-150M (Exact)", ev_te)
    aud_nov_raw = audit_policy_probs(nv, p_raw_nv, p_raw_nv, "Prospective Nov 2026 Raw DSC-150M (Exact)", tr_nv)

    summary = {
        "model_selected": winner_name,
        "val_comparison": {
            "raw_dsc_exact_nll": round(raw_va_nll, 4),
            "parametric_softmax_nll": round(nll_lin_va, 4),
            "resmlp_softmax_nll": round(nll_mlp_va, 4),
        },
        "parametric_dev_nll": round(float(-np.mean(np.log(np.clip(p_lin_te[np.arange(len(te_df)), te["targets"]], 1e-6, 1.0)))), 4),
        "parametric_nov_nll": round(float(-np.mean(np.log(np.clip(p_lin_nv[np.arange(len(nv_df)), nv["targets"]], 1e-6, 1.0)))), 4),
        "dev_test": aud_dev,
        "prospective_nov2026": aud_nov,
        "dev_test_raw_dsc_exact": {
            "move_nll": aud_dev_raw["move_nll"],
            "top1_move_acc": aud_dev_raw["top1_move_acc"],
            "top3_move_acc": aud_dev_raw["top3_move_acc"],
            "arrow_prob_ece": aud_dev_raw["arrow_prob_ece"],
        },
        "prospective_nov2026_raw_dsc_exact": {
            "move_nll": aud_nov_raw["move_nll"],
            "top1_move_acc": aud_nov_raw["top1_move_acc"],
            "top3_move_acc": aud_nov_raw["top3_move_acc"],
            "arrow_prob_ece": aud_nov_raw["arrow_prob_ece"],
        },
    }
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.write_text(json.dumps(summary, indent=2))

    print("\n=== MOVE POLICY AUDIT SUMMARY ===", flush=True)
    for label, aud in [("DEV-TEST (N=18,445)", aud_dev), ("PROSPECTIVE NOV 2026 (N=2,698)", aud_nov)]:
        ci = aud["nll_delta_vs_raw_dsc"]
        print(f"\n[{label}] NLL={aud['move_nll']:.4f} vs Raw DSC={aud['raw_dsc_nll']:.4f} (d={ci['delta']:+.4f}, CI=[{ci['ci_lo']:+.4f}, {ci['ci_hi']:+.4f}], P={ci['p_a_better']:.4f})")
        print(f"  Top1={aud['top1_move_acc']*100:.2f}% Top3={aud['top3_move_acc']*100:.2f}% ArrowECE={aud['arrow_prob_ece']:.5f}")
        print(f"  Tempting Blunders: {aud['tempting_blunder_arrows']}")
        for sk, sv in aud["conditional_sf_best"].items():
            if sv["n"] > 0:
                print(f"  {sk:<42} N={sv['n']:5d} | Raw={sv['raw_dsc_pred']*100:5.1f}% Cal={sv['cal_policy_pred']*100:5.1f}% Actual={sv['actual_find_rate']*100:5.1f}% (Brier {sv['raw_brier']:.4f} -> {sv['cal_brier']:.4f})")


if __name__ == "__main__":
    main()
