"""Phase 6 Part 1 (B600): Superhuman KataGo (kata1-b18c384nbt) CondPol Training & Fold-0 Ablation Gate."""

import argparse
import copy
import csv
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BRANCH_DIR = r"D:\圍棋\分支B"
KATAGO_PY_DIR = os.path.join(BRANCH_DIR, "katago_py")
if BRANCH_DIR not in sys.path:
    sys.path.insert(0, BRANCH_DIR)
if KATAGO_PY_DIR not in sys.path:
    sys.path.insert(0, KATAGO_PY_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from torch.amp import GradScaler, autocast

import b500_condpol as cp
import b500_fast_kgfeat as fk
import b500_se_model as sm
from branchB_B500_pilot_c2_kg import compute_exact_opp_ranks, extract_kg_bag16_chunked
from katago.train.load_model import load_model

WORK_DIR = os.path.join(BRANCH_DIR, "work")
PROD_DIR = os.path.join(WORK_DIR, "b600_prod")
PILOT_DIR = os.path.join(WORK_DIR, "b500_pilot")
B510_DIR = os.path.join(WORK_DIR, "b510_prod")
TRAIN_CSV_DIR = r"D:\圍棋\Data_set\棋力預測\train"

META_1M_PATH = os.path.join(WORK_DIR, "b3_meta_folds.npz")
SUBSET_198K_PATH = os.path.join(WORK_DIR, "b3_allmoves_subset198k.npz")
CKPT_KATA1 = os.path.join(
    KATAGO_PY_DIR,
    "kata1_b18c384nbt",
    "kata1-b18c384nbt-s9996604416-d4316597426",
    "model.ckpt",
)
VAL_SGFS_NPZ = os.path.join(PILOT_DIR, "val_sgfs.npz")
VAL_SPLIT_NPZ = os.path.join(PILOT_DIR, "val_split.npz")
R0_BASE_NPZ = os.path.join(PILOT_DIR, "r0_baselines.npz")
B510_F0_VAL_NPZ = os.path.join(B510_DIR, "b510_fold0_val_check.npz")
B521_PG_NPZ = os.path.join(WORK_DIR, "pergame_B521.npz")
B521_BAYES_NPZ = os.path.join(WORK_DIR, "bayes_B521.npz")
B520_BLEND_NPZ = os.path.join(WORK_DIR, "branchB_B520_blend.npz")

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = 10
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}
E1 = 1.0 / math.e

GAMES_PER_RANK = 16000  # 160,000 games/fold -> 320,000 bags -> 2,560,000 moves -> 20,000 steps
UNFREEZE_FROM = 12
BATCH_BAGS = 16
BAG_SIZE = 8
BATCH_POS = BATCH_BAGS * BAG_SIZE  # 128
EPOCHS = 1.0
WARMUP_STEPS = 1000
LR_HEAD_WARMUP = 1.0e-3
LR_HEAD_JOINT = 5.0e-4
LR_BACKBONE = 2.0e-5
W_CLIP = 0.8
USE_CTX = False
ALLOW_PASS_DELTA = False
N_PREC_SCALARS = 8
W_DISC = 0.50
W_BAG_UNW = 0.05
W_BAG_W = 0.30
L2_COEF = 20.0
MON_PER_RANK = 50
MON_K_SIDE = 24
MON_EVERY = 4000  # evaluate at 4000, 8000, 12000, 16000, 20000

REGIME_NAMES = (
    "all",
    "open_t0_59",
    "mid_t60_149",
    "end_t150p",
    "close_wr15_85",
    "complex_wr10_90_ent15",
    "behind_wr05_45",
    "punish_or_t2d15",
)
N_REGIMES = len(REGIME_NAMES)

KG2_SIDE_COLS = (
    "ai_plp_mean",
    "ai_gap_mean",
    "ai_top1_mean",
    "ai_ent_mean",
    "all_dwr_mean",
    "all_dsl_mean",
    "all_dsl_p90",
    "all_blunder3_rate",
    "all_blunder7_rate",
    "close_frac",
    "close_ai_gap_mean",
    "close_ai_top1_mean",
    "close_dwr_mean",
    "close_dsl_mean",
    "close_dsl_p90",
    "close_blunder5_rate",
    "punish_frac",
    "punish_ai_gap_mean",
    "punish_dsl_mean",
    "sharp_ai_top1_mean",
    "e3_std",
    "e3_iqr",
    "e3_q25",
    "e3_close_minus_garbage",
)
KG2_STAT_NAMES = tuple([f"{sd}_{nm}" for sd in ("own", "opp") for nm in KG2_SIDE_COLS])


def load_npz(path: str) -> dict:
    with open(path, "rb") as f:
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}


def save_npz_atomic(path: str, **kwargs) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **kwargs)
    os.replace(tmp, path)


def save_torch_atomic(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
    os.replace(tmp, path)


def write_text_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def pick(P: np.ndarray) -> np.ndarray:
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)


def score_arr(pr: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))


def softmax_lp(lp: np.ndarray) -> np.ndarray:
    z = lp - lp.max(1, keepdims=True)
    e = np.exp(z)
    return (e / np.maximum(e.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def cum_to_probs(Q: np.ndarray) -> np.ndarray:
    Q = np.minimum.accumulate(np.clip(Q, 0.0, 1.0), axis=1)
    C = np.hstack([np.ones((len(Q), 1), dtype=Q.dtype), Q, np.zeros((len(Q), 1), dtype=Q.dtype)])
    P = np.clip(C[:, :-1] - C[:, 1:], 1e-7, None)
    return (P / P.sum(1, keepdims=True)).astype(np.float32)


def nll_of(P: np.ndarray, y: np.ndarray) -> float:
    pc = np.clip(P, 1e-7, 1.0)
    pc = pc / pc.sum(1, keepdims=True)
    return float(-np.log(pc[np.arange(len(y)), y]).mean())


def metrics_1g(P: np.ndarray, y: np.ndarray) -> dict:
    pr = pick(P)
    sc = score_arr(pr, y)
    a4d = (y >= 3) & (y <= 7)
    return dict(
        sc=float(sc.mean()),
        a4d=float(sc[a4d].mean()) if a4d.any() else float("nan"),
        acc=float((pr == y).mean()),
        off1=float((np.abs(pr - y) <= 1).mean()),
        nll=nll_of(P, y),
    )


def metrics_query(P: np.ndarray, y: np.ndarray, n: np.ndarray) -> dict:
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: float(sc[n == k].mean()) for k in (5, 10, 15, 20)}
    eq4 = float(np.mean(list(byn.values())))
    a4d = (y >= 3) & (y <= 7)
    eq4_a4d = float(np.mean([sc[a4d & (n == k)].mean() for k in (5, 10, 15, 20)]))
    return dict(eq4=eq4, eq4_a4d=eq4_a4d, byn=byn, nll=nll_of(P, y))


def load_kata1_model(device: str):
    """Load superhuman kata1-b18c384nbt SWA model cleanly, freezing all base parameters."""
    model, swa_model, _ = load_model(CKPT_KATA1, use_swa=True, device=device, pos_len=19, verbose=False)
    active = (swa_model.module if hasattr(swa_model, "module") else swa_model) if swa_model is not None else model
    used_swa = swa_model is not None
    if used_swa:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    active = active.to(device).eval()
    for p in active.parameters():
        p.requires_grad = False
    assert active.metadata_encoder is None, "Expected metadata_encoder is None for kata1"
    return active, used_swa


def extract_8_prec_scalars(
    out_policy: torch.Tensor,
    out_value: torch.Tensor,
    out_miscvalue: torch.Tensor,
    occ: torch.Tensor,
    tb: torch.Tensor,
    trnb: torch.Tensor,
    ib: torch.Tensor,
    hdb: torch.Tensor,
):
    """Compute exact fp32 policy scalars and 8-col precision conditioning features."""
    pl_ref = out_policy[:, 0, :].float()
    b_plp, b_pgp, b_t1, b_ent, b_t2d, _ = sm.extract_policy_scalars(pl_ref, occ, tb)
    wr_t = out_value.float().softmax(dim=1)[:, 0]
    sl_tanh = torch.tanh(out_miscvalue.float()[:, 2])
    ctx = torch.stack([trnb, ib, hdb], dim=1)
    prec_sc = torch.stack([b_plp, b_pgp, b_ent, trnb, ib, hdb, wr_t, sl_tanh], dim=1)
    return pl_ref, ctx, prec_sc, (b_plp, b_pgp, b_t1, b_ent, b_t2d, wr_t, out_miscvalue.float()[:, 2] * 20.0)


def eval_pergame_cv(X: np.ndarray, y: np.ndarray, fold: np.ndarray, use_hgb=True, c_lr=0.12, seed=42):
    """Player-grouped 5-fold CV over per-game matrices returning (metrics_dict, oof_probs)."""
    X_c = np.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    n = len(y)
    oof_lr = np.zeros((n, NR), dtype=np.float32)
    oof_hgb = np.zeros((n, NR), dtype=np.float32)

    for k in range(5):
        tr, va = fold != k, fold == k
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(X_c[tr]), -6.0, 6.0)
        Zva = np.clip(sc.transform(X_c[va]), -6.0, 6.0)
        p_mc = LogisticRegression(C=c_lr, max_iter=350, tol=1e-3).fit(Ztr, y[tr]).predict_proba(Zva).astype(np.float32)
        if use_hgb:
            q_ord = np.zeros((va.sum(), NR - 1), dtype=np.float32)
            for r_t in range(NR - 1):
                cord = LogisticRegression(C=c_lr, max_iter=250, tol=1e-3).fit(Ztr, (y[tr] > r_t).astype(np.int64))
                q_ord[:, r_t] = cord.predict_proba(Zva)[:, 1]
            oof_lr[va] = 0.55 * p_mc + 0.45 * cum_to_probs(q_ord)
            hgb = HistGradientBoostingClassifier(
                max_iter=220,
                learning_rate=0.04,
                max_depth=4,
                min_samples_leaf=25,
                l2_regularization=4.0,
                random_state=seed + k,
            ).fit(X_c[tr], y[tr])
            oof_hgb[va] = hgb.predict_proba(X_c[va]).astype(np.float32)
        else:
            oof_lr[va] = p_mc

    P = (0.55 * oof_lr + 0.45 * oof_hgb) if use_hgb else oof_lr
    return metrics_1g(P, y), P


def eval_query_cv(X_q: np.ndarray, y_q: np.ndarray, q_fold: np.ndarray, use_hgb=True, seed=42):
    """Player-grouped 5-fold CV over query-level matrices returning (P_oof, lr_oof)."""
    nq = len(y_q)
    oof_lr = np.zeros((nq, NR), dtype=np.float32)
    oof_hgb = np.zeros((nq, NR), dtype=np.float32)
    X_clean = np.nan_to_num(X_q, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)

    for k in range(5):
        tr, va = q_fold != k, q_fold == k
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(X_clean[tr]), -8.0, 8.0)
        Zva = np.clip(sc.transform(X_clean[va]), -8.0, 8.0)
        p_mc = LogisticRegression(C=0.15, max_iter=350, tol=1e-3).fit(Ztr, y_q[tr]).predict_proba(Zva).astype(np.float32)
        q_ord = np.zeros((va.sum(), NR - 1), dtype=np.float32)
        for r_t in range(NR - 1):
            cord = LogisticRegression(C=0.12, max_iter=250, tol=1e-3).fit(Ztr, (y_q[tr] > r_t).astype(np.int64))
            q_ord[:, r_t] = cord.predict_proba(Zva)[:, 1]
        oof_lr[va] = 0.55 * p_mc + 0.45 * cum_to_probs(q_ord)
        if use_hgb:
            hgb = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.04,
                max_depth=4,
                min_samples_leaf=30,
                l2_regularization=5.0,
                random_state=seed + k,
            ).fit(X_clean[tr], y_q[tr])
            oof_hgb[va] = hgb.predict_proba(X_clean[va]).astype(np.float32)

    P = (0.65 * oof_lr + 0.35 * oof_hgb) if use_hgb else oof_lr
    return P, oof_lr


def blend_convex_exact_cv(p_list: list, y_arr: np.ndarray, fold_arr: np.ndarray):
    """Fold-safe 1D/Powell convex log-prob simplex blend maximizing NLL per outer fold."""
    lps = []
    for p in p_list:
        lp = np.log(np.clip(p, 1e-7, 1.0))
        lp = lp - lp.mean(1, keepdims=True)
        lps.append(lp.astype(np.float64))

    m_cnt = len(lps)
    oof = np.zeros((len(y_arr), NR), dtype=np.float32)
    ws_fold, taus_fold = [], []
    alphas = np.linspace(0.0, 1.0, 101)
    taus = np.linspace(0.5, 2.0, 31)

    for k in range(5):
        tr, va = fold_arr != k, fold_arr == k
        y_tr = y_arr[tr]
        idx_tr = np.arange(len(y_tr))
        lp_tr = [lp[tr] for lp in lps]
        lp_va = [lp[va] for lp in lps]

        if m_cnt == 2:
            best_nll, best_a, best_t = 1e9, 0.5, 1.0
            for a in alphas:
                z_base = (1.0 - a) * lp_tr[0] + a * lp_tr[1]
                for t in taus:
                    z = z_base / t
                    z -= z.max(1, keepdims=True)
                    nll = float((np.log(np.exp(z).sum(1)) - z[idx_tr, y_tr]).mean())
                    if nll < best_nll:
                        best_nll, best_a, best_t = nll, float(a), float(t)
            w_opt = np.array([1.0 - best_a, best_a], dtype=np.float64)
            tau_opt = best_t
        else:
            def _nll_vec(params):
                logits = np.concatenate([[0.0], params[: m_cnt - 1]])
                logits -= logits.max()
                w = np.exp(logits)
                w /= w.sum()
                tau = math.exp(float(np.clip(params[m_cnt - 1], -0.7, 0.7)))
                z = sum(w[i] * lp_tr[i] for i in range(m_cnt)) / tau
                z -= z.max(1, keepdims=True)
                return float((np.log(np.exp(z).sum(1)) - z[idx_tr, y_tr]).mean())

            inits = [
                np.zeros(m_cnt, dtype=np.float64),
                np.array([-1.5] * (m_cnt - 1) + [0.0], dtype=np.float64),
                np.array([-2.0] + [-2.5] * max(0, m_cnt - 2) + [0.0], dtype=np.float64),
            ]
            best_res = None
            for x0 in inits:
                res = minimize(_nll_vec, x0, method="Powell", options={"ftol": 1e-6, "xtol": 1e-4, "maxiter": 600})
                if best_res is None or res.fun < best_res.fun:
                    best_res = res
            logits = np.concatenate([[0.0], best_res.x[: m_cnt - 1]])
            logits -= logits.max()
            w_opt = np.exp(logits)
            w_opt /= w_opt.sum()
            tau_opt = math.exp(float(np.clip(best_res.x[m_cnt - 1], -0.7, 0.7)))

        ws_fold.append(w_opt)
        taus_fold.append(tau_opt)
        z_va = sum(w_opt[i] * lp_va[i] for i in range(m_cnt)) / tau_opt
        oof[va] = softmax_lp(z_va)

    return oof, np.mean(ws_fold, axis=0), float(np.mean(taus_fold))


def _norm_sums_cnts(s: np.ndarray, c: np.ndarray):
    ok = c > 0
    cs = np.maximum(c, 1.0)[..., None]
    lp = np.where(ok[..., None], s / cs, 0.0)
    lp -= lp.mean(-1, keepdims=True)
    return lp, ok


def build_features_from_agg(
    sums_lpt: np.ndarray,
    cnts: np.ndarray,
    sums_wlpt: np.ndarray,
    wcnts: np.ndarray,
    hds_g: np.ndarray,
    isb_g: np.ndarray,
    use_regimes: int = 4,
    sums_gap: np.ndarray | None = None,
    sums_top1: np.ndarray | None = None,
    sums_ent: np.ndarray | None = None,
    uncollapsed_regimes: tuple = (0,),
    kg2_stats: np.ndarray | None = None,
):
    """Build per-game feature matrix flexibly supporting 4-stage core203, 8-regime, uncollapsed 10-rank, and kg2_stats48."""
    slp = sums_lpt[:, :use_regimes].transpose(2, 0, 1, 3).astype(np.float32)  # (N, 2, R, 10)
    swlp = sums_wlpt[:, :use_regimes].transpose(2, 0, 1, 3).astype(np.float32)
    cnt = cnts[:, :use_regimes].transpose(2, 0, 1).astype(np.float32)        # (N, 2, R)
    wcn = wcnts[:, :use_regimes].transpose(2, 0, 1).astype(np.float32)
    n_g = len(cnt)
    ar = np.arange(NR, dtype=np.float32)[None, :]

    lp_u, ok_u = _norm_sums_cnts(slp, cnt)
    lp_w, ok_w = _norm_sums_cnts(swlp, wcn)
    X_u = np.hstack([lp_u.reshape(n_g, -1), ok_u.astype(np.float32).reshape(n_g, -1)]).astype(np.float32)
    X_w = np.hstack([lp_w.reshape(n_g, -1), ok_w.astype(np.float32).reshape(n_g, -1)]).astype(np.float32)

    e_u, e_w = [], []
    for sd in (0, 1):
        for st in range(use_regimes):
            zu = lp_u[:, sd, st] * np.maximum(cnt[:, sd, st], 1.0)[:, None]
            zw = lp_w[:, sd, st] * np.maximum(wcn[:, sd, st], 1.0)[:, None]
            e_u.append(np.where(ok_u[:, sd, st], (softmax_lp(zu) * ar).sum(1), 4.5))
            e_w.append(np.where(ok_w[:, sd, st], (softmax_lp(zw) * ar).sum(1), 4.5))
    e_u = np.stack(e_u, axis=1).astype(np.float32)  # (N, 2*R)
    e_w = np.stack(e_w, axis=1).astype(np.float32)
    meta = np.stack([hds_g, isb_g, (2.0 * isb_g - 1.0) * hds_g], axis=1).astype(np.float32)
    blocks = [X_u, X_w, e_u, e_w, e_u[:, use_regimes:] - e_u[:, :use_regimes], e_w[:, use_regimes:] - e_w[:, :use_regimes], meta]

    if sums_gap is not None and sums_top1 is not None and sums_ent is not None and len(uncollapsed_regimes) > 0:
        r_idx = list(uncollapsed_regimes)
        c_sub = cnts[:, r_idx].transpose(2, 0, 1).astype(np.float32)
        for s_mat in (sums_gap, sums_top1, sums_ent):
            m_sub = s_mat[:, r_idx].transpose(2, 0, 1, 3).astype(np.float32)
            mu_norm, _ = _norm_sums_cnts(m_sub, c_sub)
            blocks.append(mu_norm.reshape(n_g, -1).astype(np.float32))

    if kg2_stats is not None:
        blocks.append(kg2_stats.astype(np.float32))

    return np.hstack(blocks).astype(np.float32), X_u


def aggregate_b600_game_moves(
    n_games: int,
    emit_off: np.ndarray,
    val_res: dict,
    lpt_m: np.ndarray,
    gap_m: np.ndarray,
    top1_m: np.ndarray,
    ent_m: np.ndarray,
    wm_m: np.ndarray,
    ai_plp_m: np.ndarray,
    ai_gap_m: np.ndarray,
    ai_top1_m: np.ndarray,
    ai_ent_m: np.ndarray,
    ai_t2d_m: np.ndarray,
    wr_m: np.ndarray,
    sl_m: np.ndarray,
):
    """Aggregate move predictions into 8 state-conditioned regimes (2, 8, N, 10) plus 48-col kg2_stats."""
    n_mv = len(lpt_m)
    isown_m = val_res["isown"].astype(np.int8)
    isb_m = val_res["isb"].astype(np.int8)
    turns_m = val_res["turns"].astype(np.int32)
    gidx_m = val_res["gidx"].astype(np.int64)

    # Chronological d_wr, d_sl, and previous-opponent-blunder punish flags within each game slice
    d_wr_m = np.zeros(n_mv, dtype=np.float32)
    d_sl_m = np.zeros(n_mv, dtype=np.float32)
    has_next_m = np.zeros(n_mv, dtype=bool)
    prev_d_wr_m = np.zeros(n_mv, dtype=np.float32)
    prev_d_sl_m = np.zeros(n_mv, dtype=np.float32)

    for g in range(n_games):
        a, b = int(emit_off[g]), int(emit_off[g + 1])
        if b - a >= 2:
            seq_ok = turns_m[a + 1 : b] == (turns_m[a : b - 1] + 1)
            same_side = isb_m[a + 1 : b] == isb_m[a : b - 1]
            post_wr = np.where(same_side, wr_m[a + 1 : b], 1.0 - wr_m[a + 1 : b])
            post_sl = np.where(same_side, sl_m[a + 1 : b], -sl_m[a + 1 : b])
            dw = np.clip(wr_m[a : b - 1] - post_wr, -1.0, 1.0)
            ds = np.clip(sl_m[a : b - 1] - post_sl, -60.0, 60.0)
            d_wr_m[a : b - 1] = np.where(seq_ok, dw, 0.0)
            d_sl_m[a : b - 1] = np.where(seq_ok, ds, 0.0)
            has_next_m[a : b - 1] = seq_ok

            opp_prev = seq_ok & (isb_m[a + 1 : b] != isb_m[a : b - 1])
            prev_d_wr_m[a + 1 : b] = np.where(opp_prev, dw, 0.0)
            prev_d_sl_m[a + 1 : b] = np.where(opp_prev, ds, 0.0)

    close_m = (wr_m >= 0.15) & (wr_m <= 0.85)
    complex_m = (wr_m >= 0.10) & (wr_m <= 0.90) & (ai_ent_m >= 1.50)
    behind_m = (wr_m >= 0.05) & (wr_m < 0.45)
    is_punish_m = (prev_d_sl_m >= 3.0) | (prev_d_wr_m >= 0.06)
    punish_sharp_m = is_punish_m | (ai_t2d_m >= 1.50)

    regime_masks = (
        np.ones(n_mv, dtype=bool),
        turns_m < 60,
        (turns_m >= 60) & (turns_m < 150),
        turns_m >= 150,
        close_m,
        complex_m,
        behind_m,
        punish_sharp_m,
    )

    sums_lpt = np.zeros((2, N_REGIMES, n_games, NR), dtype=np.float32)
    sums_wlpt = np.zeros((2, N_REGIMES, n_games, NR), dtype=np.float32)
    sums_gap = np.zeros((2, N_REGIMES, n_games, NR), dtype=np.float32)
    sums_top1 = np.zeros((2, N_REGIMES, n_games, NR), dtype=np.float32)
    sums_ent = np.zeros((2, N_REGIMES, n_games, NR), dtype=np.float32)
    cnts = np.zeros((2, N_REGIMES, n_games), dtype=np.float32)
    wcnts = np.zeros((2, N_REGIMES, n_games), dtype=np.float32)

    wlpt_m = lpt_m * wm_m[:, None]
    for s_idx, want_own in ((0, 1), (1, 0)):
        smask = isown_m == want_own
        if not smask.any():
            continue
        for r_idx, rmask in enumerate(regime_masks):
            pm = smask & rmask
            if pm.any():
                gp = gidx_m[pm]
                np.add.at(sums_lpt[s_idx, r_idx], gp, lpt_m[pm])
                np.add.at(sums_wlpt[s_idx, r_idx], gp, wlpt_m[pm])
                np.add.at(sums_gap[s_idx, r_idx], gp, gap_m[pm])
                np.add.at(sums_top1[s_idx, r_idx], gp, top1_m[pm])
                np.add.at(sums_ent[s_idx, r_idx], gp, ent_m[pm])
                np.add.at(cnts[s_idx, r_idx], gp, 1.0)
                np.add.at(wcnts[s_idx, r_idx], gp, wm_m[pm])

    # Per-move expected rank (0..9) from conditional policy logits
    ar = np.arange(NR, dtype=np.float32)[None, :]
    e3_move = (softmax_lp(lpt_m) * ar).sum(1).astype(np.float32)

    kg2_stats = np.zeros((n_games, len(KG2_STAT_NAMES)), dtype=np.float32)
    for g in range(n_games):
        a, b = int(emit_off[g]), int(emit_off[g + 1])
        if b <= a:
            continue
        io_g = isown_m[a:b]
        hn_g = has_next_m[a:b]
        cl_g = close_m[a:b]
        pn_g = is_punish_m[a:b]
        sh_g = ai_t2d_m[a:b] >= 1.50
        plp_g = ai_plp_m[a:b]
        gap_g = ai_gap_m[a:b]
        t1_g = ai_top1_m[a:b]
        ent_g = ai_ent_m[a:b]
        dwr_g = d_wr_m[a:b]
        dsl_g = d_sl_m[a:b]
        e3_g = e3_move[a:b]

        for s_idx, want_own in ((0, 1), (1, 0)):
            m_s = io_g == want_own
            n_s = int(m_s.sum())
            if n_s == 0:
                continue
            off_c = s_idx * 24

            m_hn = m_s & hn_g
            m_cl = m_s & cl_g
            m_cl_hn = m_cl & hn_g
            m_pn = m_s & pn_g
            m_pn_hn = m_pn & hn_g
            m_sh = m_s & sh_g

            kg2_stats[g, off_c + 0] = float(plp_g[m_s].mean())
            kg2_stats[g, off_c + 1] = float(gap_g[m_s].mean())
            kg2_stats[g, off_c + 2] = float(t1_g[m_s].mean())
            kg2_stats[g, off_c + 3] = float(ent_g[m_s].mean())

            if m_hn.any():
                dsl_s = dsl_g[m_hn]
                kg2_stats[g, off_c + 4] = float(dwr_g[m_hn].mean())
                kg2_stats[g, off_c + 5] = float(dsl_s.mean())
                kg2_stats[g, off_c + 6] = float(np.percentile(dsl_s, 90))
                kg2_stats[g, off_c + 7] = float((dsl_s >= 3.0).mean())
                kg2_stats[g, off_c + 8] = float((dsl_s >= 7.0).mean())

            kg2_stats[g, off_c + 9] = float(m_cl.sum()) / float(n_s)
            if m_cl.any():
                kg2_stats[g, off_c + 10] = float(gap_g[m_cl].mean())
                kg2_stats[g, off_c + 11] = float(t1_g[m_cl].mean())
            if m_cl_hn.any():
                dsl_cl = dsl_g[m_cl_hn]
                kg2_stats[g, off_c + 12] = float(dwr_g[m_cl_hn].mean())
                kg2_stats[g, off_c + 13] = float(dsl_cl.mean())
                kg2_stats[g, off_c + 14] = float(np.percentile(dsl_cl, 90))
                kg2_stats[g, off_c + 15] = float((dsl_cl >= 5.0).mean())

            kg2_stats[g, off_c + 16] = float(m_pn.sum()) / float(n_s)
            if m_pn.any():
                kg2_stats[g, off_c + 17] = float(gap_g[m_pn].mean())
            if m_pn_hn.any():
                kg2_stats[g, off_c + 18] = float(dsl_g[m_pn_hn].mean())
            if m_sh.any():
                kg2_stats[g, off_c + 19] = float(t1_g[m_sh].mean())

            e3_s = e3_g[m_s]
            kg2_stats[g, off_c + 20] = float(e3_s.std())
            q25, q75 = np.percentile(e3_s, [25, 75])
            kg2_stats[g, off_c + 21] = float(q75 - q25)
            kg2_stats[g, off_c + 22] = float(q25)
            m_garb = m_s & (~cl_g)
            if m_cl.any() and m_garb.any():
                kg2_stats[g, off_c + 23] = float(e3_g[m_cl].mean() - e3_g[m_garb].mean())

    kg2_stats = np.nan_to_num(kg2_stats, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    return dict(
        sums_lpt=sums_lpt,
        sums_wlpt=sums_wlpt,
        sums_gap=sums_gap,
        sums_top1=sums_top1,
        sums_ent=sums_ent,
        cnts=cnts,
        wcnts=wcnts,
        kg2_stats=kg2_stats,
        kg2_stat_names=np.array(KG2_STAT_NAMES),
        regime_names=np.array(REGIME_NAMES),
        diag_dwr_mean=float(d_wr_m[has_next_m].mean()) if has_next_m.any() else 0.0,
        diag_dsl_mean=float(d_sl_m[has_next_m].mean()) if has_next_m.any() else 0.0,
    )


def sample_fold_training_sgfs(meta: dict, fold_k: int, seed: int, subset_keys_set: set):
    """Sample 160k balanced HD<=1 train games (fold!=k) + 500 zero-leakage monitor games (fold==k)."""
    fold_1m = meta["fold_1m"].astype(np.int64)
    hd_1m = meta["hd_1m"].astype(np.int64)
    rank_raw = meta["rank_1m"]
    rank_1m = (
        rank_raw.astype(np.int64)
        if np.issubdtype(rank_raw.dtype, np.integer)
        else np.array([RANK_TO_IDX[str(x)] for x in rank_raw], dtype=np.int64)
    )
    pid_1m = np.array([str(x) for x in meta["pid_1m"]])
    key_1m = np.array([str(x) for x in meta["key_1m"]])

    va_pids_k = set(pid_1m[fold_1m == fold_k].tolist())
    rng = np.random.default_rng(seed)
    rng_mon = np.random.default_rng(seed + 777)

    chosen_parts, mon_parts = [], []
    for r in range(NR):
        cand_idx = np.where((fold_1m != fold_k) & (hd_1m <= 1) & (rank_1m == r))[0]
        keep = np.array([pid_1m[i] not in va_pids_k for i in cand_idx], dtype=bool)
        cand_idx = cand_idx[keep]
        assert len(cand_idx) >= GAMES_PER_RANK, f"Fold {fold_k} rank {RANKS[r]} insufficient games: {len(cand_idx)}"
        sel = rng.choice(cand_idx, size=GAMES_PER_RANK, replace=False)
        sel.sort()
        chosen_parts.append(sel)

        mon_cand = np.where((fold_1m == fold_k) & (hd_1m <= 1) & (rank_1m == r))[0]
        mon_keep = np.array([key_1m[i] not in subset_keys_set for i in mon_cand], dtype=bool)
        mon_cand = mon_cand[mon_keep]
        assert len(mon_cand) >= MON_PER_RANK, f"Fold {fold_k} rank {RANKS[r]} insufficient mon games: {len(mon_cand)}"
        sel_mon = rng_mon.choice(mon_cand, size=MON_PER_RANK, replace=False)
        sel_mon.sort()
        mon_parts.append(sel_mon)

    tr_idx = np.concatenate(chosen_parts)
    tr_keys, tr_pids, tr_y, tr_hd = key_1m[tr_idx], pid_1m[tr_idx], rank_1m[tr_idx], hd_1m[tr_idx]
    mon_idx = np.concatenate(mon_parts)
    mon_keys, mon_pids, mon_y, mon_hd = key_1m[mon_idx], pid_1m[mon_idx], rank_1m[mon_idx], hd_1m[mon_idx]

    assert len(set(tr_pids.tolist()) & va_pids_k) == 0, f"Fold {fold_k} PLAYER OVERLAP DETECTED!"
    assert len(set(tr_pids.tolist()) & set(mon_pids.tolist())) == 0, f"Fold {fold_k} TRAIN-MON PLAYER OVERLAP!"
    assert len(set(mon_keys.tolist()) & subset_keys_set) == 0, f"Fold {fold_k} MON-SUBSET198K KEY OVERLAP!"

    sample_k = str(tr_keys[0])
    sep = "|" if "|" in sample_k else ("/" if "/" in sample_k else "")
    need_tr = {str(k): i for i, k in enumerate(tr_keys)}
    need_mon = {str(k): i for i, k in enumerate(mon_keys)}
    n_tr, n_mon = len(tr_keys), len(mon_keys)
    tr_sgfs, tr_cols = [""] * n_tr, [""] * n_tr
    mon_sgfs, mon_cols = [""] * n_mon, [""] * n_mon
    matched_tr, matched_mon = 0, 0

    for rk in RANKS:
        csv_path = os.path.join(TRAIN_CSV_DIR, f"train_{rk}.csv")
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                gid = row["game_id"]
                ck = f"{rk}{sep}{gid}" if sep else gid
                ti = need_tr.get(ck)
                if ti is not None and tr_sgfs[ti] == "":
                    tr_sgfs[ti] = row["sgf_content"]
                    tr_cols[ti] = row["color"].strip()
                    assert str(tr_pids[ti]) == row["player_id"], f"PID mismatch tr idx {ti}"
                    matched_tr += 1
                mi = need_mon.get(ck)
                if mi is not None and mon_sgfs[mi] == "":
                    mon_sgfs[mi] = row["sgf_content"]
                    mon_cols[mi] = row["color"].strip()
                    assert str(mon_pids[mi]) == row["player_id"], f"PID mismatch mon idx {mi}"
                    matched_mon += 1

    assert matched_tr == n_tr, f"Fold {fold_k} train CSV match mismatch: {matched_tr}/{n_tr}"
    assert matched_mon == n_mon, f"Fold {fold_k} mon CSV match mismatch: {matched_mon}/{n_mon}"
    return tr_sgfs, tr_cols, tr_y, tr_hd, tr_pids, mon_sgfs, mon_cols, mon_y, mon_hd


def eval_internal_monitor(
    model,
    teacher_tail_blocks,
    head,
    unpacker,
    device: str,
    mon_feats: dict,
    mon_hds_mv: np.ndarray,
    mon_y: np.ndarray,
    n_mon_g: int,
):
    """Evaluate 500 holdout monitor games (x48 moves) using pure fp32 head and 8 prec_scalars."""
    was_training = head.training
    head.eval()
    n_mv = len(mon_feats["tgts"])
    lpt_all = np.empty((n_mv, NR), dtype=np.float32)
    ent_all = np.empty((n_mv, NR), dtype=np.float32)

    inf_bs = 512
    with torch.no_grad():
        for s in range(0, n_mv, inf_bs):
            e = min(s + inf_bs, n_mv)
            bs = e - s
            pb = torch.from_numpy(mon_feats["bits"][s:e]).to(device)
            gb = torch.from_numpy(mon_feats["glob"][s:e].astype(np.float32)).to(device)
            tb = torch.from_numpy(mon_feats["tgts"][s:e]).to(device, dtype=torch.long)
            ib = torch.from_numpy(mon_feats["isb"][s:e].astype(np.float32)).to(device)
            trnb = torch.from_numpy(mon_feats["turns"][s:e].astype(np.float32) / 300.0).to(device)
            hdb = torch.from_numpy(mon_hds_mv[s:e]).to(device)

            x = unpacker.unpack(pb, dtype=torch.float32)
            occ = (x[:, 1] + x[:, 2]).reshape(bs, 361)
            with autocast("cuda", dtype=torch.float16):
                f_stu, out_pol, out_val, out_misc, _, _ = fk.katago_dual_tail_forward(
                    model, teacher_tail_blocks, x, gb, None, unfreeze_from=UNFREEZE_FROM, amp_frozen=True, run_teacher=True
                )
            with autocast("cuda", enabled=False):
                pl_ref, ctx, prec_sc, _ = extract_8_prec_scalars(out_pol, out_val, out_misc, occ, tb, trnb, ib, hdb)
                _, lpt, _, _, ent_r, _, _ = head(f_stu, pl_ref, occ, tb, ctx, prec_sc, use_amp_head=False)
            lpt_all[s:e] = lpt.cpu().numpy()
            ent_all[s:e] = ent_r.cpu().numpy()

    if was_training:
        head.train()

    lpt_4d = lpt_all.reshape(n_mon_g, 2, MON_K_SIDE, NR)
    ent_4d = ent_all.reshape(n_mon_g, 2, MON_K_SIDE, NR)
    lpt_own = lpt_4d[:, 0].astype(np.float64)
    lpt_opp = lpt_4d[:, 1].astype(np.float64)
    ent_own = ent_4d[:, 0].astype(np.float64)

    mon_gen = float(-lpt_own[np.arange(n_mon_g), :, mon_y].mean())
    ym_mv = np.repeat(mon_y, MON_K_SIDE)
    mon_disc = float(F.cross_entropy(torch.from_numpy(lpt_own.reshape(-1, NR)), torch.from_numpy(ym_mv).long()).item())
    mon_lpt_std = float(np.std(lpt_own.mean(axis=(0, 1))))
    mon_ent_std = float(np.std(ent_own.mean(axis=(0, 1))))

    m_own = lpt_own.mean(axis=1)
    m_own -= m_own.mean(axis=1, keepdims=True)
    m_opp = lpt_opp.mean(axis=1)
    m_opp -= m_opp.mean(axis=1, keepdims=True)
    X_mon = np.hstack([m_own, m_opp]).astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros((n_mon_g, NR), dtype=np.float32)
    for tr_i, va_i in skf.split(X_mon, mon_y):
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(X_mon[tr_i]), -6.0, 6.0)
        Zva = np.clip(sc.transform(X_mon[va_i]), -6.0, 6.0)
        oof_p[va_i] = LogisticRegression(C=0.20, max_iter=1000).fit(Ztr, mon_y[tr_i]).predict_proba(Zva).astype(np.float32)
    mon_1g_sc = float(score_arr(pick(oof_p), mon_y).mean())

    return dict(mon_gen=mon_gen, mon_disc=mon_disc, mon_lpt_std=mon_lpt_std, mon_ent_std=mon_ent_std, mon_1g_sc=mon_1g_sc)


def train_single_fold(fold_k: int, tag: str, meta: dict, subset_keys_set: set, unpacker, device: str):
    """Train one superhuman kata1 CondPol fold (160k balanced games x 16 moves, 20k steps)."""
    ckpt_path = os.path.join(PROD_DIR, f"{tag}_kg_fold{fold_k}.pt")
    log_path = os.path.join(PROD_DIR, f"{tag.upper()}_train_fold{fold_k}.txt")
    if os.path.exists(ckpt_path):
        print(f"[Fold {fold_k}] Existing checkpoint found ({ckpt_path}), skipping training.", flush=True)
        return None

    t0 = time.time()
    lines = []

    def log(msg: str):
        print(msg, flush=True)
        lines.append(msg)

    seed = 20261600 + 100 * fold_k
    torch.manual_seed(seed)
    np.random.seed(seed)

    log(f"\n=== {tag.upper()} Training Fold {fold_k} (kata1-b18c384nbt, 160k games x 16 moves, 20k steps, unfreeze={UNFREEZE_FROM}) ===")
    t_s0 = time.time()
    tr_sgfs, tr_cols, tr_y, tr_hd, _, mon_sgfs, mon_cols, mon_y, mon_hd = sample_fold_training_sgfs(
        meta, fold_k, seed, subset_keys_set
    )
    n_mon_g = len(mon_y)
    log(f"  [Fold {fold_k}] Loaded {len(tr_sgfs):,} train + {n_mon_g} monitor zero-overlap SGFs in {time.time() - t_s0:.1f}s")

    t_fe0 = time.time()
    tr_feats = extract_kg_bag16_chunked(tr_sgfs, tr_cols, k_side=BAG_SIZE, seed=seed, chunk_games=5000)
    n_tr_g = len(tr_sgfs)
    del tr_sgfs
    mon_feats = extract_kg_bag16_chunked(mon_sgfs, mon_cols, k_side=MON_K_SIDE, seed=seed + 77, chunk_games=500)
    del mon_sgfs, mon_cols
    assert len(mon_feats["tgts"]) == n_mon_g * 2 * MON_K_SIDE
    assert (mon_feats["gidx"].reshape(n_mon_g, 2, MON_K_SIDE) == np.arange(n_mon_g)[:, None, None]).all()
    mon_hds_mv = np.repeat(mon_hd, 2 * MON_K_SIDE).astype(np.float32)
    log(
        f"  [Fold {fold_k}] Extracted {len(tr_feats['tgts']):,} train pos ({len(tr_feats['tgts']) // BAG_SIZE:,} bags) "
        f"+ {len(mon_feats['tgts']):,} monitor pos in {time.time() - t_fe0:.1f}s"
    )

    opp_y = compute_exact_opp_ranks(tr_y, tr_hd, tr_cols)
    del tr_cols
    bag_y = np.empty(n_tr_g * 2, dtype=np.int64)
    bag_y[0::2] = tr_y
    bag_y[1::2] = opp_y

    bits_bags = tr_feats["bits"].reshape(n_tr_g * 2, BAG_SIZE, fk.BYTEDATA_LEN)
    glob_bags = tr_feats["glob"].reshape(n_tr_g * 2, BAG_SIZE, fk.NUM_GLOBAL_FEATURES)
    tgts_bags = tr_feats["tgts"].reshape(n_tr_g * 2, BAG_SIZE)
    isb_bags = tr_feats["isb"].reshape(n_tr_g * 2, BAG_SIZE)
    turns_bags = tr_feats["turns"].reshape(n_tr_g * 2, BAG_SIZE)
    hd_bags = np.repeat(tr_hd, 2)[:, None].repeat(BAG_SIZE, axis=1)
    del tr_feats

    model, used_swa = load_kata1_model(device)
    n_blocks = len(model.blocks)
    teacher_tail_blocks = copy.deepcopy(
        torch.nn.ModuleList([model.blocks[bi] for bi in range(UNFREEZE_FROM, n_blocks)])
    ).to(device).eval()
    for p in teacher_tail_blocks.parameters():
        p.requires_grad = False

    unfrozen_params, ref_anchors = [], []
    for bi in range(UNFREEZE_FROM, n_blocks):
        for pname, p in model.blocks[bi].named_parameters():
            if not (".norm." in pname or ".normg." in pname or pname.endswith(".gamma") or pname.endswith(".beta")):
                unfrozen_params.append(p)
                ref_anchors.append(p.detach().clone())
    n_unfrozen = sum(p.numel() for p in unfrozen_params)
    assert n_unfrozen > 7_000_000, f"Too few unfrozen params: {n_unfrozen}"

    head = cp.ResidualCondPolHead(
        in_ch=384,
        mid=192,
        n_ctx=3,
        n_prec_scalars=N_PREC_SCALARS,
        nr=NR,
        w_clip=W_CLIP,
        use_ctx=USE_CTX,
        allow_pass_delta=ALLOW_PASS_DELTA,
    ).to(device)
    log(
        f"  [Fold {fold_k}] used_swa={used_swa} | Unfrozen params: {n_unfrozen:,} (blocks {UNFREEZE_FROM}..{n_blocks - 1}) "
        f"| Head (n_prec={N_PREC_SCALARS}, w_clip={W_CLIP}) params: {sum(p.numel() for p in head.parameters()):,}"
    )

    n_bags_tot = n_tr_g * 2
    steps_per_ep = n_bags_tot // BATCH_BAGS  # 20000
    total_steps = int(round(EPOCHS * steps_per_ep))
    joint_steps = max(total_steps - WARMUP_STEPS, 1)
    log(
        f"  [Fold {fold_k}] Schedule: total={total_steps} steps (Warmup={WARMUP_STEPS} @ {LR_HEAD_WARMUP}, "
        f"Joint={joint_steps} @ bb={LR_BACKBONE}/hd={LR_HEAD_JOINT}, loss=(1.0,{W_DISC},{W_BAG_UNW},{W_BAG_W}), L2={L2_COEF})"
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Step-0 invariant check + 4-batch (512 pos) mixed-rank init_gen_ref calibration
    head.eval()
    init_gen_losses = []
    step0_diff, w0_diff = 0.0, 0.0
    rng_init = np.random.default_rng(seed + 1)
    init_perm = rng_init.permutation(n_bags_tot)
    with torch.no_grad():
        for b_k in range(4):
            idx0 = init_perm[b_k * BATCH_BAGS : (b_k + 1) * BATCH_BAGS]
            pb0 = torch.from_numpy(bits_bags[idx0].reshape(BATCH_POS, fk.BYTEDATA_LEN)).to(device)
            gb0 = torch.from_numpy(glob_bags[idx0].reshape(BATCH_POS, fk.NUM_GLOBAL_FEATURES)).to(device=device, dtype=torch.float32)
            tb0 = torch.from_numpy(tgts_bags[idx0].reshape(BATCH_POS)).to(device, dtype=torch.long)
            ib0 = torch.from_numpy(isb_bags[idx0].reshape(BATCH_POS).astype(np.float32)).to(device)
            trnb0 = torch.from_numpy(turns_bags[idx0].reshape(BATCH_POS).astype(np.float32) / 300.0).to(device)
            hdb0 = torch.from_numpy(hd_bags[idx0].reshape(BATCH_POS).astype(np.float32)).to(device)
            yb0 = torch.from_numpy(bag_y[idx0]).to(device, dtype=torch.long)
            ym0 = yb0.repeat_interleave(BAG_SIZE)

            x0 = unpacker.unpack(pb0, dtype=torch.float32)
            occ0 = (x0[:, 1] + x0[:, 2]).reshape(BATCH_POS, 361)
            with autocast("cuda", dtype=torch.float16):
                f0, p0, v0, m0, _, _ = fk.katago_dual_tail_forward(
                    model, teacher_tail_blocks, x0, gb0, None, unfreeze_from=UNFREEZE_FROM, amp_frozen=True, run_teacher=True
                )
            with autocast("cuda", enabled=False):
                pl0, ctx0, ps0, _ = extract_8_prec_scalars(p0, v0, m0, occ0, tb0, trnb0, ib0, hdb0)
                lg0, lpt0, _, _, _, wm0, _ = head(f0, pl0, occ0, tb0, ctx0, ps0, use_amp_head=False)
            if b_k == 0:
                step0_diff = float((lg0 - pl0.unsqueeze(1)).abs().max().item())
                w0_diff = float((wm0 - 1.0).abs().max().item())
            init_gen_losses.append(float(-lpt0.gather(1, ym0.unsqueeze(1)).mean().item()))

    init_gen_ref = float(np.mean(init_gen_losses))
    gen_bound = min(init_gen_ref + 0.15, 4.50)
    log(
        f"  [Fold {fold_k}] Step-0 check: max|lg - pl_ref|={step0_diff:.2e}, max|w_m - 1|={w0_diff:.2e} | "
        f"mixed-rank init_gen_ref={init_gen_ref:.4f} -> Warmup gen_bound={gen_bound:.4f}"
    )
    assert step0_diff <= 1e-6 and w0_diff <= 1e-6, f"Step-0 invariant failed: {step0_diff}, {w0_diff}"

    opt_warm = torch.optim.AdamW(head.parameters(), lr=LR_HEAD_WARMUP, weight_decay=1e-4)
    sched_warm = torch.optim.lr_scheduler.LambdaLR(opt_warm, lr_lambda=lambda s: min(1.0, 0.1 + 0.9 * (s + 1) / 150.0))
    opt_joint, sched_joint = None, None
    scaler = GradScaler("cuda")
    rng = np.random.default_rng(seed + 1)

    head.train()
    perm = rng.permutation(n_bags_tot)
    ptr = 0
    t_tr0 = time.time()
    t_joint0 = None
    stats_buf = {k: 0.0 for k in ("loss", "gen", "disc", "bag_unw", "bag_w", "bag_unw_acc", "bag_w_acc", "w_std")}
    done_c = 0
    warm_hist, mon_hist = [], []
    best_mon_sc, best_step, best_mon_gen = -1.0, 0, float("nan")
    best_blocks_sd, best_head_sd = None, None

    for step in range(1, total_steps + 1):
        is_joint = step > WARMUP_STEPS
        if step == WARMUP_STEPS + 1:
            t_joint0 = time.time()
            for p in unfrozen_params:
                p.requires_grad = True
            opt_joint = torch.optim.AdamW([
                {"params": unfrozen_params, "lr": LR_BACKBONE, "weight_decay": 1e-4},
                {"params": head.parameters(), "lr": LR_HEAD_JOINT, "weight_decay": 1e-4},
            ])
            sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=joint_steps, eta_min=1e-6)
            log(f"  >>> [Fold {fold_k}] Unfroze kata1 blocks {UNFREEZE_FROM}..{n_blocks - 1} at step {step}")

        if ptr + BATCH_BAGS > n_bags_tot:
            perm = rng.permutation(n_bags_tot)
            ptr = 0
        b_idx = perm[ptr : ptr + BATCH_BAGS]
        ptr += BATCH_BAGS

        pb = torch.from_numpy(bits_bags[b_idx].reshape(BATCH_POS, fk.BYTEDATA_LEN)).to(device, non_blocking=True)
        gb = torch.from_numpy(glob_bags[b_idx].reshape(BATCH_POS, fk.NUM_GLOBAL_FEATURES)).to(device=device, dtype=torch.float32, non_blocking=True)
        tb = torch.from_numpy(tgts_bags[b_idx].reshape(BATCH_POS)).to(device, non_blocking=True)
        ib = torch.from_numpy(isb_bags[b_idx].reshape(BATCH_POS).astype(np.float32)).to(device, non_blocking=True)
        trnb = torch.from_numpy(turns_bags[b_idx].reshape(BATCH_POS).astype(np.float32) / 300.0).to(device, non_blocking=True)
        hdb = torch.from_numpy(hd_bags[b_idx].reshape(BATCH_POS).astype(np.float32)).to(device, non_blocking=True)
        yb = torch.from_numpy(bag_y[b_idx]).to(device, dtype=torch.long, non_blocking=True)
        ym = yb.repeat_interleave(BAG_SIZE)

        x = unpacker.unpack(pb, dtype=torch.float32)
        syms = torch.randint(0, 8, (BATCH_POS,), device=device)
        x, tb = unpacker.apply_d4_per_sample(x, tb, syms)
        occ = (x[:, 1] + x[:, 2]).reshape(BATCH_POS, 361)

        opt_cur = opt_joint if is_joint else opt_warm
        opt_cur.zero_grad(set_to_none=True)

        with autocast("cuda", dtype=torch.float16):
            f_stu, out_policy, out_value, out_misc, _, _ = fk.katago_dual_tail_forward(
                model, teacher_tail_blocks, x, gb, None, unfreeze_from=UNFREEZE_FROM, amp_frozen=True, run_teacher=is_joint
            )

        with autocast("cuda", enabled=False):
            pl_ref, ctx, prec_sc, _ = extract_8_prec_scalars(out_policy, out_value, out_misc, occ, tb, trnb, ib, hdb)
            _, lpt, _, _, _, _, a_m = head(f_stu, pl_ref, occ, tb, ctx, prec_sc, use_amp_head=False)
            loss, info = cp.condpol_bag_loss(
                lpt,
                a_m,
                head,
                ym,
                yb,
                bag_size=BAG_SIZE,
                unfrozen_params=(unfrozen_params if is_joint else None),
                ref_anchors=(ref_anchors if is_joint else None),
                l2_coef=L2_COEF,
                w_disc=W_DISC,
                w_bag_unw=W_BAG_UNW,
                w_bag_w=W_BAG_W,
            )

        loss_val = float(loss.item())
        assert math.isfinite(loss_val), f"Fold {fold_k} non-finite loss at step {step}: {loss_val}"

        scaler.scale(loss).backward()
        scaler.unscale_(opt_cur)
        params_clip = (unfrozen_params + list(head.parameters())) if is_joint else list(head.parameters())
        torch.nn.utils.clip_grad_norm_(params_clip, 5.0)
        scaler.step(opt_cur)
        scaler.update()
        if sched_joint is not None:
            sched_joint.step()
        else:
            sched_warm.step()

        stats_buf["loss"] += loss_val
        for k_s in ("gen", "disc", "bag_unw", "bag_w", "bag_unw_acc", "bag_w_acc", "w_std"):
            stats_buf[k_s] += info[k_s]
        done_c += 1
        if not is_joint:
            warm_hist.append(info)

        if step == 1 or step % 500 == 0 or step == WARMUP_STEPS or step == total_steps:
            el = time.time() - t_tr0
            pos_s = (step * BATCH_POS) / max(el, 1e-6)
            j_s_str = ""
            if is_joint and t_joint0 is not None:
                j_pos_s = ((step - WARMUP_STEPS) * BATCH_POS) / max(time.time() - t_joint0, 1e-6)
                j_s_str = f" (joint={j_pos_s:,.0f})"
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
            d_inv = 1.0 / done_c
            log(
                f"  [F{fold_k} step {step:5d}/{total_steps}] loss={stats_buf['loss'] * d_inv:.4f} "
                f"(gen={stats_buf['gen'] * d_inv:.3f} disc={stats_buf['disc'] * d_inv:.4f} "
                f"bag_u={stats_buf['bag_unw'] * d_inv:.3f} bag_w={stats_buf['bag_w'] * d_inv:.3f} "
                f"w_std={stats_buf['w_std'] * d_inv:.3f}) "
                f"acc_u={stats_buf['bag_unw_acc'] * d_inv:.3f} acc_w={stats_buf['bag_w_acc'] * d_inv:.3f} | "
                f"{pos_s:,.0f}{j_s_str} pos/s | VRAM={vram_gb:.2f}GB | {el / 60:.1f}m"
            )
            stats_buf = {k_s: 0.0 for k_s in stats_buf}
            done_c = 0
            write_text_atomic(log_path, "\n".join(lines) + "\n")
            assert vram_gb < 6.50, f"Peak VRAM exceeded 6.50 GB hard limit: {vram_gb:.2f} GB"

        if step == WARMUP_STEPS:
            tail_w = warm_hist[-250:]
            w_disc = float(np.mean([z["disc"] for z in tail_w]))
            w_bagu = float(np.mean([z["bag_unw"] for z in tail_w]))
            w_accu = float(np.mean([z["bag_unw_acc"] for z in tail_w]))
            w_gen = float(np.mean([z["gen"] for z in tail_w]))
            log(
                f"  [F{fold_k} Warmup Gate @ step {step}] disc={w_disc:.4f} (<2.3005), bag_u={w_bagu:.4f} (<2.285), "
                f"acc_u={w_accu:.4f} (>0.125), gen={w_gen:.4f} (<{gen_bound:.4f}, init_gen_ref={init_gen_ref:.4f})"
            )
            write_text_atomic(log_path, "\n".join(lines) + "\n")
            if not (w_disc < 2.3005 and w_bagu < 2.285 and w_accu > 0.125 and w_gen < gen_bound):
                raise AssertionError(
                    f"Fold {fold_k} Warmup Gate failed: disc={w_disc:.4f}, bag_u={w_bagu:.4f}, acc_u={w_accu:.4f}, gen={w_gen:.4f}"
                )

        if step % MON_EVERY == 0 or step == total_steps:
            m = eval_internal_monitor(
                model, teacher_tail_blocks, head, unpacker, device, mon_feats, mon_hds_mv, mon_y, n_mon_g
            )
            log(
                f"  [F{fold_k} MON @ step {step:5d}] 1g_sc={m['mon_1g_sc']:.4f} | gen={m['mon_gen']:.4f} "
                f"| disc={m['mon_disc']:.4f} | lpt_std={m['mon_lpt_std']:.4f} | ent_std={m['mon_ent_std']:.4f}"
            )
            mon_hist.append({"step": step, **m})
            if m["mon_1g_sc"] > best_mon_sc:
                best_mon_sc = m["mon_1g_sc"]
                best_step = step
                best_mon_gen = m["mon_gen"]
                best_blocks_sd = {
                    str(bi): {pk: pv.detach().cpu().clone() for pk, pv in model.blocks[bi].state_dict().items()}
                    for bi in range(UNFREEZE_FROM, n_blocks)
                }
                best_head_sd = {pk: pv.detach().cpu().clone() for pk, pv in head.state_dict().items()}
            write_text_atomic(log_path, "\n".join(lines) + "\n")

    assert best_blocks_sd is not None and best_head_sd is not None, f"Fold {fold_k} never recorded monitor checkpoint!"
    save_torch_atomic(
        {
            "blocks_tail": best_blocks_sd,
            "head": best_head_sd,
            "fold": fold_k,
            "unfreeze_from": UNFREEZE_FROM,
            "n_prec_scalars": N_PREC_SCALARS,
            "w_clip": W_CLIP,
            "use_ctx": USE_CTX,
            "allow_pass_delta": ALLOW_PASS_DELTA,
            "used_swa": used_swa,
            "init_gen_ref": init_gen_ref,
            "steps": total_steps,
            "best_step": best_step,
            "best_mon_1g_sc": best_mon_sc,
            "best_mon_gen": best_mon_gen,
            "mon_hist": mon_hist,
        },
        ckpt_path,
    )
    peak_vram = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
    log(
        f"  [Fold {fold_k}] Monitor trajectory: best_step={best_step} (1g_sc={best_mon_sc:.4f}, gen={best_mon_gen:.4f}) "
        f"| steps={[z['step'] for z in mon_hist]} | mon_gen={[round(z['mon_gen'], 4) for z in mon_hist]} "
        f"| mon_1g_sc={[round(z['mon_1g_sc'], 4) for z in mon_hist]}"
    )
    log(
        f"  [Fold {fold_k}] Saved BEST checkpoint (step={best_step}) -> {ckpt_path} "
        f"in {(time.time() - t0) / 60:.2f}m (peak_vram={peak_vram:.2f}GB)"
    )
    write_text_atomic(log_path, "\n".join(lines) + "\n")

    del model, teacher_tail_blocks, head, unfrozen_params, ref_anchors, best_blocks_sd, best_head_sd
    del bits_bags, glob_bags, tgts_bags, isb_bags, turns_bags, hd_bags, mon_feats, mon_hds_mv
    torch.cuda.empty_cache()
    return peak_vram


def _pool_query_1g(pg_probs: np.ndarray, val_split: dict) -> np.ndarray:
    """Pool 1-game probability predictions into query-level LR/HGB feature vectors."""
    q_flat = val_split["val_q_flat"]
    q_off = val_split["val_q_off"]
    q_n = val_split["val_q_n"]
    n_q = len(q_off) - 1
    hd = val_split["val_hd"].astype(np.float32)
    isb = val_split["val_isb"].astype(np.float32)
    hdsgn = (2.0 * isb - 1.0) * hd
    ar = np.arange(NR, dtype=np.float32)[None, :]

    lp = np.log(np.clip(pg_probs, 1e-6, 1.0))
    lp -= lp.mean(1, keepdims=True)
    ex = (pg_probs * ar).sum(1)
    rows = []
    for qi in range(n_q):
        gs = q_flat[q_off[qi] : q_off[qi + 1]]
        nv = int(q_n[qi])
        sq = math.sqrt(nv)
        lgs, exs = lp[gs], ex[gs]
        mu_ex = float(exs.mean())
        q25, q75 = np.percentile(exs, [25, 75])
        trim = float((exs.sum() - exs.min() - exs.max()) / max(nv - 2, 1)) if nv >= 5 else mu_ex
        oh = [1.0 if nv == kk else 0.0 for kk in (5, 10, 15, 20)]
        rows.append(
            np.concatenate([
                lgs.mean(0) * sq,
                lgs.mean(0),
                lgs.std(0),
                np.array([mu_ex, float(exs.std()), float(q25), float(q75), trim, float(hd[gs].mean()), float(isb[gs].mean()), float(hdsgn[gs].mean()), math.log(nv)] + oh, dtype=np.float32),
            ])
        )
    return np.stack(rows, axis=0).astype(np.float32)


def _rawsum_query_b600(b600_val: dict, val_split: dict) -> np.ndarray:
    """Bayesian query pooling by summing raw move log-probs across constituent games."""
    slp = b600_val["sums_lpt"].astype(np.float64)    # (2, R, N, 10)
    cnt = b600_val["cnts"].astype(np.float64)        # (2, R, N)
    swp = b600_val["sums_wlpt"].astype(np.float64)
    wcn = b600_val["wcnts"].astype(np.float64)
    q_flat = val_split["val_q_flat"]
    q_off = val_split["val_q_off"]
    q_n = val_split["val_q_n"]
    n_q = len(q_off) - 1
    hd = val_split["val_hd"].astype(np.float32)
    isb = val_split["val_isb"].astype(np.float32)
    hdsgn = (2.0 * isb - 1.0) * hd
    kg2 = b600_val["kg2_stats"].astype(np.float32)

    rows = []
    for qi in range(n_q):
        gs = q_flat[q_off[qi] : q_off[qi + 1]]
        nv = int(q_n[qi])
        sq = math.sqrt(nv)
        q_slp, q_cnt = slp[:, :, gs].sum(2), cnt[:, :, gs].sum(2)
        lp_u = np.where((q_cnt > 0)[..., None], q_slp / np.maximum(q_cnt, 1.0)[..., None], 0.0)
        lp_u -= lp_u.mean(-1, keepdims=True)
        q_swp, q_wcn = swp[:, :, gs].sum(2), wcn[:, :, gs].sum(2)
        lp_w = np.where((q_wcn > 0)[..., None], q_swp / np.maximum(q_wcn, 1.0)[..., None], 0.0)
        lp_w -= lp_w.mean(-1, keepdims=True)
        oh = [1.0 if nv == kk else 0.0 for kk in (5, 10, 15, 20)]
        meta = np.array([float(hd[gs].mean()), float(isb[gs].mean()), float(hdsgn[gs].mean()), math.log(nv)] + oh, dtype=np.float32)
        rows.append(
            np.concatenate([
                lp_u.reshape(-1),
                lp_w.reshape(-1),
                lp_u[:, 0].reshape(-1) * sq,
                lp_u[:, 4].reshape(-1) * sq,
                lp_w[:, 0].reshape(-1) * sq,
                kg2[gs].mean(0),
                meta,
            ]).astype(np.float32)
        )
    return np.stack(rows, axis=0).astype(np.float32)


def _corr_pair(P_a: np.ndarray, P_b: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ar = np.arange(NR, dtype=np.float64)[None, :]
    ea = (P_a.astype(np.float64) * ar).sum(1)
    eb = (P_b.astype(np.float64) * ar).sum(1)
    r_all = float(np.corrcoef(ea, eb)[0, 1])
    a4d = (y >= 3) & (y <= 7)
    r_a4d = float(np.corrcoef(ea[a4d], eb[a4d])[0, 1])
    return r_all, r_a4d


def _extract_r0_fthall_1g(r0: dict, val_y: np.ndarray, ifold: np.ndarray, val_hd: np.ndarray, val_isb: np.ndarray):
    fs = r0["fth_sums"].astype(np.float32)
    fc = r0["fth_cnts"].astype(np.float32)
    n_g = len(val_y)
    if fs.shape[1] == 4 and fs.shape[2] == 2:
        fs = fs.transpose(0, 2, 1, 3)  # -> (N, 2, 4, 10)
        fc = fc.transpose(0, 2, 1)
    lp, ok = _norm_sums_cnts(fs, fc)
    X_fth = np.hstack([lp.reshape(n_g, -1), ok.astype(np.float32).reshape(n_g, -1), np.stack([val_hd, val_isb], axis=1).astype(np.float32)])
    _, P_fth = eval_pergame_cv(X_fth, val_y, ifold, use_hgb=False, c_lr=0.20, seed=42)
    return P_fth


def run_fold0_validation_gate(tag: str, unpacker, device: str):
    """Evaluate Fold 0 checkpoint on strict val_split (N=3,148) with 8-regime + kg2_stats + full ablation shootout."""
    ckpt0_path = os.path.join(PROD_DIR, f"{tag}_kg_fold0.pt")
    val_out_path = os.path.join(PROD_DIR, f"{tag}_fold0_val_check.npz")
    rep_path = os.path.join(PROD_DIR, f"{tag.upper()}_fold0_report.txt")
    assert os.path.exists(ckpt0_path), f"Missing {ckpt0_path}"

    t0 = time.time()
    lines = []

    def log(msg: str):
        print(msg, flush=True)
        lines.append(msg)

    log(f"=== {tag.upper()} Fold-0 Validation Gate & Superhuman KataGo Ablation (N=3,148 strict val_split) ===")

    val_sgf = load_npz(VAL_SGFS_NPZ)
    val_spl = load_npz(VAL_SPLIT_NPZ)
    b510_val = load_npz(B510_F0_VAL_NPZ)
    val_keys = np.array([str(x) for x in val_sgf["key"]])
    assert np.array_equal(val_keys, np.array([str(x) for x in val_spl["val_keys"]])), "val_sgfs vs val_split keys mismatch!"
    assert np.array_equal(val_keys, np.array([str(x) for x in b510_val["key"]])), "val_sgfs vs b510_fold0_val_check keys mismatch!"

    val_y = val_sgf["y"].astype(np.int64)
    val_hd = val_sgf["hd"].astype(np.float32)
    val_isb = val_spl["val_isb"].astype(np.float32)
    val_z30_idx = val_sgf["val_z30_idx"].astype(np.int64)
    ifold = val_sgf["inner_fold"].astype(np.int64)
    n_games = len(val_y)

    # Zero-leakage player check against 1M meta fold 0
    meta = load_npz(META_1M_PATH)
    fold_1m = meta["fold_1m"].astype(np.int64)
    pid_1m = np.array([str(x) for x in meta["pid_1m"]])
    val_pids_set = set(str(x) for x in val_sgf["pid"])
    f0_train_pids = set(pid_1m[fold_1m != 0].tolist())
    assert len(val_pids_set & f0_train_pids) == 0, "LEAKAGE: val_split players overlap fold!=0 train pool!"
    del meta, fold_1m, pid_1m

    if os.path.exists(val_out_path):
        b600_val = load_npz(val_out_path)
        assert np.array_equal(val_keys, np.array([str(x) for x in b600_val["key"]])), "Cached b600 val keys mismatch!"
        log(f"Loaded cached {val_out_path} cleanly.")
        infer_tps, inf_vram = float(b600_val.get("infer_tps", 0.0)), float(b600_val.get("infer_vram", 0.0))
        best_step_ck = int(b600_val.get("best_step", 0))
    else:
        t_fe0 = time.time()
        val_sgfs = val_sgf["sgf"].tolist()
        val_cols = val_sgf["color"].tolist()
        val_res = fk.featurize_games_fast(val_sgfs, val_cols, mode=fk.MODE_APPROX_14_19, num_threads=12)
        n_mv = len(val_res["tgts"])
        emit_off = val_res["game_off"]
        log(f"Extracted ALL-moves val features: {n_mv:,} pos across {n_games:,} games in {time.time() - t_fe0:.2f}s")

        with open(ckpt0_path, "rb") as f:
            ck = torch.load(f, map_location=device, weights_only=False)
        model, used_swa = load_kata1_model(device)
        n_blocks = len(model.blocks)
        uf = int(ck.get("unfreeze_from", UNFREEZE_FROM))
        teacher_tail = copy.deepcopy(torch.nn.ModuleList([model.blocks[bi] for bi in range(uf, n_blocks)])).to(device).eval()
        for p in teacher_tail.parameters():
            p.requires_grad = False
        for bi in range(uf, n_blocks):
            model.blocks[bi].load_state_dict(ck["blocks_tail"][str(bi)])

        head = cp.ResidualCondPolHead(
            in_ch=384,
            mid=192,
            n_ctx=3,
            n_prec_scalars=int(ck.get("n_prec_scalars", N_PREC_SCALARS)),
            nr=NR,
            w_clip=float(ck.get("w_clip", W_CLIP)),
            use_ctx=bool(ck.get("use_ctx", USE_CTX)),
            allow_pass_delta=bool(ck.get("allow_pass_delta", ALLOW_PASS_DELTA)),
        ).to(device).eval()
        head.load_state_dict(ck["head"])

        lpt_m = np.empty((n_mv, NR), dtype=np.float32)
        gap_m = np.empty((n_mv, NR), dtype=np.float32)
        top1_m = np.empty((n_mv, NR), dtype=np.float32)
        ent_m = np.empty((n_mv, NR), dtype=np.float32)
        wm_m = np.empty(n_mv, dtype=np.float32)
        ai_plp_m = np.empty(n_mv, dtype=np.float32)
        ai_gap_m = np.empty(n_mv, dtype=np.float32)
        ai_top1_m = np.empty(n_mv, dtype=np.float32)
        ai_ent_m = np.empty(n_mv, dtype=np.float32)
        ai_t2d_m = np.empty(n_mv, dtype=np.float32)
        wr_m = np.empty(n_mv, dtype=np.float32)
        sl_m = np.empty(n_mv, dtype=np.float32)

        hds_per_move = val_res["game_hds"][val_res["gidx"]].astype(np.float32)
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cd = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        inf_bs = 512
        t_gpu0 = time.time()
        with torch.no_grad():
            for s in range(0, n_mv, inf_bs):
                e = min(s + inf_bs, n_mv)
                bs = e - s
                pb = torch.from_numpy(val_res["bits"][s:e]).to(device)
                gb = torch.from_numpy(val_res["glob"][s:e].astype(np.float32)).to(device)
                tb = torch.from_numpy(val_res["tgts"][s:e]).to(device, dtype=torch.long)
                ib = torch.from_numpy(val_res["isb"][s:e].astype(np.float32)).to(device)
                trnb = torch.from_numpy(val_res["turns"][s:e].astype(np.float32) / 300.0).to(device)
                hdb = torch.from_numpy(hds_per_move[s:e]).to(device)

                x = unpacker.unpack(pb, dtype=torch.float32)
                occ = (x[:, 1] + x[:, 2]).reshape(bs, 361)
                with autocast("cuda", dtype=torch.float16):
                    f_stu, out_pol, out_val, out_misc, _, _ = fk.katago_dual_tail_forward(
                        model, teacher_tail, x, gb, None, unfreeze_from=uf, amp_frozen=True, run_teacher=True
                    )
                with autocast("cuda", enabled=False):
                    pl_ref, ctx, prec_sc, ai_sc = extract_8_prec_scalars(out_pol, out_val, out_misc, occ, tb, trnb, ib, hdb)
                    _, lpt, gap_r, top1_r, ent_r, w_m, _ = head(f_stu, pl_ref, occ, tb, ctx, prec_sc, use_amp_head=False)

                lpt_m[s:e] = lpt.cpu().numpy()
                gap_m[s:e] = gap_r.cpu().numpy()
                top1_m[s:e] = top1_r.cpu().numpy()
                ent_m[s:e] = ent_r.cpu().numpy()
                wm_m[s:e] = w_m.cpu().numpy()
                b_plp, b_pgp, b_t1, b_ent, b_t2d, wr_t, sl_t = ai_sc
                ai_plp_m[s:e] = b_plp.cpu().numpy()
                ai_gap_m[s:e] = b_pgp.cpu().numpy()
                ai_top1_m[s:e] = b_t1.cpu().numpy()
                ai_ent_m[s:e] = b_ent.cpu().numpy()
                ai_t2d_m[s:e] = b_t2d.cpu().numpy()
                wr_m[s:e] = wr_t.cpu().numpy()
                sl_m[s:e] = sl_t.cpu().numpy()

        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cd

        inf_el = time.time() - t_gpu0
        infer_tps = n_mv / max(inf_el, 1e-6)
        inf_vram = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
        best_step_ck = int(ck.get("best_step", 0))
        log(f"Fold-0 Val GPU inference: {n_mv:,} pos in {inf_el:.1f}s ({infer_tps:,.1f} pos/s) | Peak VRAM={inf_vram:.2f} GB | best_step={best_step_ck}")

        b600_val = aggregate_b600_game_moves(
            n_games, emit_off, val_res, lpt_m, gap_m, top1_m, ent_m, wm_m,
            ai_plp_m, ai_gap_m, ai_top1_m, ai_ent_m, ai_t2d_m, wr_m, sl_m,
        )
        assert all(np.isfinite(b600_val[k]).all() for k in ("sums_lpt", "sums_wlpt", "sums_gap", "sums_top1", "sums_ent", "kg2_stats"))
        b600_val.update(
            y=val_y,
            key=val_sgf["key"],
            inner_fold=ifold,
            val_z30_idx=val_z30_idx,
            infer_tps=np.float32(infer_tps),
            infer_vram=np.float32(inf_vram),
            best_step=np.int64(best_step_ck),
        )
        save_npz_atomic(val_out_path, **b600_val)
        del model, teacher_tail, head, lpt_m, gap_m, top1_m, ent_m, wm_m, ai_plp_m, ai_gap_m, ai_top1_m, ai_ent_m, ai_t2d_m, wr_m, sl_m
        torch.cuda.empty_cache()

    # Val Health diagnostics (regime 0 == ALL moves)
    g_idx = np.arange(n_games)
    lpt_own = b600_val["sums_lpt"][0, 0].astype(np.float64)
    lpt_opp = b600_val["sums_lpt"][1, 0].astype(np.float64)
    top1_own = b600_val["sums_top1"][0, 0].astype(np.float64)
    ent_own = b600_val["sums_ent"][0, 0].astype(np.float64)
    tot_own = float(b600_val["cnts"][0, 0].sum())
    tot_opp = float(b600_val["cnts"][1, 0].sum())
    val_gen_own = -float(lpt_own[g_idx, val_y].sum()) / max(tot_own, 1.0)
    val_gen_opp = -float(lpt_opp[g_idx, val_y].sum()) / max(tot_opp, 1.0)
    std_lpt = float(np.std(lpt_own.sum(axis=0) / max(tot_own, 1.0)))
    std_ent = float(np.std(ent_own.sum(axis=0) / max(tot_own, 1.0)))
    avg_top1 = float((top1_own.sum(axis=0) / max(tot_own, 1.0)).mean())
    log(
        f"Val Health: best_step={best_step_ck} | val_gen_own={val_gen_own:.5f}, val_gen_opp={val_gen_opp:.5f} "
        f"| std(mean_lpt)={std_lpt:.5f}, std(mean_ent)={std_ent:.5f}, avg_top1={avg_top1:.5f} "
        f"| diag_dwr={float(b600_val['diag_dwr_mean']):.5f}, diag_dsl={float(b600_val['diag_dsl_mean']):.3f}"
    )
    reg_cnts = {REGIME_NAMES[i]: round(float(b600_val["cnts"][0, i].mean()), 1) for i in range(N_REGIMES)}
    log(f"8-Regime mean own moves/game: {reg_cnts}")

    # ---- TABLE 1: 1-GAME HD<=1 VALIDATION SHOOTOUT ----
    XA0, _ = build_features_from_agg(
        b510_val["sums_lpt"], b510_val["cnts"], b510_val["sums_wlpt"], b510_val["wcnts"],
        val_hd, val_isb, use_regimes=4,
    )
    XA1, _ = build_features_from_agg(
        b510_val["sums_lpt"], b510_val["cnts"], b510_val["sums_wlpt"], b510_val["wcnts"],
        val_hd, val_isb, use_regimes=4,
        sums_gap=b510_val["sums_gap"], sums_top1=b510_val["sums_top1"], sums_ent=b510_val["sums_ent"],
        uncollapsed_regimes=(0,),
    )
    XB1, X_b0_u88 = build_features_from_agg(
        b600_val["sums_lpt"], b600_val["cnts"], b600_val["sums_wlpt"], b600_val["wcnts"],
        val_hd, val_isb, use_regimes=4,
    )
    XB2, _ = build_features_from_agg(
        b600_val["sums_lpt"], b600_val["cnts"], b600_val["sums_wlpt"], b600_val["wcnts"],
        val_hd, val_isb, use_regimes=8,
    )
    XB3, _ = build_features_from_agg(
        b600_val["sums_lpt"], b600_val["cnts"], b600_val["sums_wlpt"], b600_val["wcnts"],
        val_hd, val_isb, use_regimes=8,
        sums_gap=b600_val["sums_gap"], sums_top1=b600_val["sums_top1"], sums_ent=b600_val["sums_ent"],
        uncollapsed_regimes=(0, 4),
    )
    XB4, _ = build_features_from_agg(
        b600_val["sums_lpt"], b600_val["cnts"], b600_val["sums_wlpt"], b600_val["wcnts"],
        val_hd, val_isb, use_regimes=8, kg2_stats=b600_val["kg2_stats"],
    )
    XB5, _ = build_features_from_agg(
        b600_val["sums_lpt"], b600_val["cnts"], b600_val["sums_wlpt"], b600_val["wcnts"],
        val_hd, val_isb, use_regimes=8,
        sums_gap=b600_val["sums_gap"], sums_top1=b600_val["sums_top1"], sums_ent=b600_val["sums_ent"],
        uncollapsed_regimes=(0, 4), kg2_stats=b600_val["kg2_stats"],
    )

    pg521 = load_npz(B521_PG_NPZ)
    P_c0_lr = softmax_lp(pg521["lr_jnt_oof"][val_z30_idx].astype(np.float32))
    P_c0_cb = softmax_lp(pg521["cb_jnt_oof"][val_z30_idx].astype(np.float32))
    P_c0_mix = (0.5 * P_c0_lr + 0.5 * P_c0_cb).astype(np.float32)
    del pg521

    r0 = load_npz(R0_BASE_NPZ)
    P_r0_fth = _extract_r0_fthall_1g(r0, val_y, ifold, val_hd, val_isb)
    del r0

    rows_1g = []
    probs_1g = {}
    for code, name, Xm, uhgb, clr in (
        ("A0", "B510_F0_core203", XA0, True, 0.12),
        ("A1", "B510_F0_core203+gap10", XA1, True, 0.12),
        ("B0", "B600_F0_4s_lpt88_LR", X_b0_u88, False, 0.20),
        ("B1", "B600_F0_4s_core203", XB1, True, 0.12),
        ("B2", "B600_F0_8reg_core403", XB2, True, 0.12),
        ("B3", "B600_F0_8reg+gap10", XB3, True, 0.12),
        ("B4", "B600_F0_8reg+kg2_48", XB4, True, 0.12),
        ("B5", "B600_F0_FULL_all", XB5, True, 0.10),
    ):
        met, P_oof = eval_pergame_cv(Xm, val_y, ifold, use_hgb=uhgb, c_lr=clr, seed=42)
        rows_1g.append((code, name, Xm.shape[1], met))
        probs_1g[code] = P_oof

    for code, name, P_ext in (
        ("C0L", "B521_F0_lr_jnt", P_c0_lr),
        ("C0C", "B521_F0_cb_jnt", P_c0_cb),
        ("C0M", "B521_F0_50lr_50cb", P_c0_mix),
        ("R0", "R0_fthall_1g", P_r0_fth),
    ):
        rows_1g.append((code, name, 0, metrics_1g(P_ext, val_y)))
        probs_1g[code] = P_ext

    log("\n===============================================================================")
    log("TABLE 1: 1-GAME HD<=1 VALIDATION SHOOTOUT (N=3,148 games, strict player CV)")
    log("===============================================================================")
    log("Code | Model                   | Dims | Overall |  A..4D |    Acc |  Off-1 |    NLL")
    log("-" * 82)
    for code, name, dims, m in rows_1g:
        log(f"{code:4s} | {name:23s} | {dims:4d} |  {m['sc']:.4f} | {m['a4d']:.4f} | {m['acc']:.4f} | {m['off1']:.4f} | {m['nll']:.4f}")

    # Strict inner-CV 1-game convex logit blends
    log("\n===============================================================================")
    log("TABLE 1B: 1-GAME STRICT INNER-CV CONVEX LOGIT BLENDS (alpha & T fit per fold)")
    log("===============================================================================")
    log("Blend                                    | Overall |  A..4D |    Acc |    NLL | Weights")
    log("-" * 92)
    blends_1g = {}
    for bname, p_pair in (
        ("B510_F0(A0) + B600_F0(B5)", [probs_1g["A0"], probs_1g["B5"]]),
        ("B521_F0(lr) + B510_F0(A1) [ctrl]", [probs_1g["C0L"], probs_1g["A1"]]),
        ("B521_F0(lr) + B600_F0(B5) [KEY]", [probs_1g["C0L"], probs_1g["B5"]]),
        ("B521_F0(mix)+ B600_F0(B5)", [probs_1g["C0M"], probs_1g["B5"]]),
    ):
        P_bl, w_bl, tau_bl = blend_convex_exact_cv(p_pair, val_y, ifold)
        mb = metrics_1g(P_bl, val_y)
        blends_1g[bname] = (mb, w_bl, tau_bl)
        w_s = "/".join(f"{w:.3f}" for w in w_bl) + f" (T={tau_bl:.2f})"
        log(f"{bname:40s} |  {mb['sc']:.4f} | {mb['a4d']:.4f} | {mb['acc']:.4f} | {mb['nll']:.4f} | {w_s}")

    # Diversity correlations on expected rank E[rank]
    log("\n===============================================================================")
    log("DIVERSITY AUDIT: Pearson r(E[rank]) vs B600_F0(B5) on N=3,148 games")
    log("===============================================================================")
    for cname, cref in (
        ("B510_F0(A0)", probs_1g["A0"]),
        ("B521_F0(lr_jnt)", probs_1g["C0L"]),
        ("R0_fthall_1g", probs_1g["R0"]),
    ):
        ra, r4 = _corr_pair(probs_1g["B5"], cref, val_y)
        log(f"  r(B600_F0(B5), {cname:16s}): ALL={ra:.4f} | A..4D={r4:.4f}")

    # ---- TABLE 2: QUERY-LEVEL SHOOTOUT (N=6,865) ----
    val_q_idx = val_spl["val_q_idx"].astype(np.int64)
    val_q_y = val_spl["val_q_y"].astype(np.int64)
    val_q_n = val_spl["val_q_n"].astype(np.int64)
    val_q_fold = val_spl["val_q_fold"].astype(np.int64)

    by521 = load_npz(B521_BAYES_NPZ)
    assert np.array_equal(by521["y"][val_q_idx].astype(np.int64), val_q_y), "bayes_B521 val_q_y mismatch!"
    P_q_b521 = by521["oof"][val_q_idx].astype(np.float32)
    del by521

    has_b520_bl = os.path.exists(B520_BLEND_NPZ)
    P_q_b520 = None
    if has_b520_bl:
        bl520 = load_npz(B520_BLEND_NPZ)
        k_bl = "oof_selected" if "oof_selected" in bl520 else "oof"
        assert np.array_equal(bl520["y"][val_q_idx].astype(np.int64), val_q_y), "branchB_B520_blend val_q_y mismatch!"
        P_q_b520 = bl520[k_bl][val_q_idx].astype(np.float32)
        del bl520

    Xq_a0 = _pool_query_1g(probs_1g["A0"], val_spl)
    Xq_b5 = _pool_query_1g(probs_1g["B5"], val_spl)
    Xq_b5_raw = _rawsum_query_b600(b600_val, val_spl)
    Xq_b5_comb = np.hstack([Xq_b5, Xq_b5_raw]).astype(np.float32)

    Pq_a0, _ = eval_query_cv(Xq_a0, val_q_y, val_q_fold, use_hgb=True, seed=42)
    Pq_b5_1g, _ = eval_query_cv(Xq_b5, val_q_y, val_q_fold, use_hgb=True, seed=42)
    Pq_b5_raw, _ = eval_query_cv(Xq_b5_raw, val_q_y, val_q_fold, use_hgb=True, seed=42)
    Pq_b5_comb, _ = eval_query_cv(Xq_b5_comb, val_q_y, val_q_fold, use_hgb=True, seed=42)

    log("\n===============================================================================")
    log("TABLE 2: QUERY-LEVEL VALIDATION SHOOTOUT (N=6,865 queries, strict val_q_fold)")
    log("===============================================================================")
    log("Model                                |    Eq4 |  A..4D |   n=5 |  n=10 |  n=15 |  n=20 |    NLL | Weights")
    log("-" * 108)
    q_entries = [
        ("B510_F0(A0)_q", Pq_a0, "-"),
        ("B600_F0(B5)_1g_q", Pq_b5_1g, "-"),
        ("B600_F0_8reg_rawsum_q", Pq_b5_raw, "-"),
        ("B600_F0(B5+rawsum)_q", Pq_b5_comb, "-"),
        ("B521_Bayes_oof[val_q]", P_q_b521, "-"),
    ]
    if P_q_b520 is not None:
        q_entries.append(("B520_Selected_oof[val_q]", P_q_b520, "-"))

    for qname, pq_base, pq_add in (
        ("B521_Bayes + B510_F0(A0)_q [ctrl]", P_q_b521, Pq_a0),
        ("B521_Bayes + B600_F0(B5+raw)_q", P_q_b521, Pq_b5_comb),
    ):
        Pbq, wbq, tbq = blend_convex_exact_cv([pq_base, pq_add], val_q_y, val_q_fold)
        q_entries.append((qname, Pbq, f"{wbq[0]:.3f}/{wbq[1]:.3f} (T={tbq:.2f})"))

    if P_q_b520 is not None:
        for qname, pq_add in (
            ("B520_Sel + B510_F0(A0)_q [ctrl]", Pq_a0),
            ("B520_Sel + B600_F0(B5+raw)_q", Pq_b5_comb),
        ):
            Pbq, wbq, tbq = blend_convex_exact_cv([P_q_b520, pq_add], val_q_y, val_q_fold)
            q_entries.append((qname, Pbq, f"{wbq[0]:.3f}/{wbq[1]:.3f} (T={tbq:.2f})"))

    q_metrics_map = {}
    for qname, Pq, w_str in q_entries:
        mq = metrics_query(Pq, val_q_y, val_q_n)
        q_metrics_map[qname] = mq
        b = mq["byn"]
        log(
            f"{qname:36s} | {mq['eq4']:.4f} | {mq['eq4_a4d']:.4f} | {b[5]:.3f} | {b[10]:.3f} | "
            f"{b[15]:.3f} | {b[20]:.3f} | {mq['nll']:.4f} | {w_str}"
        )

    # Explicit GO / CONDITIONAL / NO-GO summary
    m_a0 = dict(rows_1g[0][3])
    m_b5 = dict(rows_1g[7][3])
    m_c0 = metrics_1g(probs_1g["C0L"], val_y)
    m_c0_b5, w_c0_b5, _ = blends_1g["B521_F0(lr) + B600_F0(B5) [KEY]"]
    d_b5_vs_a0 = m_b5["sc"] - m_a0["sc"]
    d_mix_vs_c0 = m_c0_b5["sc"] - m_c0["sc"]
    if d_b5_vs_a0 >= 0.0040 and d_mix_vs_c0 >= 0.0020:
        verdict = "GO (Strong pass on both B600 vs B510 and B521+B600 incremental lift)"
    elif d_b5_vs_a0 >= 0.0020 or d_mix_vs_c0 >= 0.0010:
        verdict = "CONDITIONAL (Positive signal; inspect A..4D, correlation, and query blend)"
    else:
        verdict = "NO-GO (Insufficient incremental gain over B510/B521)"

    log("\n===============================================================================")
    log(f"FOLD-0 GO / NO-GO VERDICT: {verdict}")
    log(f"  1g B600_F0(B5)={m_b5['sc']:.4f} vs B510_F0(A0)={m_a0['sc']:.4f} (delta={d_b5_vs_a0:+.4f}, target >= +0.0040)")
    log(f"  1g B521_F0(lr)+B600_F0(B5)={m_c0_b5['sc']:.4f} vs B521_F0(lr)={m_c0['sc']:.4f} (delta={d_mix_vs_c0:+.4f}, target >= +0.0020, B600_w={w_c0_b5[1]:.3f})")
    log(f"  Total Gate Runtime: {(time.time() - t0) / 60:.2f}m")
    write_text_atomic(rep_path, "\n".join(lines) + "\n")
    print(f"Saved report -> {rep_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="0", help="Comma-separated fold indices in 0..4")
    parser.add_argument("--run-val-gate", type=int, default=1, help="Run Fold-0 val_split shootout & ablation gate (1/0)")
    parser.add_argument("--tag", type=str, default="b600", help="Output model/report tag prefix")
    args = parser.parse_args()

    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip() != ""]
    os.makedirs(PROD_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    meta = load_npz(META_1M_PATH)
    subset_keys_set = set(str(x) for x in load_npz(SUBSET_198K_PATH)["key"])
    unpacker = fk.BitUnpacker(device=device)

    for k in folds:
        train_single_fold(k, args.tag, meta, subset_keys_set, unpacker, device)

    if int(args.run_val_gate) == 1 and 0 in folds:
        run_fold0_validation_gate(args.tag, unpacker, device)


if __name__ == "__main__":
    main()
