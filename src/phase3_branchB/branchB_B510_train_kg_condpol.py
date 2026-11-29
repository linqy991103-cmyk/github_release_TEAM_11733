"""Phase 2 Part 1 (B510): 5-Fold Production Training for KataGo KG-CondPol (120k balanced HD<=1 games/fold x 16 moves)."""

import os
import sys
import csv
import copy
import math
import time
import argparse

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
from torch.amp import autocast, GradScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler

import b500_fast_kgfeat as fk
import b500_se_model as sm
import b500_condpol as cp
from branchB_B500_pilot_c2_kg import extract_kg_bag16_chunked, compute_exact_opp_ranks
from katago.train.load_model import load_model

WORK_DIR = os.path.join(BRANCH_DIR, "work")
PROD_DIR = os.path.join(WORK_DIR, "b510_prod")
PILOT_DIR = os.path.join(WORK_DIR, "b500_pilot")
TRAIN_CSV_DIR = r"D:\圍棋\Data_set\棋力預測\train"
META_1M_PATH = os.path.join(WORK_DIR, "b3_meta_folds.npz")
SUBSET_198K_PATH = os.path.join(WORK_DIR, "b3_allmoves_subset198k.npz")
CKPT_KG_PATH = os.path.join(KATAGO_PY_DIR, "b18c384nbt-humanv0.ckpt")
VAL_SGFS_NPZ = os.path.join(PILOT_DIR, "val_sgfs.npz")

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = 10
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}
E1 = 1.0 / math.e

GAMES_PER_RANK = 12000  # 120,000 games/fold -> 240,000 bags -> 1,920,000 moves
UNFREEZE_FROM = 14
BATCH_BAGS = 16
BAG_SIZE = 8
BATCH_POS = BATCH_BAGS * BAG_SIZE  # 128
EPOCHS = 1.0
WARMUP_STEPS = 1000
LR_HEAD_WARMUP = 1.0e-3
LR_HEAD_JOINT = 5.0e-4
LR_BACKBONE = 1.5e-5
W_CLIP = 0.8
USE_CTX = False
ALLOW_PASS_DELTA = False
W_DISC = 0.50
W_BAG_UNW = 0.05
W_BAG_W = 0.30
L2_COEF = 50.0
MON_PER_RANK = 50  # 500 balanced HD<=1 games/fold
MON_K_SIDE = 24    # 48 moves/game = 24,000 monitor positions/fold
MON_EVERY = 3000   # evaluate at steps 3000, 6000, 9000, 12000, 15000


def load_npz(path):
    with open(path, "rb") as f:
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}


def save_npz_atomic(path, **kwargs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **kwargs)
    os.replace(tmp, path)


def save_torch_atomic(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
    os.replace(tmp, path)


def pick(P):
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)


def score_arr(pr, y):
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))


def softmax_lp(lp):
    z = lp - lp.max(1, keepdims=True)
    e = np.exp(z)
    return (e / np.maximum(e.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def cum_to_probs(Q):
    Q = np.minimum.accumulate(np.clip(Q, 0.0, 1.0), axis=1)
    C = np.hstack([np.ones((len(Q), 1), dtype=Q.dtype), Q, np.zeros((len(Q), 1), dtype=Q.dtype)])
    P = np.clip(C[:, :-1] - C[:, 1:], 1e-7, None)
    return (P / P.sum(1, keepdims=True)).astype(np.float32)


def eval_pergame_cv(X, y, fold, use_hgb=False, c_lr=0.15, seed=42):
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
                max_iter=220, learning_rate=0.04, max_depth=4,
                min_samples_leaf=25, l2_regularization=4.0, random_state=seed + k,
            ).fit(X_c[tr], y[tr])
            oof_hgb[va] = hgb.predict_proba(X_c[va]).astype(np.float32)
        else:
            oof_lr[va] = p_mc

    P = (0.55 * oof_lr + 0.45 * oof_hgb) if use_hgb else oof_lr
    pr = pick(P)
    sc_a = score_arr(pr, y)
    a4d = (y >= 3) & (y <= 7)
    pc = np.clip(P, 1e-7, 1.0); pc /= pc.sum(1, keepdims=True)
    nll = float(-np.log(pc[np.arange(n), y]).mean())
    return dict(
        sc=float(sc_a.mean()),
        a4d=float(sc_a[a4d].mean()),
        acc=float((pr == y).mean()),
        off1=float((np.abs(pr - y) <= 1).mean()),
        nll=nll,
    )


def build_features_from_agg(sums_lpt, cnts, sums_wlpt, wcnts, hds_g, isb_g):
    """Build 88f unweighted, 88f weighted, 176f core, and 203f core203 matrices from (2, 4, N, 10) layout."""
    slp = sums_lpt.transpose(2, 0, 1, 3).astype(np.float32)   # (N, 2, 4, 10)
    swlp = sums_wlpt.transpose(2, 0, 1, 3).astype(np.float32)
    cnt = cnts.transpose(2, 0, 1).astype(np.float32)          # (N, 2, 4)
    wcn = wcnts.transpose(2, 0, 1).astype(np.float32)
    n_g = len(cnt)
    ar = np.arange(NR, dtype=np.float32)[None, :]

    def _norm(s, c):
        ok = c > 0
        cs = np.maximum(c, 1.0)[..., None]
        lp = np.where(ok[..., None], s / cs, 0.0)
        lp -= lp.mean(-1, keepdims=True)
        return lp, ok

    lp_u, ok_u = _norm(slp, cnt)
    lp_w, ok_w = _norm(swlp, wcn)
    X_u88 = np.hstack([lp_u.reshape(n_g, -1), ok_u.astype(np.float32).reshape(n_g, -1)]).astype(np.float32)
    X_w88 = np.hstack([lp_w.reshape(n_g, -1), ok_w.astype(np.float32).reshape(n_g, -1)]).astype(np.float32)
    X_176 = np.hstack([X_u88, X_w88]).astype(np.float32)

    e_u, e_w = [], []
    for sd in (0, 1):
        for st in range(4):
            zu = lp_u[:, sd, st] * np.maximum(cnt[:, sd, st], 1.0)[:, None]
            zw = lp_w[:, sd, st] * np.maximum(wcn[:, sd, st], 1.0)[:, None]
            e_u.append(np.where(ok_u[:, sd, st], (softmax_lp(zu) * ar).sum(1), 4.5))
            e_w.append(np.where(ok_w[:, sd, st], (softmax_lp(zw) * ar).sum(1), 4.5))
    e_u = np.stack(e_u, axis=1).astype(np.float32)
    e_w = np.stack(e_w, axis=1).astype(np.float32)
    meta = np.stack([hds_g, isb_g, (2.0 * isb_g - 1.0) * hds_g], axis=1).astype(np.float32)
    X_203 = np.hstack([X_176, e_u, e_w, e_u[:, 4:] - e_u[:, :4], e_w[:, 4:] - e_w[:, :4], meta]).astype(np.float32)
    return X_u88, X_w88, X_176, X_203


def aggregate_stride(n_games, emit_off, val_res, lpt_m, gap_m, top1_m, ent_m, wm_m, k_side=None):
    """Aggregate move predictions into fthall (2, 4, N, 10) / (2, 4, N) layout for ALL or deterministic stride k_side."""
    isown_m = res_io = val_res["isown"]
    turns_m = val_res["turns"].astype(np.int32)
    gidx_m = val_res["gidx"]
    phase_m = np.where(turns_m < 60, 1, np.where(turns_m < 150, 2, 3))

    if k_side is None:
        sel = np.ones(len(lpt_m), dtype=bool)
    else:
        sel = np.zeros(len(lpt_m), dtype=bool)
        for g in range(n_games):
            a, b = int(emit_off[g]), int(emit_off[g + 1])
            io = res_io[a:b]
            for want_own in (1, 0):
                loc = np.where(io == want_own)[0] + a
                if len(loc) > k_side:
                    pick_ix = np.linspace(0, len(loc) - 1, k_side).round().astype(np.int64)
                    sel[loc[pick_ix]] = True
                elif len(loc) > 0:
                    sel[loc] = True

    sums_lpt = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    sums_wlpt = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    sums_gap = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    sums_top1 = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    sums_ent = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    cnts = np.zeros((2, 4, n_games), dtype=np.float32)
    wcnts = np.zeros((2, 4, n_games), dtype=np.float32)

    wlpt_m = lpt_m * wm_m[:, None]
    for s_idx, want_own in ((0, 1), (1, 0)):
        smask = sel & (isown_m == want_own)
        if smask.any():
            gs = gidx_m[smask]
            np.add.at(sums_lpt[s_idx, 0], gs, lpt_m[smask])
            np.add.at(sums_wlpt[s_idx, 0], gs, wlpt_m[smask])
            np.add.at(sums_gap[s_idx, 0], gs, gap_m[smask])
            np.add.at(sums_top1[s_idx, 0], gs, top1_m[smask])
            np.add.at(sums_ent[s_idx, 0], gs, ent_m[smask])
            np.add.at(cnts[s_idx, 0], gs, 1.0)
            np.add.at(wcnts[s_idx, 0], gs, wm_m[smask])
            for ph in (1, 2, 3):
                pm = smask & (phase_m == ph)
                if pm.any():
                    gp = gidx_m[pm]
                    np.add.at(sums_lpt[s_idx, ph], gp, lpt_m[pm])
                    np.add.at(sums_wlpt[s_idx, ph], gp, wlpt_m[pm])
                    np.add.at(sums_gap[s_idx, ph], gp, gap_m[pm])
                    np.add.at(sums_top1[s_idx, ph], gp, top1_m[pm])
                    np.add.at(sums_ent[s_idx, ph], gp, ent_m[pm])
                    np.add.at(cnts[s_idx, ph], gp, 1.0)
                    np.add.at(wcnts[s_idx, ph], gp, wm_m[pm])

    return dict(
        sums_lpt=sums_lpt, sums_wlpt=sums_wlpt,
        sums_gap=sums_gap, sums_top1=sums_top1, sums_ent=sums_ent,
        cnts=cnts, wcnts=wcnts,
    )


def sample_fold_training_sgfs(meta, fold_k, seed, subset_keys_set):
    """Sample 120k train games (fold!=k) + 500 internal zero-leakage monitor games (fold==k, not in subset198k)."""
    fold_1m = meta["fold_1m"].astype(np.int64)
    hd_1m = meta["hd_1m"].astype(np.int64)
    rank_raw = meta["rank_1m"]
    rank_1m = rank_raw.astype(np.int64) if np.issubdtype(rank_raw.dtype, np.integer) else np.array([RANK_TO_IDX[str(x)] for x in rank_raw], dtype=np.int64)
    pid_1m = np.array([str(x) for x in meta["pid_1m"]])
    key_1m = np.array([str(x) for x in meta["key_1m"]])

    va_pids_k = set(pid_1m[fold_1m == fold_k].tolist())
    rng = np.random.default_rng(seed)
    rng_mon = np.random.default_rng(seed + 777)

    chosen_parts = []
    mon_parts = []
    for r in range(NR):
        cand_mask = (fold_1m != fold_k) & (hd_1m <= 1) & (rank_1m == r)
        cand_idx = np.where(cand_mask)[0]
        keep = np.array([pid_1m[i] not in va_pids_k for i in cand_idx], dtype=bool)
        cand_idx = cand_idx[keep]
        assert len(cand_idx) >= GAMES_PER_RANK, f"Fold {fold_k} rank {RANKS[r]} insufficient games: {len(cand_idx)}"
        sel = rng.choice(cand_idx, size=GAMES_PER_RANK, replace=False)
        sel.sort()
        chosen_parts.append(sel)

        mon_mask = (fold_1m == fold_k) & (hd_1m <= 1) & (rank_1m == r)
        mon_cand = np.where(mon_mask)[0]
        mon_keep = np.array([key_1m[i] not in subset_keys_set for i in mon_cand], dtype=bool)
        mon_cand = mon_cand[mon_keep]
        assert len(mon_cand) >= MON_PER_RANK, f"Fold {fold_k} rank {RANKS[r]} insufficient mon games: {len(mon_cand)}"
        sel_mon = rng_mon.choice(mon_cand, size=MON_PER_RANK, replace=False)
        sel_mon.sort()
        mon_parts.append(sel_mon)

    tr_idx = np.concatenate(chosen_parts)
    tr_keys = key_1m[tr_idx]
    tr_pids = pid_1m[tr_idx]
    tr_y = rank_1m[tr_idx]
    tr_hd = hd_1m[tr_idx]

    mon_idx = np.concatenate(mon_parts)
    mon_keys = key_1m[mon_idx]
    mon_pids = pid_1m[mon_idx]
    mon_y = rank_1m[mon_idx]
    mon_hd = hd_1m[mon_idx]

    assert len(set(tr_pids.tolist()) & va_pids_k) == 0, f"Fold {fold_k} PLAYER OVERLAP DETECTED!"
    assert len(set(tr_pids.tolist()) & set(mon_pids.tolist())) == 0, f"Fold {fold_k} TRAIN-MON PLAYER OVERLAP!"
    assert len(set(mon_keys.tolist()) & subset_keys_set) == 0, f"Fold {fold_k} MON-SUBSET198K KEY OVERLAP!"

    sample_k = str(tr_keys[0])
    sep = "|" if "|" in sample_k else ("/" if "/" in sample_k else "")
    need_tr = {str(k): i for i, k in enumerate(tr_keys)}
    need_mon = {str(k): i for i, k in enumerate(mon_keys)}
    n_tr = len(tr_keys)
    n_mon = len(mon_keys)
    tr_sgfs = [""] * n_tr
    tr_cols = [""] * n_tr
    mon_sgfs = [""] * n_mon
    mon_cols = [""] * n_mon
    matched_tr = 0
    matched_mon = 0

    for rk in RANKS:
        csv_path = os.path.join(TRAIN_CSV_DIR, f"train_{rk}.csv")
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                gid = row["game_id"]
                ck = f"{rk}{sep}{gid}" if sep else gid
                ti = need_tr.get(ck)
                if ti is not None and tr_sgfs[ti] == "":
                    tr_sgfs[ti] = row["sgf_content"]
                    tr_cols[ti] = row["color"].strip()
                    assert str(tr_pids[ti]) == row["player_id"], f"PID mismatch at fold {fold_k} tr idx {ti}"
                    matched_tr += 1
                mi = need_mon.get(ck)
                if mi is not None and mon_sgfs[mi] == "":
                    mon_sgfs[mi] = row["sgf_content"]
                    mon_cols[mi] = row["color"].strip()
                    assert str(mon_pids[mi]) == row["player_id"], f"PID mismatch at fold {fold_k} mon idx {mi}"
                    matched_mon += 1

    assert matched_tr == n_tr, f"Fold {fold_k} train CSV match mismatch: {matched_tr}/{n_tr}"
    assert matched_mon == n_mon, f"Fold {fold_k} mon CSV match mismatch: {matched_mon}/{n_mon}"
    return tr_sgfs, tr_cols, tr_y, tr_hd, mon_sgfs, mon_cols, mon_y, mon_hd


def eval_internal_monitor(model, teacher_tail_blocks, head, unpacker, meta_1, device, mon_feats, mon_hds_mv, mon_y, n_mon_g):
    """Evaluate zero-leakage internal monitor (500 holdout games x 48 moves) in exact fp32 head mode."""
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
            mb = meta_1.expand(bs, -1)

            x = unpacker.unpack(pb, dtype=torch.float32)
            occ = (x[:, 1] + x[:, 2]).reshape(bs, 361)
            with autocast("cuda", dtype=torch.float16):
                f_stu, out_pol = fk.katago_dual_tail_policy_forward(
                    model, teacher_tail_blocks, x, gb, mb, unfreeze_from=UNFREEZE_FROM, amp_frozen=True, run_teacher=True
                )
            pl_ref = out_pol[:, 0, :].float()
            b_plp, b_pgp, _, b_ent, _, _ = sm.extract_policy_scalars(pl_ref, occ, tb)
            ctx = torch.stack([trnb, ib, hdb], dim=1)
            prec_sc = torch.stack([b_plp, b_pgp, b_ent, trnb, ib, hdb], dim=1)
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
    m_own = m_own - m_own.mean(axis=1, keepdims=True)
    m_opp = lpt_opp.mean(axis=1)
    m_opp = m_opp - m_opp.mean(axis=1, keepdims=True)
    X_mon = np.hstack([m_own, m_opp]).astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros((n_mon_g, NR), dtype=np.float32)
    for tr_i, va_i in skf.split(X_mon, mon_y):
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(X_mon[tr_i]), -6.0, 6.0)
        Zva = np.clip(sc.transform(X_mon[va_i]), -6.0, 6.0)
        clf = LogisticRegression(C=0.20, max_iter=1000)
        clf.fit(Ztr, mon_y[tr_i])
        oof_p[va_i] = clf.predict_proba(Zva).astype(np.float32)
    mon_1g_sc = float(score_arr(pick(oof_p), mon_y).mean())

    return dict(
        mon_gen=mon_gen,
        mon_disc=mon_disc,
        mon_lpt_std=mon_lpt_std,
        mon_ent_std=mon_ent_std,
        mon_1g_sc=mon_1g_sc,
    )


def train_single_fold(fold_k, meta, subset_keys_set, unpacker, meta_1, device):
    """Train one B510 KataGo KG-CondPol fold (120k balanced games x 16 moves, 15,000 steps) + monitor selection."""
    ckpt_path = os.path.join(PROD_DIR, f"b510_kg_fold{fold_k}.pt")
    log_path = os.path.join(PROD_DIR, f"B510_train_fold{fold_k}.txt")
    if os.path.exists(ckpt_path):
        print(f"[Fold {fold_k}] Existing checkpoint found ({ckpt_path}), skipping training.", flush=True)
        return None

    t0 = time.time()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    seed = 20261200 + 100 * fold_k
    torch.manual_seed(seed)
    np.random.seed(seed)

    log(f"\n=== B510 Training Fold {fold_k} (120,000 balanced HD<=1 games x 16 moves, 15,000 steps, fp32 head, no-ctx/no-pass) ===")
    t_s0 = time.time()
    tr_sgfs, tr_cols, tr_y, tr_hd, mon_sgfs, mon_cols, mon_y, mon_hd = sample_fold_training_sgfs(
        meta, fold_k, seed, subset_keys_set
    )
    n_mon_g = len(mon_y)
    log(f"  [Fold {fold_k}] Loaded 120,000 train + {n_mon_g} monitor zero-overlap SGFs in {time.time()-t_s0:.1f}s")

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
        f"  [Fold {fold_k}] Extracted {len(tr_feats['tgts']):,} train pos ({len(tr_feats['tgts'])//BAG_SIZE:,} bags) "
        f"+ {len(mon_feats['tgts']):,} monitor pos in {time.time()-t_fe0:.1f}s"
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

    model, _, _ = load_model(CKPT_KG_PATH, use_swa=False, device=device, pos_len=19, verbose=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    n_blocks = len(model.blocks)
    teacher_tail_blocks = copy.deepcopy(
        torch.nn.ModuleList([model.blocks[bi] for bi in range(UNFREEZE_FROM, n_blocks)])
    ).to(device).eval()
    for p in teacher_tail_blocks.parameters():
        p.requires_grad = False

    unfrozen_params = []
    ref_anchors = []
    for bi in range(UNFREEZE_FROM, n_blocks):
        for pname, p in model.blocks[bi].named_parameters():
            if not (".norm." in pname or ".normg." in pname or pname.endswith(".gamma") or pname.endswith(".beta")):
                unfrozen_params.append(p)
                ref_anchors.append(p.detach().clone())
    n_unfrozen = sum(p.numel() for p in unfrozen_params)
    assert n_unfrozen > 5_000_000, f"Too few unfrozen params: {n_unfrozen}"

    head = cp.ResidualCondPolHead(
        in_ch=384, mid=192, n_ctx=3, n_prec_scalars=6, nr=NR, w_clip=W_CLIP,
        use_ctx=USE_CTX, allow_pass_delta=ALLOW_PASS_DELTA,
    ).to(device)
    log(
        f"  [Fold {fold_k}] Unfrozen KataGo params: {n_unfrozen:,} | CondPolHead "
        f"(w_clip={W_CLIP}, use_ctx={USE_CTX}, allow_pass={ALLOW_PASS_DELTA}) params: {sum(p.numel() for p in head.parameters()):,}"
    )

    n_bags_tot = n_tr_g * 2
    steps_per_ep = n_bags_tot // BATCH_BAGS  # 15000
    total_steps = int(round(EPOCHS * steps_per_ep))
    joint_steps = max(total_steps - WARMUP_STEPS, 1)
    log(
        f"  [Fold {fold_k}] Schedule: total={total_steps} steps (Warmup={WARMUP_STEPS} @ {LR_HEAD_WARMUP}, "
        f"Joint={joint_steps} @ bb={LR_BACKBONE}/hd={LR_HEAD_JOINT}, loss=(1.0,{W_DISC},{W_BAG_UNW},{W_BAG_W}), L2={L2_COEF})"
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Step-0 invariant check
    head.eval()
    pb0 = torch.from_numpy(bits_bags[:BATCH_BAGS].reshape(BATCH_POS, fk.BYTEDATA_LEN)).to(device)
    gb0 = torch.from_numpy(glob_bags[:BATCH_BAGS].reshape(BATCH_POS, fk.NUM_GLOBAL_FEATURES)).to(device=device, dtype=torch.float32)
    tb0 = torch.from_numpy(tgts_bags[:BATCH_BAGS].reshape(BATCH_POS)).to(device, dtype=torch.long)
    ib0 = torch.from_numpy(isb_bags[:BATCH_BAGS].reshape(BATCH_POS).astype(np.float32)).to(device)
    trnb0 = torch.from_numpy(turns_bags[:BATCH_BAGS].reshape(BATCH_POS).astype(np.float32) / 300.0).to(device)
    hdb0 = torch.from_numpy(hd_bags[:BATCH_BAGS].reshape(BATCH_POS).astype(np.float32)).to(device)
    mb0 = meta_1.expand(BATCH_POS, -1)
    x0 = unpacker.unpack(pb0, dtype=torch.float32)
    occ0 = (x0[:, 1] + x0[:, 2]).reshape(BATCH_POS, 361)

    with torch.no_grad():
        with autocast("cuda", dtype=torch.float16):
            f0, p0 = fk.katago_dual_tail_policy_forward(
                model, teacher_tail_blocks, x0, gb0, mb0, unfreeze_from=UNFREEZE_FROM, amp_frozen=True, run_teacher=True
            )
        pl0 = p0[:, 0, :].float()
        bplp0, bgap0, _, bent0, _, _ = sm.extract_policy_scalars(pl0, occ0, tb0)
        ctx0 = torch.stack([trnb0, ib0, hdb0], dim=1)
        ps0 = torch.stack([bplp0, bgap0, bent0, trnb0, ib0, hdb0], dim=1)
        lg0, _, _, _, _, wm0, _ = head(f0, pl0, occ0, tb0, ctx0, ps0, use_amp_head=False)
        step0_diff = float((lg0 - pl0.unsqueeze(1)).abs().max().item())
        w0_diff = float((wm0 - 1.0).abs().max().item())
    log(f"  [Fold {fold_k}] Step-0 check: max|lg - pl_ref|={step0_diff:.2e}, max|w_m - 1|={w0_diff:.2e}")
    assert step0_diff <= 1e-6 and w0_diff <= 1e-6, f"Step-0 check failed: {step0_diff}, {w0_diff}"

    opt_warm = torch.optim.AdamW(head.parameters(), lr=LR_HEAD_WARMUP, weight_decay=1e-4)
    sched_warm = torch.optim.lr_scheduler.LambdaLR(opt_warm, lr_lambda=lambda s: min(1.0, 0.1 + 0.9 * (s + 1) / 150.0))
    opt_joint = None
    sched_joint = None
    scaler = GradScaler("cuda")
    rng = np.random.default_rng(seed + 1)

    head.train()
    perm = rng.permutation(n_bags_tot)
    ptr = 0
    t_tr0 = time.time()
    stats_buf = {k: 0.0 for k in ("loss", "gen", "disc", "bag_unw", "bag_w", "bag_unw_acc", "bag_w_acc", "w_std")}
    done_c = 0
    warm_hist = []
    mon_hist = []
    best_mon_sc = -1.0
    best_step = 0
    best_mon_gen = float("nan")
    best_blocks_sd = None
    best_head_sd = None

    for step in range(1, total_steps + 1):
        is_joint = step > WARMUP_STEPS
        if step == WARMUP_STEPS + 1:
            for p in unfrozen_params:
                p.requires_grad = True
            opt_joint = torch.optim.AdamW([
                {"params": unfrozen_params, "lr": LR_BACKBONE, "weight_decay": 1e-4},
                {"params": head.parameters(), "lr": LR_HEAD_JOINT, "weight_decay": 1e-4},
            ])
            sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=joint_steps, eta_min=1e-6)
            log(f"  >>> [Fold {fold_k}] Unfroze KataGo blocks {UNFREEZE_FROM}..{n_blocks-1} at step {step}")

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
        mb = meta_1.expand(BATCH_POS, -1)

        x = unpacker.unpack(pb, dtype=torch.float32)
        syms = torch.randint(0, 8, (BATCH_POS,), device=device)
        x, tb = unpacker.apply_d4_per_sample(x, tb, syms)
        occ = (x[:, 1] + x[:, 2]).reshape(BATCH_POS, 361)

        opt_cur = opt_joint if is_joint else opt_warm
        opt_cur.zero_grad(set_to_none=True)

        with autocast("cuda", dtype=torch.float16):
            f_stu, out_policy = fk.katago_dual_tail_policy_forward(
                model, teacher_tail_blocks, x, gb, mb, unfreeze_from=UNFREEZE_FROM, amp_frozen=True, run_teacher=is_joint
            )

        pl_ref = out_policy[:, 0, :].float()
        b_plp, b_pgp, _, b_ent, _, _ = sm.extract_policy_scalars(pl_ref, occ, tb)
        ctx = torch.stack([trnb, ib, hdb], dim=1)
        prec_sc = torch.stack([b_plp, b_pgp, b_ent, trnb, ib, hdb], dim=1)

        with autocast("cuda", enabled=False):
            _, lpt, _, _, _, _, a_m = head(f_stu, pl_ref, occ, tb, ctx, prec_sc, use_amp_head=False)
            loss, info = cp.condpol_bag_loss(
                lpt, a_m, head, ym, yb, bag_size=BAG_SIZE,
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
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
            d_inv = 1.0 / done_c
            log(
                f"  [F{fold_k} step {step:5d}/{total_steps}] loss={stats_buf['loss']*d_inv:.4f} "
                f"(gen={stats_buf['gen']*d_inv:.3f} disc={stats_buf['disc']*d_inv:.4f} "
                f"bag_u={stats_buf['bag_unw']*d_inv:.3f} bag_w={stats_buf['bag_w']*d_inv:.3f} "
                f"w_std={stats_buf['w_std']*d_inv:.3f}) "
                f"acc_u={stats_buf['bag_unw_acc']*d_inv:.3f} acc_w={stats_buf['bag_w_acc']*d_inv:.3f} | "
                f"{pos_s:,.0f} pos/s | VRAM={vram_gb:.2f}GB | {el/60:.1f}m"
            )
            stats_buf = {k_s: 0.0 for k_s in stats_buf}
            done_c = 0

        if step == WARMUP_STEPS:
            tail_w = warm_hist[-250:]
            w_disc = float(np.mean([z["disc"] for z in tail_w]))
            w_bagu = float(np.mean([z["bag_unw"] for z in tail_w]))
            w_accu = float(np.mean([z["bag_unw_acc"] for z in tail_w]))
            w_gen = float(np.mean([z["gen"] for z in tail_w]))
            log(f"  [F{fold_k} Warmup Gate @ step {step}] disc={w_disc:.4f} (<2.3005), bag_u={w_bagu:.4f} (<2.285), acc_u={w_accu:.4f} (>0.125), gen={w_gen:.4f} (<1.55)")
            if not (w_disc < 2.3005 and w_bagu < 2.285 and w_accu > 0.125 and w_gen < 1.55):
                with open(log_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                raise AssertionError(f"Fold {fold_k} Warmup Gate failed: disc={w_disc:.4f}, bag_u={w_bagu:.4f}, acc_u={w_accu:.4f}, gen={w_gen:.4f}")

        if step % MON_EVERY == 0 or step == total_steps:
            m = eval_internal_monitor(
                model, teacher_tail_blocks, head, unpacker, meta_1, device, mon_feats, mon_hds_mv, mon_y, n_mon_g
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

    assert best_blocks_sd is not None and best_head_sd is not None, f"Fold {fold_k} never recorded monitor checkpoint!"
    save_torch_atomic(
        {
            "blocks_tail": best_blocks_sd,
            "head": best_head_sd,
            "fold": fold_k,
            "w_clip": W_CLIP,
            "use_ctx": USE_CTX,
            "allow_pass_delta": ALLOW_PASS_DELTA,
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
    log(f"  [Fold {fold_k}] Saved BEST checkpoint (step={best_step}) -> {ckpt_path} in {(time.time()-t0)/60:.2f}m (peak_vram={peak_vram:.2f}GB)")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    del model, teacher_tail_blocks, head, unfrozen_params, ref_anchors, best_blocks_sd, best_head_sd
    del bits_bags, glob_bags, tgts_bags, isb_bags, turns_bags, hd_bags, mon_feats, mon_hds_mv
    torch.cuda.empty_cache()
    return peak_vram


def run_fold0_validation_gate(unpacker, meta_1, device):
    """Evaluate Fold 0 checkpoint on val_split (ALL moves + in-memory 128mv & 96mv stride ablation)."""
    ckpt0_path = os.path.join(PROD_DIR, "b510_kg_fold0.pt")
    val_out_path = os.path.join(PROD_DIR, "b510_fold0_val_check.npz")
    rep_path = os.path.join(PROD_DIR, "B510_fold0_report.txt")
    if os.path.exists(val_out_path) and os.path.exists(rep_path):
        print(f"[Fold 0 Gate] Found existing {val_out_path} & {rep_path}, skipping gate.", flush=True)
        return

    assert os.path.exists(ckpt0_path), f"Missing {ckpt0_path}"
    t0 = time.time()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    log("=== B510 Fold-0 Validation Gate & Move-Stride Ablation (N=3,148 strict val_split) ===")
    val_data = load_npz(VAL_SGFS_NPZ)
    val_sgfs = val_data["sgf"].tolist()
    val_cols = val_data["color"].tolist()
    val_y = val_data["y"].astype(np.int64)
    ifold = val_data["inner_fold"].astype(np.int64)
    n_games = len(val_y)

    t_fe0 = time.time()
    val_res = fk.featurize_games_fast(val_sgfs, val_cols, mode=fk.MODE_APPROX_14_19, num_threads=12)
    n_mv = len(val_res["tgts"])
    emit_off = val_res["game_off"]
    log(f"Extracted ALL-moves Mode B val features: {n_mv:,} pos across {n_games:,} games in {time.time()-t_fe0:.2f}s")

    model, _, _ = load_model(CKPT_KG_PATH, use_swa=False, device=device, pos_len=19, verbose=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    n_blocks = len(model.blocks)
    teacher_tail = copy.deepcopy(
        torch.nn.ModuleList([model.blocks[bi] for bi in range(UNFREEZE_FROM, n_blocks)])
    ).to(device).eval()
    for p in teacher_tail.parameters():
        p.requires_grad = False

    with open(ckpt0_path, "rb") as f:
        ck = torch.load(f, map_location=device, weights_only=False)
    for bi in range(UNFREEZE_FROM, n_blocks):
        model.blocks[bi].load_state_dict(ck["blocks_tail"][str(bi)])
    head = cp.ResidualCondPolHead(
        in_ch=384, mid=192, n_ctx=3, n_prec_scalars=6, nr=NR,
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

    hds_per_move = val_res["game_hds"][val_res["gidx"]].astype(np.float32)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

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
            mb = meta_1.expand(bs, -1)

            x = unpacker.unpack(pb, dtype=torch.float32)
            occ = (x[:, 1] + x[:, 2]).reshape(bs, 361)
            with autocast("cuda", dtype=torch.float16):
                f_stu, out_pol = fk.katago_dual_tail_policy_forward(
                    model, teacher_tail, x, gb, mb, unfreeze_from=UNFREEZE_FROM, amp_frozen=True, run_teacher=True
                )
            pl_ref = out_pol[:, 0, :].float()
            b_plp, b_pgp, _, b_ent, _, _ = sm.extract_policy_scalars(pl_ref, occ, tb)
            ctx = torch.stack([trnb, ib, hdb], dim=1)
            prec_sc = torch.stack([b_plp, b_pgp, b_ent, trnb, ib, hdb], dim=1)
            _, lpt, gap_r, top1_r, ent_r, w_m, _ = head(f_stu, pl_ref, occ, tb, ctx, prec_sc, use_amp_head=False)

            lpt_m[s:e] = lpt.cpu().numpy()
            gap_m[s:e] = gap_r.cpu().numpy()
            top1_m[s:e] = top1_r.cpu().numpy()
            ent_m[s:e] = ent_r.cpu().numpy()
            wm_m[s:e] = w_m.cpu().numpy()

    inf_el = time.time() - t_gpu0
    infer_tps = n_mv / max(inf_el, 1e-6)
    inf_vram = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
    log(f"Fold-0 Val GPU inference (fp32 head): {n_mv:,} pos in {inf_el:.1f}s ({infer_tps:,.1f} pos/s) | Peak VRAM={inf_vram:.2f} GB")

    agg_all = aggregate_stride(n_games, emit_off, val_res, lpt_m, gap_m, top1_m, ent_m, wm_m, k_side=None)
    save_npz_atomic(val_out_path, **agg_all, y=val_y, key=val_data["key"], inner_fold=ifold)

    # Val health diagnostics
    g_idx = np.arange(n_games)
    lpt_own = agg_all["sums_lpt"][0].sum(axis=0).astype(np.float64)
    lpt_opp = agg_all["sums_lpt"][1].sum(axis=0).astype(np.float64)
    top1_own = agg_all["sums_top1"][0].sum(axis=0).astype(np.float64)
    ent_own = agg_all["sums_ent"][0].sum(axis=0).astype(np.float64)
    tot_own = float(agg_all["cnts"][0].sum())
    tot_opp = float(agg_all["cnts"][1].sum())
    val_gen_own = -float(lpt_own[g_idx, val_y].sum()) / max(tot_own, 1.0)
    val_gen_opp = -float(lpt_opp[g_idx, val_y].sum()) / max(tot_opp, 1.0)
    std_lpt = float(np.std(lpt_own.sum(axis=0) / max(tot_own, 1.0)))
    std_ent = float(np.std(ent_own.sum(axis=0) / max(tot_own, 1.0)))
    avg_top1 = float((top1_own.sum(axis=0) / max(tot_own, 1.0)).mean())
    c2_norm = float(head.c2.weight.detach().float().norm().item())
    res_gate_v = float(head.res_gate.detach().float().item())
    best_step_ck = ck.get("best_step", "NA")
    log(
        f"Val Health: best_step={best_step_ck} | val_gen_own={val_gen_own:.5f}, val_gen_opp={val_gen_opp:.5f} "
        f"| std(mean_lpt)={std_lpt:.5f}, std(mean_ent)={std_ent:.5f}, avg_top1={avg_top1:.5f} "
        f"| c2_norm={c2_norm:.4f}, res_gate={res_gate_v:.6f}"
    )

    hds_g = val_res["game_hds"].astype(np.float32)
    isb_g = np.array([val_res["isb"][emit_off[g]] for g in range(n_games)], dtype=np.float32)

    best_score_all = 0.0
    s_lpt88 = 0.0
    tag = "ALL"
    mean_own = float(agg_all["cnts"][0, 0].mean())
    log(f"\n--- Stride [{tag}] (mean own moves/game = {mean_own:.1f}) ---")
    Xu, Xw, Xc, X203 = build_features_from_agg(agg_all["sums_lpt"], agg_all["cnts"], agg_all["sums_wlpt"], agg_all["wcnts"], hds_g, isb_g)
    for nm, Xm, hgb_f, clr in (
        ("own+opp_4s_lpt_88f_LR", Xu, False, 0.20),
        ("own+opp_4s_wlpt_88f_LR", Xw, False, 0.20),
        ("own+opp_lpt+wlp_176f", Xc, True, 0.15),
        ("core203_LR+HGB", X203, True, 0.12),
    ):
        r = eval_pergame_cv(Xm, val_y, ifold, use_hgb=hgb_f, c_lr=clr, seed=42)
        log(f"  [{tag:5s} {nm:24s}] score={r['sc']:.4f} | A..4D={r['a4d']:.4f} | acc={r['acc']:.4f} | off1={r['off1']:.4f} | NLL={r['nll']:.4f}")
        if nm == "own+opp_4s_lpt_88f_LR":
            s_lpt88 = r["sc"]
        if r["sc"] > best_score_all:
            best_score_all = r["sc"]

    log(f"\nFold-0 Gate Summary: s_lpt88={s_lpt88:.4f} (>=0.515), best_score_all={best_score_all:.4f} (>=0.520), infer_tps={infer_tps:.1f} (>=420.0), peak_vram={inf_vram:.2f} (<=4.00)")
    log(f"Gate runtime: {(time.time()-t0)/60:.2f}m")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    assert s_lpt88 >= 0.515, f"Fold-0 own+opp_4s_lpt_88f_LR < 0.515: {s_lpt88:.4f}"
    assert best_score_all >= 0.520, f"Fold-0 best_score_all < 0.520: {best_score_all:.4f}"
    assert infer_tps >= 420.0, f"Fold-0 infer_tps < 420.0: {infer_tps:.1f}"
    assert inf_vram <= 4.0, f"Fold-0 infer peak VRAM > 4.0: {inf_vram:.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="0", help="Comma-separated fold indices in 0..4")
    args = parser.parse_args()
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip() != ""]

    os.makedirs(PROD_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    meta = load_npz(META_1M_PATH)
    subset_keys_set = set(str(x) for x in load_npz(SUBSET_198K_PATH)["key"])
    unpacker = fk.BitUnpacker(device=device)
    meta_1 = fk.build_fox_metadata_tensor(1, device=device)

    for k in folds:
        train_single_fold(k, meta, subset_keys_set, unpacker, meta_1, device)

    if 0 in folds:
        run_fold0_validation_gate(unpacker, meta_1, device)


if __name__ == "__main__":
    main()
