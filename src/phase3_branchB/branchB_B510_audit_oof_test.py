"""Phase 2 Part 2A Step 4: Comprehensive 198k OOF & 10k Test Audit for B510 KG-CondPol."""

import os
import sys
import math
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

CLAUDE_DIR = r"D:\圍棋\Claude\棋力預測\程式"
BRANCH_DIR = r"D:\圍棋\分支B"
WORK_DIR = os.path.join(BRANCH_DIR, "work")
PROD_DIR = os.path.join(WORK_DIR, "b510_prod")

B510_TR_NPZ = os.path.join(PROD_DIR, "b510_allmoves_subset198k.npz")
B510_TE_NPZ = os.path.join(PROD_DIR, "b510_allmoves_test.npz")
Z30_NPZ = os.path.join(CLAUDE_DIR, "work_v10.3", "pergame_v10.3.0.npz")
B3_META_NPZ = os.path.join(WORK_DIR, "b3_meta_folds.npz")
B3_SUB_NPZ = os.path.join(WORK_DIR, "b3_allmoves_subset198k.npz")
B3_TE_NPZ = os.path.join(WORK_DIR, "b3_allmoves_test.npz")
FTH_RAW_NPZ = os.path.join(CLAUDE_DIR, "work_v9.1.0", "fth_train.npz")
FTHALL_TR_NPZ = os.path.join(CLAUDE_DIR, "work_v10.6", "fthall_train.npz")
FTHALL_TE_NPZ = os.path.join(CLAUDE_DIR, "work_v10.6", "fthall_test.npz")
B300_PURE_NPZ = os.path.join(WORK_DIR, "branchB_B300_pure.npz")
B450_PURE_NPZ = os.path.join(WORK_DIR, "branchB_B450_pure.npz")

OUT_REPORT = os.path.join(PROD_DIR, "B510_oof_test_audit.txt")

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = len(RANKS)
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}
E1 = 1.0 / math.e
NS = (5, 10, 15, 20)


def load_npz(path):
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=True)
        return {k: z[k] for k in z.files}


def pick(P):
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)


def score_arr(pr, y):
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))


def nll_of(P, y):
    pc = np.clip(P.astype(np.float64), 1e-7, 1.0)
    pc /= pc.sum(1, keepdims=True)
    return float(-np.log(pc[np.arange(len(y)), y]).mean())


def entropy_mean(P):
    Q = np.clip(P.astype(np.float64), 1e-7, 1.0)
    Q /= Q.sum(1, keepdims=True)
    return float(-(Q * np.log(Q)).sum(1).mean())


def temper(P, T):
    if abs(T - 1.0) < 1e-9:
        return P.astype(np.float32)
    Q = np.power(np.clip(P.astype(np.float64), 1e-7, 1.0), 1.0 / T)
    return (Q / Q.sum(1, keepdims=True)).astype(np.float32)


def softmax_from_lp(lp):
    z = lp - lp.max(1, keepdims=True)
    e = np.exp(z)
    return (e / np.maximum(e.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def calc_expected_rank(sums_2d, cnts_1d, temp):
    ok = cnts_1d > 0
    cs = np.maximum(cnts_1d.astype(np.float64), 1.0)[:, None]
    m = sums_2d.astype(np.float64) / cs
    m -= m.mean(1, keepdims=True)
    mc = np.where(ok[:, None], m, 0.0)
    z = (mc * cs) / temp
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
    ex = (p * np.arange(NR, dtype=np.float64)[None, :]).sum(1)
    return np.where(ok, ex, np.nan).astype(np.float32)


def safe_corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return float("nan")
    return float(np.corrcoef(a[ok].astype(np.float64), b[ok].astype(np.float64))[0, 1])


def eval_1game_lr(X, y, fold, mask_01, c_lr=0.20, max_iter=350):
    Xc = np.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    idx_m = np.where(mask_01)[0]
    Xm = Xc[idx_m]
    ym = y[idx_m]
    fm = fold[idx_m]
    n = len(ym)
    oof = np.zeros((n, NR), dtype=np.float32)

    for k in range(5):
        tr, va = fm != k, fm == k
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(Xm[tr]), -6.0, 6.0)
        Zva = np.clip(sc.transform(Xm[va]), -6.0, 6.0)
        clf = LogisticRegression(C=c_lr, max_iter=max_iter, tol=1e-3)
        clf.fit(Ztr, ym[tr])
        oof[va] = clf.predict_proba(Zva).astype(np.float32)

    pr = pick(oof)
    sc_a = score_arr(pr, ym)
    a4d = (ym >= 3) & (ym <= 7)
    per_f = [float(sc_a[fm == k].mean()) for k in range(5)]
    return dict(
        sc=float(sc_a.mean()),
        a4d=float(sc_a[a4d].mean()),
        acc=float((pr == ym).mean()),
        off1=float((np.abs(pr - ym) <= 1).mean()),
        nll=nll_of(oof, ym),
        per_f=per_f,
    )


def eval_query_cv(X_tr, y_q, cvf, X_te, c_lr=0.20, max_iter=350):
    Xtr_c = np.nan_to_num(X_tr, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    Xte_c = np.nan_to_num(X_te, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    oof = np.zeros((len(y_q), NR), dtype=np.float32)
    P_te = np.zeros((len(Xte_c), NR), dtype=np.float32)
    for k in range(5):
        tr, va = cvf != k, cvf == k
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(Xtr_c[tr]), -6.0, 6.0)
        Zva = np.clip(sc.transform(Xtr_c[va]), -6.0, 6.0)
        Zte = np.clip(sc.transform(Xte_c), -6.0, 6.0)
        clf = LogisticRegression(C=c_lr, max_iter=max_iter, tol=1e-3)
        clf.fit(Ztr, y_q[tr])
        oof[va] = clf.predict_proba(Zva).astype(np.float32)
        P_te += clf.predict_proba(Zte).astype(np.float32) / 5.0
    return oof, P_te


def eval_query_metrics(oof, P_te, y_q, nq, hd2_q, pub_mask, priv_mask, pr_b300):
    pr = pick(oof)
    sc = score_arr(pr, y_q)
    byn = {ng: round(float(sc[nq == ng].mean()), 4) for ng in NS}
    eq4_val = float(np.mean(list(byn.values())))
    m01 = ~hd2_q
    eq4_01 = float(np.mean([sc[m01 & (nq == ng)].mean() for ng in NS]))
    macro_01 = float(np.mean([np.mean([sc[m01 & (y_q == r) & (nq == ng)].mean() for ng in NS]) for r in range(NR)]))
    a4d_01_m = m01 & (y_q >= 3) & (y_q <= 7)
    eq4_a4d = float(np.mean([sc[a4d_01_m & (nq == ng)].mean() for ng in NS]))
    pr_te = pick(P_te)
    return dict(
        eq4=eq4_val,
        eq4_01=eq4_01,
        macro_01=macro_01,
        a4d=eq4_a4d,
        byn=byn,
        nll=nll_of(oof, y_q),
        te_h=entropy_mean(P_te),
        pub_b300=int((pr_te[pub_mask] == pr_b300[pub_mask]).sum()),
        priv_b300=int((pr_te[priv_mask] == pr_b300[priv_mask]).sum()),
    )


def build_88f_unw(sums, cnts):
    slp = sums.transpose(2, 0, 1, 3).astype(np.float32)  # (N, 2, 4, 10)
    cnt = cnts.transpose(2, 0, 1).astype(np.float32)     # (N, 2, 4)
    ok = cnt > 0
    cs = np.maximum(cnt, 1.0)[..., None]
    lp = np.where(ok[..., None], slp / cs, 0.0)
    lp -= lp.mean(-1, keepdims=True)
    return np.hstack([lp.reshape(len(cnt), -1), ok.astype(np.float32).reshape(len(cnt), -1)]).astype(np.float32)


def build_core203(b510_z, hds_g, isb_g):
    slp = b510_z["sums_lpt"].transpose(2, 0, 1, 3).astype(np.float32)
    swlp = b510_z["sums_wlpt"].transpose(2, 0, 1, 3).astype(np.float32)
    cnt = b510_z["cnts"].transpose(2, 0, 1).astype(np.float32)
    wcn = b510_z["wcnts"].transpose(2, 0, 1).astype(np.float32)
    n_g = len(cnt)
    ar = np.arange(NR, dtype=np.float32)[None, :]

    def _nrm(s, c):
        ok = c > 0
        cs = np.maximum(c, 1.0)[..., None]
        lp = np.where(ok[..., None], s / cs, 0.0)
        lp -= lp.mean(-1, keepdims=True)
        return lp, ok

    lp_u, ok_u = _nrm(slp, cnt)
    lp_w, ok_w = _nrm(swlp, wcn)
    X_u88 = np.hstack([lp_u.reshape(n_g, -1), ok_u.astype(np.float32).reshape(n_g, -1)]).astype(np.float32)
    X_w88 = np.hstack([lp_w.reshape(n_g, -1), ok_w.astype(np.float32).reshape(n_g, -1)]).astype(np.float32)
    e_u, e_w = [], []
    for sd in (0, 1):
        for st in range(4):
            zu = lp_u[:, sd, st] * np.maximum(cnt[:, sd, st], 1.0)[:, None]
            zw = lp_w[:, sd, st] * np.maximum(wcn[:, sd, st], 1.0)[:, None]
            e_u.append(np.where(ok_u[:, sd, st], (softmax_from_lp(zu) * ar).sum(1), 4.5))
            e_w.append(np.where(ok_w[:, sd, st], (softmax_from_lp(zw) * ar).sum(1), 4.5))
    e_u = np.stack(e_u, axis=1).astype(np.float32)
    e_w = np.stack(e_w, axis=1).astype(np.float32)
    meta = np.stack([hds_g.astype(np.float32), isb_g.astype(np.float32), (2.0 * isb_g - 1.0) * hds_g], axis=1).astype(np.float32)
    return np.hstack([X_u88, X_w88, e_u, e_w, e_u[:, 4:] - e_u[:, :4], e_w[:, 4:] - e_w[:, :4], meta]).astype(np.float32)


def build_b510_rich_1g(b510_z, hds_g, isb_g):
    sums_lpt = b510_z["sums_lpt"]
    cnts = b510_z["cnts"]
    X88 = build_88f_unw(sums_lpt, cnts)
    n_g = len(X88)

    # own+opp all gap(20), top1(20), ent(20)
    extra_parts = [X88]
    for k_name in ("sums_gap", "sums_top1", "sums_ent"):
        arr = b510_z[k_name]
        for sd in (0, 1):
            c = cnts[sd, 0]
            ok = c > 0
            cs = np.maximum(c, 1.0)[:, None]
            m = np.where(ok[:, None], arr[sd, 0] / cs, 0.0)
            extra_parts.append(m.astype(np.float32))

    # e1/e3/e8 for all 8 side x stage slots + stage deltas
    es = {}
    for sd in (0, 1):
        for sg in range(4):
            for temp in (1.0, 3.0, 8.0):
                v = calc_expected_rank(sums_lpt[sd, sg], cnts[sd, sg], temp)
                es[(sd, sg, temp)] = v
                extra_parts.append(np.nan_to_num(v, nan=4.5)[:, None])
    deltas = []
    for sd in (0, 1):
        deltas += [
            es[(sd, 2, 3.0)] - es[(sd, 1, 3.0)],
            es[(sd, 3, 3.0)] - es[(sd, 2, 3.0)],
            es[(sd, 3, 3.0)] - es[(sd, 1, 3.0)],
        ]
    for sg in range(4):
        deltas.append(es[(1, sg, 3.0)] - es[(0, sg, 3.0)])
    d_mat = np.nan_to_num(np.stack(deltas, axis=1), nan=0.0).astype(np.float32)
    meta = np.stack([hds_g.astype(np.float32), isb_g.astype(np.float32), (2.0 * isb_g - 1.0) * hds_g], axis=1).astype(np.float32)
    extra_parts += [d_mat, meta]
    return np.hstack(extra_parts).astype(np.float32)


def reduce_games_to_queries(arr_24g, q_flat, q_off):
    """Memory-lean reduceat over shape (2, 4, N_G, ...) -> (2, 4, N_Q, ...)."""
    n_q = len(q_off) - 1
    tail = arr_24g.shape[3:]
    out = np.zeros((2, 4, n_q) + tail, dtype=np.float32)
    starts = q_off[:-1]
    for sd in (0, 1):
        for sg in range(4):
            sl = arr_24g[sd, sg].astype(np.float32)
            out[sd, sg] = np.add.reduceat(sl[q_flat], starts, axis=0)
    return out


def build_query_4s_feats(sums_q, cnts_q, hd1_frac, hd2_frac, nq_f):
    n_q = len(nq_f)
    slp = sums_q.transpose(2, 0, 1, 3).astype(np.float32)
    cnt = cnts_q.transpose(2, 0, 1).astype(np.float32)
    ok = cnt > 0
    cs = np.maximum(cnt, 1.0)[..., None]
    lp = np.where(ok[..., None], slp / cs, 0.0)
    lp -= lp.mean(-1, keepdims=True)
    e_all = []
    for sd in (0, 1):
        for temp in (1.0, 3.0, 8.0):
            e_all.append(np.nan_to_num(calc_expected_rank(sums_q[sd, 0], cnts_q[sd, 0], temp), nan=4.5))
    logc = np.log1p(cnt).reshape(n_q, -1)
    meta = np.stack([hd1_frac, hd2_frac, nq_f], axis=1).astype(np.float32)
    return np.hstack([lp.reshape(n_q, -1), np.stack(e_all, axis=1), logc, meta]).astype(np.float32)


def build_query_rich_feats(sums_q, gap_q, top1_q, ent_q, cnts_q, hd1_frac, hd2_frac, nq_f):
    base = build_query_4s_feats(sums_q, cnts_q, hd1_frac, hd2_frac, nq_f)
    parts = [base]
    for arr_q in (gap_q, top1_q, ent_q):
        for sd in (0, 1):
            c = cnts_q[sd, 0]
            ok = c > 0
            cs = np.maximum(c, 1.0)[:, None]
            parts.append(np.where(ok[:, None], arr_q[sd, 0] / cs, 0.0).astype(np.float32))
    es = {}
    for sd in (0, 1):
        for sg in range(4):
            for temp in (1.0, 3.0, 8.0):
                v = calc_expected_rank(sums_q[sd, sg], cnts_q[sd, sg], temp)
                es[(sd, sg, temp)] = v
                if sg > 0:  # all already included in base
                    parts.append(np.nan_to_num(v, nan=4.5)[:, None])
    deltas = []
    for sd in (0, 1):
        deltas += [
            es[(sd, 2, 3.0)] - es[(sd, 1, 3.0)],
            es[(sd, 3, 3.0)] - es[(sd, 2, 3.0)],
            es[(sd, 3, 3.0)] - es[(sd, 1, 3.0)],
        ]
    for sg in range(4):
        deltas.append(es[(1, sg, 3.0)] - es[(0, sg, 3.0)])
    parts.append(np.nan_to_num(np.stack(deltas, axis=1), nan=0.0).astype(np.float32))
    return np.hstack(parts).astype(np.float32)


def outer_2way_blend(P_base_oof, P_base_te, P_add_oof, P_add_te, y_q, nq, cvf, hd2_q, mode="prob"):
    w_grid = np.linspace(0.02, 0.40, 20)
    T_grid = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
    oof_out = np.zeros_like(P_base_oof, dtype=np.float32)
    P_out = np.zeros_like(P_base_te, dtype=np.float32)
    chosen = []

    if mode == "logprob":
        L_b_oof = np.log(np.clip(P_base_oof.astype(np.float64), 1e-7, 1.0))
        L_a_oof = np.log(np.clip(P_add_oof.astype(np.float64), 1e-7, 1.0))
        L_b_te = np.log(np.clip(P_base_te.astype(np.float64), 1e-7, 1.0))
        L_a_te = np.log(np.clip(P_add_te.astype(np.float64), 1e-7, 1.0))

    m01 = ~hd2_q
    for k in range(5):
        tr, va = cvf != k, cvf == k
        tr01 = tr & m01
        y_tr = y_q[tr01]
        n_tr = nq[tr01]
        best = (-1.0, 0.10, 1.0)
        for w in w_grid:
            if mode == "prob":
                mix_tr = (1.0 - w) * P_base_oof[tr01] + w * P_add_oof[tr01]
            else:
                mix_tr = softmax_from_lp((1.0 - w) * L_b_oof[tr01] + w * L_a_oof[tr01])
            for Tc in T_grid:
                pt = temper(mix_tr, Tc)
                sc_tr = score_arr(pick(pt), y_tr)
                eq_tr = float(np.mean([sc_tr[n_tr == ng].mean() for ng in NS]))
                if eq_tr > best[0]:
                    best = (eq_tr, float(w), float(Tc))

        _, wk, Tk = best
        chosen.append((round(wk, 2), round(Tk, 2)))
        if mode == "prob":
            mv = (1.0 - wk) * P_base_oof[va] + wk * P_add_oof[va]
            mt = (1.0 - wk) * P_base_te + wk * P_add_te
        else:
            mv = softmax_from_lp((1.0 - wk) * L_b_oof[va] + wk * L_a_oof[va])
            mt = softmax_from_lp((1.0 - wk) * L_b_te + wk * L_a_te)
        oof_out[va] = temper(mv, Tk)
        P_out += temper(mt, Tk) / 5.0

    return oof_out, P_out, chosen


def main():
    t0 = time.time()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    log("=== Phase 2 Part 2A Step 4: B510 Full 198k OOF & 10k Test Quality Audit ===")

    # Load references & align
    b510_tr = load_npz(B510_TR_NPZ)
    b510_te = load_npz(B510_TE_NPZ)
    meta = load_npz(B3_META_NPZ)
    z30 = load_npz(Z30_NPZ)

    key_1m = meta["key_1m"].astype(str)
    rank_raw = meta["rank_1m"]
    rank_1m = rank_raw.astype(np.int64) if np.issubdtype(rank_raw.dtype, np.integer) else np.array([RANK_TO_IDX[str(x)] for x in rank_raw], dtype=np.int64)
    fold_1m = meta["fold_1m"].astype(np.int64)
    hd_1m = meta["hd_1m"].astype(np.int64)

    z30_keys = b510_tr["key"].astype(str)
    key_to_1m = {k: i for i, k in enumerate(key_1m)}
    idx_1m = np.array([key_to_1m[k] for k in z30_keys], dtype=np.int64)
    y_g = rank_1m[idx_1m]
    fold_g = fold_1m[idx_1m]
    hd_g = hd_1m[idx_1m]
    del meta, key_1m, rank_raw, rank_1m, fold_1m, hd_1m, key_to_1m

    assert np.array_equal(b510_tr["fold"].astype(np.int64), fold_g), "Fold mismatch in B510_TR!"
    assert np.array_equal(b510_tr["hd"].astype(np.int64), hd_g), "HD mismatch in B510_TR!"

    cols_v1nn = [str(c) for c in z30["cols_v1nn"]]
    idx_hd = cols_v1nn.index("hd")
    idx_isb = cols_v1nn.index("is_black")
    hd_tr_z30 = z30["X_v1nn"][:, idx_hd].astype(np.int64)
    isb_tr_z30 = z30["X_v1nn"][:, idx_isb].astype(np.int64)
    hd_te_z30 = z30["Xt_v1nn"][:, idx_hd].astype(np.int64)
    isb_te_z30 = z30["Xt_v1nn"][:, idx_isb].astype(np.int64)
    y_q = z30["y"].astype(np.int64)
    nq = z30["n"].astype(np.int64)
    cvf = z30["cvf"].astype(np.int64)
    qid = z30["question_id"].astype(str)
    q_flat = z30["q_flat"].astype(np.int64)
    q_off = z30["q_off"].astype(np.int64)
    t_flat = z30["t_flat"].astype(np.int64)
    t_off = z30["t_off"].astype(np.int64)
    nt = np.diff(t_off).astype(np.int64)
    z30_fth = z30["FTH"].astype(np.float32)
    del z30

    assert (y_g[q_flat] == np.repeat(y_q, np.diff(q_off))).all(), "Game->Query label alignment mismatch!"
    assert np.array_equal(b510_tr["isb"].astype(np.int64), isb_tr_z30)
    assert np.array_equal(b510_te["hd"].astype(np.int64), hd_te_z30)
    assert np.array_equal(b510_te["isb"].astype(np.int64), isb_te_z30)

    # Align fthall_tr to Z30 using FTH_RAW exact row lookup
    fth_raw = load_npz(FTH_RAW_NPZ)
    fth_A = np.hstack([fth_raw["own_sum"], fth_raw["own_cnt"][:, None], fth_raw["opp_sum"], fth_raw["opp_cnt"][:, None]]).astype(np.float32)
    fth_to_idx = {r.tobytes(): i for i, r in enumerate(fth_A)}
    fth_keys = fth_raw["key"].astype(str)
    fthall_tr = load_npz(FTHALL_TR_NPZ)
    fthall_te = load_npz(FTHALL_TE_NPZ)
    fa_keys = fthall_tr["key"].astype(str)
    if len(fth_keys) == len(fa_keys) and np.array_equal(fth_keys, fa_keys):
        fth_row_to_fa = np.arange(len(fth_keys), dtype=np.int64)
    else:
        _km = {k: i for i, k in enumerate(fa_keys)}
        fth_row_to_fa = np.array([_km.get(k, -1) for k in fth_keys], dtype=np.int64)
    raw_rows_v30 = np.array([fth_to_idx.get(r.tobytes(), -1) for r in z30_fth], dtype=np.int64)
    fa_idx_v30 = np.where(raw_rows_v30 >= 0, fth_row_to_fa[np.maximum(raw_rows_v30, 0)], -1)
    assert (fa_idx_v30 >= 0).mean() > 0.99, f"fthall align rate too low: {(fa_idx_v30>=0).mean()}"
    N_G = len(z30_keys)
    fa_sums_tr = np.zeros((2, 4, N_G, NR), dtype=np.float32)
    fa_cnts_tr = np.zeros((2, 4, N_G), dtype=np.float32)
    _mok = fa_idx_v30 >= 0
    fa_sums_tr[:, :, _mok, :] = fthall_tr["sums"].astype(np.float32)[:, :, fa_idx_v30[_mok], :]
    fa_cnts_tr[:, :, _mok] = fthall_tr["cnts"].astype(np.float32)[:, :, fa_idx_v30[_mok]]
    fa_sums_te = fthall_te["sums"].astype(np.float32)
    fa_cnts_te = fthall_te["cnts"].astype(np.float32)
    del fth_raw, fth_A, fthall_tr, fthall_te, z30_fth

    for k_nm in ("sums_lpt", "sums_wlpt", "sums_gap", "sums_top1", "sums_ent", "cnts", "wcnts"):
        assert np.isfinite(b510_tr[k_nm]).all(), f"NaN/Inf in B510_TR {k_nm}"
        assert np.isfinite(b510_te[k_nm]).all(), f"NaN/Inf in B510_TE {k_nm}"

    log(f"Alignment & NaN/Inf PASS: N_tr={N_G:,} (fthall matched={int(_mok.sum()):,}/{N_G:,}), N_te=10,000, N_q={len(y_q):,}")
    for sd_i, sd_s in ((0, "own"), (1, "opp")):
        tr_nz = [int((b510_tr["cnts"][sd_i, sg] > 0).sum()) for sg in range(4)]
        te_nz = [int((b510_te["cnts"][sd_i, sg] > 0).sum()) for sg in range(4)]
        log(f"  B510 nonzero cnts ({sd_s}, [all,op,mid,end]): Train={tr_nz} | Test={te_nz}")

    # =========================================================================
    # SECTION 1: Distribution Alignment & Per-Fold Health
    # =========================================================================
    log("\n===============================================================================")
    log("SECTION 1: B510 Distribution Alignment (Train HD<=1 vs Test) & Per-Fold Health")
    log("===============================================================================")
    m01 = hd_g <= 1

    def _side_stats(z, mask, sd):
        c = z["cnts"][sd, 0][mask]
        ok = c > 0
        cs = np.maximum(c, 1.0)[:, None]
        lp = np.where(ok[:, None], z["sums_lpt"][sd, 0][mask] / cs, np.nan)
        lp_c = lp - np.nanmean(lp, axis=1, keepdims=True)
        lp_std_g = np.nanstd(lp_c, axis=1)
        gap_mu = np.where(ok, np.nanmean(z["sums_gap"][sd, 0][mask] / cs, axis=1), np.nan)
        t1_mu = np.where(ok, np.nanmean(z["sums_top1"][sd, 0][mask] / cs, axis=1), np.nan)
        ent_mu = np.where(ok, np.nanmean(z["sums_ent"][sd, 0][mask] / cs, axis=1), np.nan)
        return {
            "cnt": np.where(ok, c, np.nan),
            "e1": calc_expected_rank(z["sums_lpt"][sd, 0][mask], c, 1.0),
            "e3": calc_expected_rank(z["sums_lpt"][sd, 0][mask], c, 3.0),
            "e8": calc_expected_rank(z["sums_lpt"][sd, 0][mask], c, 8.0),
            "gap_mu": gap_mu,
            "top1_mu": t1_mu,
            "ent_mu": ent_mu,
            "lp_std": lp_std_g,
        }

    for sd_i, sd_s in ((0, "own_all"), (1, "opp_all")):
        st_tr = _side_stats(b510_tr, m01, sd_i)
        st_te = _side_stats(b510_te, slice(None), sd_i)
        log(f"\n--- Distribution [{sd_s}] (Train HD<=1 n={int(m01.sum()):,} vs Test n=10,000) ---")
        for metric in ("cnt", "e1", "e3", "e8", "gap_mu", "top1_mu", "ent_mu", "lp_std"):
            a, b = st_tr[metric], st_te[metric]
            mu_a, sd_a = float(np.nanmean(a)), float(np.nanstd(a))
            mu_b, sd_b = float(np.nanmean(b)), float(np.nanstd(b))
            z_sh = (mu_b - mu_a) / max(sd_a, 1e-12)
            log(f"  {metric:8s} | Tr={mu_a:8.4f} ± {sd_a:7.4f} | Te={mu_b:8.4f} ± {sd_b:7.4f} | Δ={mu_b-mu_a:+8.4f} (z={z_sh:+.4f})")

        tr_tot_c = float(b510_tr["cnts"][sd_i, 0][m01].sum())
        te_tot_c = float(b510_te["cnts"][sd_i, 0].sum())
        tr_rank_lpt = b510_tr["sums_lpt"][sd_i, 0][m01].sum(axis=0) / max(tr_tot_c, 1.0)
        te_rank_lpt = b510_te["sums_lpt"][sd_i, 0].sum(axis=0) / max(te_tot_c, 1.0)
        tr_rank_ent = b510_tr["sums_ent"][sd_i, 0][m01].sum(axis=0) / max(tr_tot_c, 1.0)
        te_rank_ent = b510_te["sums_ent"][sd_i, 0].sum(axis=0) / max(te_tot_c, 1.0)
        log(
            f"  Global across-rank std(mean_lpt): Tr={np.std(tr_rank_lpt):.5f}, Te={np.std(te_rank_lpt):.5f} "
            f"| std(mean_ent): Tr={np.std(tr_rank_ent):.5f}, Te={np.std(te_rank_ent):.5f}"
        )

    log("\n--- Per-Fold Train (HD<=1) Health Table ---")
    for fk_i in range(5):
        mf = m01 & (fold_g == fk_i)
        ix_f = np.where(mf)[0]
        tot_own = float(b510_tr["cnts"][0, 0, ix_f].sum())
        tot_opp = float(b510_tr["cnts"][1, 0, ix_f].sum())
        gen_own = -float(b510_tr["sums_lpt"][0, 0, ix_f, y_g[ix_f]].sum()) / max(tot_own, 1.0)
        gen_opp = -float(b510_tr["sums_lpt"][1, 0, ix_f, y_g[ix_f]].sum()) / max(tot_opp, 1.0)
        std_lpt = float(np.std(b510_tr["sums_lpt"][0, 0, ix_f].sum(axis=0) / max(tot_own, 1.0)))
        std_ent = float(np.std(b510_tr["sums_ent"][0, 0, ix_f].sum(axis=0) / max(tot_own, 1.0)))
        avg_top1 = float((b510_tr["sums_top1"][0, 0, ix_f].sum(axis=0) / max(tot_own, 1.0)).mean())
        log(
            f"  Fold {fk_i} (n={len(ix_f):,}): val_gen_own={gen_own:.5f}, val_gen_opp={gen_opp:.5f}, "
            f"std(mean_lpt)={std_lpt:.5f}, std(mean_ent)={std_ent:.5f}, avg_top1={avg_top1:.5f}"
        )

    # =========================================================================
    # SECTION 2: Cross-Model Correlations
    # =========================================================================
    log("\n===============================================================================")
    log("SECTION 2: Cross-Model Correlations (B510 vs fthall vs B3 & True Rank y)")
    log("===============================================================================")
    b3_sub = load_npz(B3_SUB_NPZ)
    b3_te = load_npz(B3_TE_NPZ)

    b5_tr_own_e3 = calc_expected_rank(b510_tr["sums_lpt"][0, 0][m01], b510_tr["cnts"][0, 0][m01], 3.0)
    b5_tr_opp_e3 = calc_expected_rank(b510_tr["sums_lpt"][1, 0][m01], b510_tr["cnts"][1, 0][m01], 3.0)
    fa_tr_own_e3 = calc_expected_rank(fa_sums_tr[0, 0][m01], fa_cnts_tr[0, 0][m01], 3.0)
    fa_tr_opp_e3 = calc_expected_rank(fa_sums_tr[1, 0][m01], fa_cnts_tr[1, 0][m01], 3.0)
    b3_tr_own_e3 = calc_expected_rank(b3_sub["sums_lp"][0, 0][m01], b3_sub["cnts"][0, 0][m01], 3.0)
    b3_tr_opp_e3 = calc_expected_rank(b3_sub["sums_lp"][1, 0][m01], b3_sub["cnts"][1, 0][m01], 3.0)

    b5_te_own_e3 = calc_expected_rank(b510_te["sums_lpt"][0, 0], b510_te["cnts"][0, 0], 3.0)
    b5_te_opp_e3 = calc_expected_rank(b510_te["sums_lpt"][1, 0], b510_te["cnts"][1, 0], 3.0)
    fa_te_own_e3 = calc_expected_rank(fa_sums_te[0, 0], fa_cnts_te[0, 0], 3.0)
    fa_te_opp_e3 = calc_expected_rank(fa_sums_te[1, 0], fa_cnts_te[1, 0], 3.0)
    b3_te_own_e3 = calc_expected_rank(b3_te["sums_lp"][0, 0], b3_te["cnts"][0, 0], 3.0)
    b3_te_opp_e3 = calc_expected_rank(b3_te["sums_lp"][1, 0], b3_te["cnts"][1, 0], 3.0)
    del b3_sub, b3_te

    log(
        f"Train(HD<=1): r(b510_own, fa_own)={safe_corr(b5_tr_own_e3, fa_tr_own_e3):.4f}, "
        f"r(b510_opp, fa_opp)={safe_corr(b5_tr_opp_e3, fa_tr_opp_e3):.4f}, "
        f"r(b510_own, fa_opp)={safe_corr(b5_tr_own_e3, fa_tr_opp_e3):.4f}"
    )
    log(
        f"              r(b510_own, b3_own)={safe_corr(b5_tr_own_e3, b3_tr_own_e3):.4f}, "
        f"r(b510_opp, b3_opp)={safe_corr(b5_tr_opp_e3, b3_tr_opp_e3):.4f}"
    )
    log(
        f"Test(10,000): r(b510_own, fa_own)={safe_corr(b5_te_own_e3, fa_te_own_e3):.4f}, "
        f"r(b510_opp, fa_opp)={safe_corr(b5_te_opp_e3, fa_te_opp_e3):.4f}, "
        f"r(b510_own, fa_opp)={safe_corr(b5_te_own_e3, fa_te_opp_e3):.4f}"
    )
    log(
        f"              r(b510_own, b3_own)={safe_corr(b5_te_own_e3, b3_te_own_e3):.4f}, "
        f"r(b510_opp, b3_opp)={safe_corr(b5_te_opp_e3, b3_te_opp_e3):.4f}"
    )

    y_m01 = y_g[m01].astype(np.float32)
    a4d_01 = (y_m01 >= 3) & (y_m01 <= 7)
    log(
        f"Corr vs True Rank (ALL HD<=1 / A..4D HD<=1): "
        f"B510=({safe_corr(b5_tr_own_e3, y_m01):.4f} / {safe_corr(b5_tr_own_e3[a4d_01], y_m01[a4d_01]):.4f}), "
        f"fthall=({safe_corr(fa_tr_own_e3, y_m01):.4f} / {safe_corr(fa_tr_own_e3[a4d_01], y_m01[a4d_01]):.4f}), "
        f"B3=({safe_corr(b3_tr_own_e3, y_m01):.4f} / {safe_corr(b3_tr_own_e3[a4d_01], y_m01[a4d_01]):.4f})"
    )

    # =========================================================================
    # SECTION 3: 1-Game 5-Fold OOF Shootout across ALL 189,493 HD<=1 Games
    # =========================================================================
    log("\n===============================================================================")
    log("SECTION 3: 1-Game 5-Fold OOF Shootout (N=189,493 HD<=1 games, strict fold_g CV)")
    log("===============================================================================")
    X_fa_88 = build_88f_unw(fa_sums_tr, fa_cnts_tr)
    X_b5_unw88 = build_88f_unw(b510_tr["sums_lpt"], b510_tr["cnts"])
    X_b5_wlp88 = build_88f_unw(b510_tr["sums_wlpt"], b510_tr["wcnts"])
    X_b5_203 = build_core203(b510_tr, hd_g, isb_tr_z30)
    X_b5_rich = build_b510_rich_1g(b510_tr, hd_g, isb_tr_z30)

    res_1g = []
    for nm, Xmat in (
        ("fthall_88f_LR", X_fa_88),
        ("B510_unw_88f_LR", X_b5_unw88),
        ("B510_wlpt_88f_LR", X_b5_wlp88),
        ("B510_core203_LR", X_b5_203),
        ("B510_rich_LR", X_b5_rich),
        ("fthall_88f + B510_unw_88f", np.hstack([X_fa_88, X_b5_unw88])),
        ("fthall_88f + B510_rich", np.hstack([X_fa_88, X_b5_rich])),
    ):
        t1g = time.time()
        r = eval_1game_lr(Xmat, y_g, fold_g, m01, c_lr=0.20, max_iter=350)
        res_1g.append((nm, r))
        f_str = " ".join(f"F{k}:{v:.4f}" for k, v in enumerate(r["per_f"]))
        log(
            f"  [{nm:26s} | D={Xmat.shape[1]:3d}] score={r['sc']:.4f} | A..4D={r['a4d']:.4f} "
            f"| acc={r['acc']:.4f} | off1={r['off1']:.4f} | NLL={r['nll']:.4f} ({time.time()-t1g:.1f}s)"
        )
        if nm in ("B510_unw_88f_LR", "B510_rich_LR"):
            log(f"      Per-fold [{nm}]: {f_str}")

    del X_fa_88, X_b5_unw88, X_b5_wlp88, X_b5_203, X_b5_rich

    # =========================================================================
    # SECTION 4: Query-Level 5-Fold OOF Preview (ALL 465,560 Queries)
    # =========================================================================
    log("\n===============================================================================")
    log("SECTION 4: Query-Level 5-Fold OOF Preview (N=465,560 queries, strict cvf CV)")
    log("===============================================================================")
    hd1_frac_tr = (np.add.reduceat((hd_tr_z30[q_flat] == 1).astype(np.float32), q_off[:-1]) / np.diff(q_off).astype(np.float32)).astype(np.float32)
    hd2_frac_tr = (np.add.reduceat((hd_tr_z30[q_flat] >= 2).astype(np.float32), q_off[:-1]) / np.diff(q_off).astype(np.float32)).astype(np.float32)
    hd1_frac_te = (np.add.reduceat((hd_te_z30[t_flat] == 1).astype(np.float32), t_off[:-1]) / np.diff(t_off).astype(np.float32)).astype(np.float32)
    hd2_frac_te = (np.add.reduceat((hd_te_z30[t_flat] >= 2).astype(np.float32), t_off[:-1]) / np.diff(t_off).astype(np.float32)).astype(np.float32)
    hd2_q_tr = hd2_frac_tr > 0.0
    pub_mask = np.array([q.startswith("pub_") for q in qid])
    priv_mask = np.array([q.startswith("priv_") for q in qid])

    b300_z = load_npz(B300_PURE_NPZ)
    b450_z = load_npz(B450_PURE_NPZ)
    assert (b300_z["y"].astype(np.int64) == y_q).all(), "B300_Pure y mismatch!"
    assert (b450_z["y"].astype(np.int64) == y_q).all(), "B450_Pure y mismatch!"
    oof_b300, P_b300 = b300_z["oof"].astype(np.float32), b300_z["P"].astype(np.float32)
    oof_b450, P_b450 = b450_z["oof"].astype(np.float32), b450_z["P"].astype(np.float32)
    pr_b300_te = pick(P_b300)
    del b300_z, b450_z

    fa_q_sums_tr = reduce_games_to_queries(fa_sums_tr, q_flat, q_off)
    fa_q_cnts_tr = reduce_games_to_queries(fa_cnts_tr, q_flat, q_off)
    fa_q_sums_te = reduce_games_to_queries(fa_sums_te, t_flat, t_off)
    fa_q_cnts_te = reduce_games_to_queries(fa_cnts_te, t_flat, t_off)
    del fa_sums_tr, fa_cnts_tr, fa_sums_te, fa_cnts_te

    b5_q_lpt_tr = reduce_games_to_queries(b510_tr["sums_lpt"], q_flat, q_off)
    b5_q_gap_tr = reduce_games_to_queries(b510_tr["sums_gap"], q_flat, q_off)
    b5_q_t1_tr = reduce_games_to_queries(b510_tr["sums_top1"], q_flat, q_off)
    b5_q_ent_tr = reduce_games_to_queries(b510_tr["sums_ent"], q_flat, q_off)
    b5_q_cnt_tr = reduce_games_to_queries(b510_tr["cnts"], q_flat, q_off)
    del b510_tr

    b5_q_lpt_te = reduce_games_to_queries(b510_te["sums_lpt"], t_flat, t_off)
    b5_q_gap_te = reduce_games_to_queries(b510_te["sums_gap"], t_flat, t_off)
    b5_q_t1_te = reduce_games_to_queries(b510_te["sums_top1"], t_flat, t_off)
    b5_q_ent_te = reduce_games_to_queries(b510_te["sums_ent"], t_flat, t_off)
    b5_q_cnt_te = reduce_games_to_queries(b510_te["cnts"], t_flat, t_off)
    del b510_te

    nq_f = nq.astype(np.float32)
    nt_f = nt.astype(np.float32)

    X_fa_q_tr = build_query_4s_feats(fa_q_sums_tr, fa_q_cnts_tr, hd1_frac_tr, hd2_frac_tr, nq_f)
    X_fa_q_te = build_query_4s_feats(fa_q_sums_te, fa_q_cnts_te, hd1_frac_te, hd2_frac_te, nt_f)
    del fa_q_sums_tr, fa_q_cnts_tr, fa_q_sums_te, fa_q_cnts_te

    X_b5_q4s_tr = build_query_4s_feats(b5_q_lpt_tr, b5_q_cnt_tr, hd1_frac_tr, hd2_frac_tr, nq_f)
    X_b5_q4s_te = build_query_4s_feats(b5_q_lpt_te, b5_q_cnt_te, hd1_frac_te, hd2_frac_te, nt_f)

    X_b5_qrich_tr = build_query_rich_feats(b5_q_lpt_tr, b5_q_gap_tr, b5_q_t1_tr, b5_q_ent_tr, b5_q_cnt_tr, hd1_frac_tr, hd2_frac_tr, nq_f)
    X_b5_qrich_te = build_query_rich_feats(b5_q_lpt_te, b5_q_gap_te, b5_q_t1_te, b5_q_ent_te, b5_q_cnt_te, hd1_frac_te, hd2_frac_te, nt_f)
    del b5_q_lpt_tr, b5_q_gap_tr, b5_q_t1_tr, b5_q_ent_tr, b5_q_cnt_tr
    del b5_q_lpt_te, b5_q_gap_te, b5_q_t1_te, b5_q_ent_te, b5_q_cnt_te

    oof_faq, P_faq = eval_query_cv(X_fa_q_tr, y_q, cvf, X_fa_q_te)
    oof_b5_4s, P_b5_4s = eval_query_cv(X_b5_q4s_tr, y_q, cvf, X_b5_q4s_te)
    oof_b5_rich, P_b5_rich = eval_query_cv(X_b5_qrich_tr, y_q, cvf, X_b5_qrich_te)
    del X_fa_q_tr, X_fa_q_te, X_b5_q4s_tr, X_b5_q4s_te, X_b5_qrich_tr, X_b5_qrich_te

    q_entries = [
        ("fthall_q_4s_LR", oof_faq, P_faq, ""),
        ("B510_q_4s_LR", oof_b5_4s, P_b5_4s, ""),
        ("B510_q_rich_LR", oof_b5_rich, P_b5_rich, ""),
        ("B300_Pure", oof_b300, P_b300, ""),
        ("B450_Pure", oof_b450, P_b450, ""),
    ]

    for bname, b_oof, b_te in (("B300_Pure", oof_b300, P_b300), ("B450_Pure", oof_b450, P_b450)):
        for mode in ("prob", "logprob"):
            bo, bt, ch = outer_2way_blend(b_oof, b_te, oof_b5_rich, P_b5_rich, y_q, nq, cvf, hd2_q_tr, mode=mode)
            q_entries.append((f"{bname}+B510r_{mode}", bo, bt, f"chosen(w,T)={ch}"))

    best_blend_oof = None
    best_blend_name = None
    for nm, o_, p_, extra in q_entries:
        m = eval_query_metrics(o_, p_, y_q, nq, hd2_q_tr, pub_mask, priv_mask, pr_b300_te)
        log(
            f"  [{nm:24s}] eq4={m['eq4']:.4f} (HD<=1={m['eq4_01']:.4f}, Macro={m['macro_01']:.4f}, A..4D={m['a4d']:.4f}) "
            f"{m['byn']} NLL={m['nll']:.4f} | Te_H={m['te_h']:.4f} | Pub==B300:{m['pub_b300']}/400 Priv==B300:{m['priv_b300']}/400 {extra}"
        )
        if nm == "B300_Pure+B510r_prob" or nm == "B300_Pure+B510r_logprob":
            if best_blend_oof is None:
                best_blend_oof = o_
                best_blend_name = nm
            else:
                m_prev = eval_query_metrics(best_blend_oof, p_, y_q, nq, hd2_q_tr, pub_mask, priv_mask, pr_b300_te)
                if m["eq4_01"] > m_prev["eq4_01"]:
                    best_blend_oof = o_
                    best_blend_name = nm

    # Per-rank breakdown: B300_Pure vs best B300_Pure + B510_q_rich_LR
    log(f"\n--- Per-Rank Breakdown (HD<=1 queries): B300_Pure vs {best_blend_name} ---")
    pr_base = pick(oof_b300)
    pr_mix = pick(best_blend_oof)
    sc_base = score_arr(pr_base, y_q)
    sc_mix = score_arr(pr_mix, y_q)
    m01_q = ~hd2_q_tr
    for r in range(NR):
        mr = m01_q & (y_q == r)
        b_byn = [float(sc_base[mr & (nq == ng)].mean()) for ng in NS]
        m_byn = [float(sc_mix[mr & (nq == ng)].mean()) for ng in NS]
        b_eq, m_eq = float(np.mean(b_byn)), float(np.mean(m_byn))
        log(
            f"  {RANKS[r]:2s}: B300={b_eq:.4f} -> Mix={m_eq:.4f} (Δ={m_eq-b_eq:+.4f}) "
            f"| by_n Mix=[5:{m_byn[0]:.3f} 10:{m_byn[1]:.3f} 15:{m_byn[2]:.3f} 20:{m_byn[3]:.3f}]"
        )

    log(f"\nAudit complete in {(time.time()-t0)/60:.2f}m. Saved -> {OUT_REPORT}")
    os.makedirs(PROD_DIR, exist_ok=True)
    with open(OUT_REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
