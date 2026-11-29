"""Quick 90s Diagnostic: Solve the B510 1-Game (+0.0124) vs Query-Level (-0.0133) Paradox."""

import os
import sys
import math
import time
import zlib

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
Z30_NPZ = os.path.join(CLAUDE_DIR, "work_v10.3", "pergame_v10.3.0.npz")
B3_META_NPZ = os.path.join(WORK_DIR, "b3_meta_folds.npz")
FTH_RAW_NPZ = os.path.join(CLAUDE_DIR, "work_v9.1.0", "fth_train.npz")
FTHALL_TR_NPZ = os.path.join(CLAUDE_DIR, "work_v10.6", "fthall_train.npz")

OUT_TXT = os.path.join(PROD_DIR, "B510_diag_query_gap.txt")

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


def summarize_q(oof, y_q, nq, hd2_q=None):
    m = (~hd2_q) if hd2_q is not None else np.ones(len(y_q), dtype=bool)
    pr = pick(oof[m])
    ym = y_q[m]
    nm = nq[m]
    sc = score_arr(pr, ym)
    byn = {ng: round(float(sc[nm == ng].mean()), 4) for ng in NS}
    eq4 = float(np.mean(list(byn.values())))
    a4d = (ym >= 3) & (ym <= 7)
    eq4_a4d = float(np.mean([sc[a4d & (nm == ng)].mean() for ng in NS]))
    return dict(eq4=eq4, byn=byn, a4d=eq4_a4d, nll=nll_of(oof[m], ym))


def build_88f_unw(sums, cnts):
    slp = sums.transpose(2, 0, 1, 3).astype(np.float32)
    cnt = cnts.transpose(2, 0, 1).astype(np.float32)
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


def reduce_games_to_queries(arr_24g, q_flat, q_off):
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


def run_cv_lr(X, y, fold, mask_fit=None, c_lr=0.20, max_iter=350):
    Xc = np.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    oof = np.zeros((len(y), NR), dtype=np.float32)
    if mask_fit is None:
        mask_fit = np.ones(len(y), dtype=bool)
    for k in range(5):
        tr = (fold != k) & mask_fit
        va = (fold == k)
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(Xc[tr]), -6.0, 6.0)
        Zva = np.clip(sc.transform(Xc[va]), -6.0, 6.0)
        clf = LogisticRegression(C=c_lr, max_iter=max_iter, tol=1e-3)
        clf.fit(Ztr, y[tr])
        oof[va] = clf.predict_proba(Zva).astype(np.float32)
    return oof


def main():
    t0 = time.time()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    log("=== Diagnostic: Solving 1-Game (+0.0124) vs Query-Level (-0.0133) Paradox ===")

    b510_tr = load_npz(B510_TR_NPZ)
    meta = load_npz(B3_META_NPZ)
    z30 = load_npz(Z30_NPZ)

    key_1m = meta["key_1m"].astype(str)
    rank_raw = meta["rank_1m"]
    rank_1m = rank_raw.astype(np.int64) if np.issubdtype(rank_raw.dtype, np.integer) else np.array([RANK_TO_IDX[str(x)] for x in rank_raw], dtype=np.int64)
    fold_1m = meta["fold_1m"].astype(np.int64)
    hd_1m = meta["hd_1m"].astype(np.int64)
    pid_1m = np.array([str(x) for x in meta["pid_1m"]])

    z30_keys = b510_tr["key"].astype(str)
    key_to_1m = {k: i for i, k in enumerate(key_1m)}
    idx_1m = np.array([key_to_1m[k] for k in z30_keys], dtype=np.int64)
    y_g = rank_1m[idx_1m]
    fold_g = fold_1m[idx_1m]
    hd_g = hd_1m[idx_1m]
    pid_g = pid_1m[idx_1m]
    del meta, key_1m, rank_raw, rank_1m, fold_1m, hd_1m, pid_1m, key_to_1m

    assert np.array_equal(b510_tr["fold"].astype(np.int64), fold_g)
    assert np.array_equal(b510_tr["hd"].astype(np.int64), hd_g)

    cols_v1nn = [str(c) for c in z30["cols_v1nn"]]
    idx_hd = cols_v1nn.index("hd")
    idx_isb = cols_v1nn.index("is_black")
    hd_tr_z30 = z30["X_v1nn"][:, idx_hd].astype(np.int64)
    isb_tr_z30 = z30["X_v1nn"][:, idx_isb].astype(np.int64)
    y_q = z30["y"].astype(np.int64)
    nq = z30["n"].astype(np.int64)
    cvf = z30["cvf"].astype(np.int64)
    q_flat = z30["q_flat"].astype(np.int64)
    q_off = z30["q_off"].astype(np.int64)
    z30_fth = z30["FTH"].astype(np.float32)
    del z30

    pid_q = pid_g[q_flat[q_off[:-1]]]
    same_pid_in_q = bool((pid_g[q_flat] == np.repeat(pid_q, np.diff(q_off))).all())
    log(f"Query player consistency (all games in query share 1 pid): {same_pid_in_q}")

    fth_raw = load_npz(FTH_RAW_NPZ)
    fth_A = np.hstack([fth_raw["own_sum"], fth_raw["own_cnt"][:, None], fth_raw["opp_sum"], fth_raw["opp_cnt"][:, None]]).astype(np.float32)
    fth_to_idx = {r.tobytes(): i for i, r in enumerate(fth_A)}
    fth_keys = fth_raw["key"].astype(str)
    fthall_tr = load_npz(FTHALL_TR_NPZ)
    fa_keys = fthall_tr["key"].astype(str)
    if len(fth_keys) == len(fa_keys) and np.array_equal(fth_keys, fa_keys):
        fth_row_to_fa = np.arange(len(fth_keys), dtype=np.int64)
    else:
        _km = {k: i for i, k in enumerate(fa_keys)}
        fth_row_to_fa = np.array([_km.get(k, -1) for k in fth_keys], dtype=np.int64)
    raw_rows_v30 = np.array([fth_to_idx.get(r.tobytes(), -1) for r in z30_fth], dtype=np.int64)
    fa_idx_v30 = np.where(raw_rows_v30 >= 0, fth_row_to_fa[np.maximum(raw_rows_v30, 0)], -1)
    N_G = len(z30_keys)
    fa_sums_tr = np.zeros((2, 4, N_G, NR), dtype=np.float32)
    fa_cnts_tr = np.zeros((2, 4, N_G), dtype=np.float32)
    _mok = fa_idx_v30 >= 0
    fa_sums_tr[:, :, _mok, :] = fthall_tr["sums"].astype(np.float32)[:, :, fa_idx_v30[_mok], :]
    fa_cnts_tr[:, :, _mok] = fthall_tr["cnts"].astype(np.float32)[:, :, fa_idx_v30[_mok]]
    del fth_raw, fth_A, fthall_tr, z30_fth

    m01 = hd_g <= 1
    hd1_frac = (np.add.reduceat((hd_tr_z30[q_flat] == 1).astype(np.float32), q_off[:-1]) / np.diff(q_off).astype(np.float32)).astype(np.float32)
    hd2_frac = (np.add.reduceat((hd_tr_z30[q_flat] >= 2).astype(np.float32), q_off[:-1]) / np.diff(q_off).astype(np.float32)).astype(np.float32)
    hd2_q = hd2_frac > 0.0
    m01_q = ~hd2_q

    # =========================================================================
    # CHECK 1: Per-Fold Rank Mean Vector m_k & Scale s_k (k=0..4, HD<=1)
    # =========================================================================
    log("\n===============================================================================")
    log("CHECK 1: Per-Fold Rank Mean Vector m_k & RMS Scale s_k (own_all, HD<=1 games)")
    log("===============================================================================")
    for name, sums, cnts in (("fthall", fa_sums_tr, fa_cnts_tr), ("B510", b510_tr["sums_lpt"], b510_tr["cnts"])):
        c = cnts[0, 0]
        ok = (c > 0) & m01
        lp = sums[0, 0] / np.maximum(c, 1.0)[:, None]
        lp -= lp.mean(1, keepdims=True)
        mk_unlab = []
        mk_bal = []
        sk_list = []
        log(f"\n--- [{name}] ---")
        for k in range(5):
            mf = ok & (fold_g == k)
            m_u = lp[mf].mean(0)
            m_b = np.mean([lp[mf & (y_g == r)].mean(0) for r in range(NR)], axis=0)
            s_k = float(np.sqrt((lp[mf] ** 2).mean()))
            dist = np.bincount(y_g[mf], minlength=NR) / float(mf.sum())
            mk_unlab.append(m_u)
            mk_bal.append(m_b)
            sk_list.append(s_k)
            log(f"  Fold {k} (n={int(mf.sum()):,}, s_k={s_k:.5f}):")
            log(f"    m_k_unlab = {np.round(m_u, 5).tolist()}")
            log(f"    m_k_bal   = {np.round(m_b, 5).tolist()}")
            if name == "B510":
                log(f"    rank_dist = {np.round(dist, 4).tolist()}")
        mu_st = np.stack(mk_unlab, axis=0)
        mb_st = np.stack(mk_bal, axis=0)
        log(
            f"  [{name}] Unlab cross-fold: max_spread={(mu_st.max(0)-mu_st.min(0)).max():.5f}, mean_std={mu_st.std(0).mean():.5f} "
            f"| Bal cross-fold: max_spread={(mb_st.max(0)-mb_st.min(0)).max():.5f}, mean_std={mb_st.std(0).mean():.5f} "
            f"| s_k={[round(x,5) for x in sk_list]}"
        )

    # =========================================================================
    # CHECK 2: Pure Within-Fold Query Evaluation (HD<=1 queries)
    # =========================================================================
    log("\n===============================================================================")
    log("CHECK 2: Pure Within-Fold Query Evaluation (ZERO cross-fold shift, HD<=1)")
    log("===============================================================================")
    fa_q_sums = reduce_games_to_queries(fa_sums_tr, q_flat, q_off)
    fa_q_cnts = reduce_games_to_queries(fa_cnts_tr, q_flat, q_off)
    b5_q_sums = reduce_games_to_queries(b510_tr["sums_lpt"], q_flat, q_off)
    b5_q_cnts = reduce_games_to_queries(b510_tr["cnts"], q_flat, q_off)

    nq_f = nq.astype(np.float32)
    X_fa_q = build_query_4s_feats(fa_q_sums, fa_q_cnts, hd1_frac, hd2_frac, nq_f)
    X_b5_q = build_query_4s_feats(b5_q_sums, b5_q_cnts, hd1_frac, hd2_frac, nq_f)

    # Deterministic inner group split per player
    in_f_all = np.array([zlib.crc32(p.encode("utf-8")) % 5 for p in pid_q], dtype=np.int64)
    for mname, Xmat in (("fthall_q_4s_withinFold", X_fa_q), ("B510_q_4s_withinFold", X_b5_q)):
        oof_w = np.zeros((len(y_q), NR), dtype=np.float32)
        fold_scs = []
        for k in range(5):
            qk = np.where((cvf == k) & m01_q)[0]
            inf_k = in_f_all[qk]
            ok_oof = run_cv_lr(Xmat[qk], y_q[qk], inf_k, c_lr=0.20, max_iter=300)
            oof_w[qk] = ok_oof
            sc_k = float(np.mean([score_arr(pick(ok_oof), y_q[qk])[nq[qk] == ng].mean() for ng in NS]))
            fold_scs.append(sc_k)
        s_w = summarize_q(oof_w, y_q, nq, hd2_q)
        log(f"  [{mname:24s}] eq4_01={s_w['eq4']:.4f} {s_w['byn']} | A..4D={s_w['a4d']:.4f} | NLL={s_w['nll']:.4f} | folds={[round(x,4) for x in fold_scs]}")

    # =========================================================================
    # CHECK 3: Player-Level vs Game-Level Variance Decomposition & Raw Bayes Sum
    # =========================================================================
    log("\n===============================================================================")
    log("CHECK 3: Player vs Game Error Variance Decomposition & Pure Bayes Sum (HD<=1)")
    log("===============================================================================")
    idx_m01 = np.where(m01)[0]
    y_m01 = y_g[idx_m01].astype(np.float64)
    f_m01 = fold_g[idx_m01]
    pids_m01 = pid_g[idx_m01]
    uniq_p, inv_p, cnt_p = np.unique(pids_m01, return_inverse=True, return_counts=True)
    keep_game = cnt_p[inv_p] >= 10
    uniq_k_inv = inv_p[keep_game]
    # Re-index kept players 0..P-1
    _, p_inv_sub, p_cnt_sub = np.unique(uniq_k_inv, return_inverse=True, return_counts=True)
    n_p_kept = len(p_cnt_sub)
    log(f"Players with >=10 HD<=1 games: {n_p_kept:,} players covering {int(keep_game.sum()):,}/{len(idx_m01):,} games")

    for model_nm, sums, cnts in (("fthall", fa_sums_tr, fa_cnts_tr), ("B510", b510_tr["sums_lpt"], b510_tr["cnts"])):
        for temp in (1.0, 3.0, 8.0):
            e = calc_expected_rank(sums[0, 0][idx_m01], cnts[0, 0][idx_m01], temp).astype(np.float64)
            # Global OLS vs Within-fold OLS
            yh_glob = np.empty_like(e)
            a_g, b_g = np.polyfit(e, y_m01, 1)
            yh_glob = a_g * e + b_g
            yh_fold = np.empty_like(e)
            for k in range(5):
                mk = f_m01 == k
                ak, bk = np.polyfit(e[mk], y_m01[mk], 1)
                yh_fold[mk] = ak * e[mk] + bk

            for cal_tag, yh in (("globOLS", yh_glob), ("foldOLS", yh_fold)):
                if temp != 3.0 and cal_tag == "globOLS":
                    continue
                err = (yh - y_m01)[keep_game]
                tot_mse = float(np.mean(err * err))
                sum_err_p = np.bincount(p_inv_sub, weights=err, minlength=n_p_kept)
                sum_sq_p = np.bincount(p_inv_sub, weights=err * err, minlength=n_p_kept)
                mean_err_p = sum_err_p / p_cnt_sub
                var_p = np.maximum(sum_sq_p / p_cnt_sub - mean_err_p * mean_err_p, 0.0)
                btw_w = float(np.sum(p_cnt_sub * (mean_err_p ** 2)) / np.sum(p_cnt_sub))
                btw_u = float(np.mean(mean_err_p ** 2))
                wth_w = float(np.sum(p_cnt_sub * var_p) / np.sum(p_cnt_sub))
                icc = btw_w / max(tot_mse, 1e-12)
                log(
                    f"  {model_nm:6s} e{int(temp)} [{cal_tag:7s}]: total_mse={tot_mse:.4f} | btw_w={btw_w:.4f} (btw_u={btw_u:.4f}) "
                    f"| within_w={wth_w:.4f} | ICC={icc:.4f} (slope={a_g:.3f})"
                )

    # n=20 HD<=1 correlations (overall & mean per-fold)
    n20_m = (nq == 20) & m01_q
    n20_a4d = n20_m & (y_q >= 3) & (y_q <= 7)
    log("\n--- Query n=20 HD<=1 Correlations (overall vs mean per-fold) ---")
    for m_nm, qsums, qcnts in (("fthall", fa_q_sums, fa_q_cnts), ("B510", b5_q_sums, b5_q_cnts)):
        e3_o = calc_expected_rank(qsums[0, 0], qcnts[0, 0], 3.0)
        e3_p = calc_expected_rank(qsums[1, 0], qcnts[1, 0], 3.0)
        ro_all = safe_corr(e3_o[n20_m], y_q[n20_m])
        rp_all = safe_corr(e3_p[n20_m], y_q[n20_m])
        ro_a4d = safe_corr(e3_o[n20_a4d], y_q[n20_a4d])
        ro_pf = float(np.mean([safe_corr(e3_o[n20_m & (cvf == k)], y_q[n20_m & (cvf == k)]) for k in range(5)]))
        rp_pf = float(np.mean([safe_corr(e3_p[n20_m & (cvf == k)], y_q[n20_m & (cvf == k)]) for k in range(5)]))
        ro_a4d_pf = float(np.mean([safe_corr(e3_o[n20_a4d & (cvf == k)], y_q[n20_a4d & (cvf == k)]) for k in range(5)]))
        log(
            f"  {m_nm:6s} n=20: corr_own=(all:{ro_all:.4f}, meanFold:{ro_pf:.4f}) | "
            f"corr_opp=(all:{rp_all:.4f}, meanFold:{rp_pf:.4f}) | A..4D corr_own=(all:{ro_a4d:.4f}, meanFold:{ro_a4d_pf:.4f})"
        )

    # Pure Bayes log-likelihood sum (ZERO LR!) on HD<=1 queries
    log("\n--- Pure Bayes Log-Likelihood Sum (ZERO LR, pick(softmax) vs argmax, HD<=1) ---")
    q_fold_m01 = cvf  # already aligned
    for m_nm, g_sums, g_cnts, qsums, qcnts in (
        ("fthall", fa_sums_tr, fa_cnts_tr, fa_q_sums, fa_q_cnts),
        ("B510", b510_tr["sums_lpt"], b510_tr["cnts"], b5_q_sums, b5_q_cnts),
    ):
        # Compute unlabeled per-fold mean vectors m_k (for own & opp) using HD<=1 games
        m_own_k = np.zeros((5, NR), dtype=np.float64)
        m_opp_k = np.zeros((5, NR), dtype=np.float64)
        for sd, dst in ((0, m_own_k), (1, m_opp_k)):
            lp_sd = g_sums[sd, 0] / np.maximum(g_cnts[sd, 0], 1.0)[:, None]
            lp_sd -= lp_sd.mean(1, keepdims=True)
            for k in range(5):
                dst[k] = lp_sd[m01 & (fold_g == k) & (g_cnts[sd, 0] > 0)].mean(0)

        raw_own = qsums[0, 0].astype(np.float64)
        deb_own = raw_own - qcnts[0, 0][:, None] * m_own_k[q_fold_m01]
        raw_both = raw_own + qsums[1, 0].astype(np.float64)
        deb_both = deb_own + (qsums[1, 0].astype(np.float64) - qcnts[1, 0][:, None] * m_opp_k[q_fold_m01])

        for tag, lp_mat in (
            (f"{m_nm}_raw_own", raw_own),
            (f"{m_nm}_foldDeb_own", deb_own),
            (f"{m_nm}_raw_own+opp", raw_both),
            (f"{m_nm}_foldDeb_own+opp", deb_both),
        ):
            p_soft = softmax_from_lp(lp_mat)
            s_p = summarize_q(p_soft, y_q, nq, hd2_q)
            sc_arg = score_arr(lp_mat[m01_q].argmax(1), y_q[m01_q])
            eq_arg = float(np.mean([sc_arg[nq[m01_q] == ng].mean() for ng in NS]))
            log(f"  [{tag:23s}] pick(softmax)={s_p['eq4']:.4f} {s_p['byn']} | argmax={eq_arg:.4f} | A..4D={s_p['a4d']:.4f}")

    # =========================================================================
    # CHECK 4 & 5: FoldStd LR & 1-Game Naive Bayes Aggregation + HD Regimes
    # =========================================================================
    log("\n===============================================================================")
    log("CHECK 4: FoldStd Query LR vs 1-Game Naive Bayes Aggregation (strict outer cvf CV)")
    log("===============================================================================")

    # Build Fold-Standardized B510 sums (unlabeled per-fold mean/scale alignment across all 8 side x stage)
    b5_sums_fstd = np.zeros_like(b510_tr["sums_lpt"], dtype=np.float32)
    for sd in (0, 1):
        for sg in range(4):
            c = b510_tr["cnts"][sd, sg]
            ok = c > 0
            lp = np.where(ok[:, None], b510_tr["sums_lpt"][sd, sg] / np.maximum(c, 1.0)[:, None], 0.0)
            lp -= lp.mean(1, keepdims=True)
            s_ref_list = []
            mk_list = []
            sk_list = []
            for k in range(5):
                mf = ok & (fold_g == k)
                mk = lp[mf].mean(0)
                sk = float(np.sqrt((lp[mf] ** 2).mean()))
                mk_list.append(mk)
                sk_list.append(sk)
                s_ref_list.append(sk)
            s_ref = float(np.mean(s_ref_list))
            lp_std = np.zeros_like(lp, dtype=np.float32)
            for k in range(5):
                mf = ok & (fold_g == k)
                lp_std[mf] = ((lp[mf] - mk_list[k]) * (s_ref / max(sk_list[k], 1e-8))).astype(np.float32)
            b5_sums_fstd[sd, sg] = lp_std * c[:, None]

    b5_q_fstd = reduce_games_to_queries(b5_sums_fstd, q_flat, q_off)
    del b5_sums_fstd
    X_b5_fstd_q = build_query_4s_feats(b5_q_fstd, b5_q_cnts, hd1_frac, hd2_frac, nq_f)

    oof_fa_q = run_cv_lr(X_fa_q, y_q, cvf, c_lr=0.20, max_iter=350)
    oof_b5_q = run_cv_lr(X_b5_q, y_q, cvf, c_lr=0.20, max_iter=350)
    oof_b5_fstd = run_cv_lr(X_b5_fstd_q, y_q, cvf, c_lr=0.20, max_iter=350)
    oof_b5_fstd_m01 = run_cv_lr(X_b5_fstd_q, y_q, cvf, mask_fit=m01_q, c_lr=0.20, max_iter=350)

    # 1-Game OOF LR -> Naive Bayes query aggregation
    X_fa_88 = build_88f_unw(fa_sums_tr, fa_cnts_tr)
    X_b5_u88 = build_88f_unw(b510_tr["sums_lpt"], b510_tr["cnts"])
    X_b5_203 = build_core203(b510_tr, hd_g, isb_tr_z30)

    P1_fa = run_cv_lr(X_fa_88, y_g, fold_g, mask_fit=m01, c_lr=0.20, max_iter=350)
    P1_b5_u88 = run_cv_lr(X_b5_u88, y_g, fold_g, mask_fit=m01, c_lr=0.20, max_iter=350)
    P1_b5_203 = run_cv_lr(X_b5_203, y_g, fold_g, mask_fit=m01, c_lr=0.20, max_iter=350)

    def _run_1g_nb(P_1g, name):
        lp_1g = np.log(np.clip(P_1g.astype(np.float64), 1e-6, 1.0))
        q_sum_lp = np.add.reduceat(lp_1g[q_flat], q_off[:-1], axis=0)
        nq_col = nq.astype(np.float64)[:, None]
        oof_nb_t1 = np.zeros((len(y_q), NR), dtype=np.float32)
        oof_nb_opt = np.zeros((len(y_q), NR), dtype=np.float32)
        chosen_Ts = []
        T_cand = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0]
        for k in range(5):
            # Prior of HD<=1 games in train fold
            g_tr = m01 & (fold_g != k)
            pri = np.bincount(y_g[g_tr], minlength=NR).astype(np.float64)
            pri /= pri.sum()
            log_pri = np.log(np.clip(pri, 1e-6, 1.0))[None, :]
            ll_adj = q_sum_lp - (nq_col - 1.0) * log_pri

            tr01 = (cvf != k) & m01_q
            va = cvf == k
            best_t = (-1.0, 1.0)
            for Tc in T_cand:
                p_t = softmax_from_lp(ll_adj[tr01] / Tc)
                sc_t = score_arr(pick(p_t), y_q[tr01])
                eq_t = float(np.mean([sc_t[nq[tr01] == ng].mean() for ng in NS]))
                if eq_t > best_t[0]:
                    best_t = (eq_t, Tc)
            _, Tstar = best_t
            chosen_Ts.append(Tstar)
            oof_nb_t1[va] = softmax_from_lp(ll_adj[va])
            oof_nb_opt[va] = softmax_from_lp(ll_adj[va] / Tstar)
        return oof_nb_t1, oof_nb_opt, chosen_Ts

    nb_fa_t1, nb_fa_opt, ts_fa = _run_1g_nb(P1_fa, "fthall_1g_NB")
    nb_b5u_t1, nb_b5u_opt, ts_b5u = _run_1g_nb(P1_b5_u88, "B510_unw_1g_NB")
    nb_b5c_t1, nb_b5c_opt, ts_b5c = _run_1g_nb(P1_b5_203, "B510_core203_1g_NB")

    models_chk4 = [
        ("fthall_q_4s_LR", oof_fa_q, ""),
        ("B510_q_4s_LR", oof_b5_q, ""),
        ("B510_q_4s_FoldStd_LR", oof_b5_fstd, ""),
        ("B510_q_4s_FStd_fit01", oof_b5_fstd_m01, ""),
        ("fthall_1g_NB_T1", nb_fa_t1, ""),
        ("fthall_1g_NB_Topt", nb_fa_opt, f"Ts={ts_fa}"),
        ("B510_unw_1g_NB_T1", nb_b5u_t1, ""),
        ("B510_unw_1g_NB_Topt", nb_b5u_opt, f"Ts={ts_b5u}"),
        ("B510_core203_1g_NB_T1", nb_b5c_t1, ""),
        ("B510_core203_1g_NB_Top", nb_b5c_opt, f"Ts={ts_b5c}"),
    ]

    for nm, o_, ext in models_chk4:
        s01 = summarize_q(o_, y_q, nq, hd2_q)
        s_all = summarize_q(o_, y_q, nq, None)
        log(
            f"  [{nm:23s}] HD<=1={s01['eq4']:.4f} {s01['byn']} A..4D={s01['a4d']:.4f} NLL={s01['nll']:.4f} "
            f"| ALL={s_all['eq4']:.4f} {ext}"
        )

    # =========================================================================
    # CHECK 5: Query Score Breakdown by Handicap Regime
    # =========================================================================
    log("\n===============================================================================")
    log("CHECK 5: Query Score Breakdown by Handicap Regime (Even / HD1 / HD>=2)")
    log("===============================================================================")
    reg_even = (hd1_frac == 0.0) & (hd2_frac == 0.0)
    reg_hd1 = (hd1_frac > 0.0) & (hd2_frac == 0.0)
    reg_hd2 = hd2_frac > 0.0
    log(f"Regime counts: Pure Even={int(reg_even.sum()):,}, Mixed/HD1={int(reg_hd1.sum()):,}, Has HD>=2={int(reg_hd2.sum()):,}")

    for nm, o_ in (
        ("fthall_q_4s_LR", oof_fa_q),
        ("B510_q_4s_LR", oof_b5_q),
        ("B510_q_4s_FoldStd_LR", oof_b5_fstd),
        ("fthall_1g_NB_Topt", nb_fa_opt),
        ("B510_unw_1g_NB_Topt", nb_b5u_opt),
        ("B510_core203_1g_NB_Top", nb_b5c_opt),
    ):
        parts = []
        pr = pick(o_)
        sc = score_arr(pr, y_q)
        for rname, rm in (("Even", reg_even), ("HD1", reg_hd1), ("HD>=2", reg_hd2)):
            eq_r = float(np.mean([sc[rm & (nq == ng)].mean() for ng in NS]))
            n20_r = float(sc[rm & (nq == 20)].mean())
            parts.append(f"{rname}:eq4={eq_r:.4f}(n20={n20_r:.4f})")
        log(f"  [{nm:23s}] " + " | ".join(parts))

    log(f"\nDiagnostic complete in {(time.time()-t0)/60:.2f}m. Saved -> {OUT_TXT}")
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
